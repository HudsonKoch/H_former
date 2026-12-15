import torch
import torch.nn as nn
import pandas as pd
from torch_geometric.nn import TransformerConv

try:
    from .id_rename import normalize_id_series
except ImportError:
    from id_rename import normalize_id_series


class ModalityGate(nn.Module):
    """
    Learnable weights over the two modalities [genotype, pedigree].

    logits = global_logits                      (learned, shared prior; 0 -> 50/50 at init)
           + ctx_net([f_geno, f_ped])           (per-individual, context dependent; last layer
                                                 zero-initialised so training starts at 50/50)
           + imputed_offset * (1 - real_geno)   (learned penalty/bonus on the genotype side when the
                                                 genotype is imputed/missing instead of observed)

    w = floor + (1 - 2*floor) * softmax(logits)   -> w_geno + w_ped = 1, each >= floor so neither
    modality can be shut off completely (keeps gradient flowing to both).

    Returns w of shape (N, 2): column 0 = genotype weight, column 1 = pedigree weight.
    """
    def __init__(self, hidden_dim, floor=0.05):
        super().__init__()
        self.floor = floor
        self.global_logits = nn.Parameter(torch.zeros(2))
        self.imputed_offset = nn.Parameter(torch.zeros(1))
        self.ctx_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 2),
        )
        nn.init.zeros_(self.ctx_net[-1].weight)
        nn.init.zeros_(self.ctx_net[-1].bias)

    def forward(self, f_geno, f_ped, real_geno):
        logits = self.global_logits.unsqueeze(0) + self.ctx_net(torch.cat([f_geno, f_ped], dim=-1))
        not_real = (~real_geno).to(logits.dtype)
        offset = torch.stack([self.imputed_offset.expand_as(not_real) * not_real,
                              torch.zeros_like(not_real)], dim=-1)
        w = torch.softmax(logits + offset, dim=-1)
        return self.floor + (1.0 - 2.0 * self.floor) * w


class DynamicPedigreeImputer(nn.Module):
    """
    Replaces static theta_missing with dynamic graph-attention pedigree propagation.
    Propagates genotype embeddings across pedigree edges to dynamically impute
    ungenotyped relatives based on their genotyped ancestors/descendants.
    """
    def __init__(self, geno_dim, num_layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.seed_embed = nn.Parameter(torch.randn(geno_dim) * 0.02)
        self.convs = nn.ModuleList([
            TransformerConv(
                in_channels=geno_dim,
                out_channels=geno_dim // heads,
                heads=heads,
                concat=True,
                dropout=dropout
            ) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(geno_dim) for _ in range(num_layers)])

    def forward(self, z_geno, g, edge_index):
        # Mask ungenotyped animals with initial seed vector before propagation
        is_missing = (g == 0).unsqueeze(-1)
        x = torch.where(is_missing, self.seed_embed.expand_as(z_geno), z_geno)

        # Propagate genotype features through pedigree graph
        for conv, norm in zip(self.convs, self.norms):
            updated = conv(x, edge_index)
            x = norm(x + updated)  # Residual connection

        # Genotyped animals keep true embeddings; ungenotyped receive dynamically imputed features
        z_tilde_geno = torch.where(is_missing, x, z_geno)
        return z_tilde_geno


class TransformerCrossModalCombiner(nn.Module):
    """
    Non-linear Transformer Encoder that fuses pedigree and genotype modalities
    using Multi-Head Cross-Attention with Residual Connections.
    """
    def __init__(self, geno_dim, ped_dim, hidden_dim=512, nhead=8, num_layers=3, dropout=0.1,
                 use_gate=True, gate_floor=0.05):
        super().__init__()
        self.use_gate = use_gate
        self.gate = ModalityGate(hidden_dim, gate_floor) if use_gate else None
        self.last_gate = None
        self.proj_geno = nn.Linear(geno_dim, hidden_dim)
        self.proj_ped = nn.Linear(ped_dim, hidden_dim)
        #self.flag_embed = nn.Embedding(2, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer,num_layers=num_layers)

        # Preserve both genotype and pedigree tokens
        self.output_proj = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim),nn.GELU(),nn.LayerNorm(hidden_dim))

    def forward(self, z_tilde_geno, z_ped, g):
        # Project both modalities to unified hidden space
        h_geno = self.proj_geno(z_tilde_geno) # self.flag_embed(g)
        h_ped = self.proj_ped(z_ped)

        # Token sequence per individual: [Genotype Token, Pedigree Token] -> (N, 2, hidden_dim)
        tokens = torch.stack([h_geno, h_ped], dim=1)



        # Non-linear multi-head attention across modalities
        fused_tokens = self.transformer(tokens)
        if self.use_gate:
            # g > 0 -> observed genotype. Weights sum to 1; x2 keeps the overall scale
            # identical to the ungated model at init (w = 0.5 each).
            w = self.gate(fused_tokens[:, 0], fused_tokens[:, 1], g > 0)
            self.last_gate = w.detach()
            fused_tokens = fused_tokens * (2.0 * w).unsqueeze(-1)
        # Concatenate genotype and pedigree representations
        out = fused_tokens.reshape(fused_tokens.shape[0], -1)
        # Project concatenated representation back to hidden_dim
        out = self.output_proj(out)
        return out
def build_geno_scatter_index(ped_ids, geno_ids, device=None):
    """
    Aligns genotype rows to pedigree-node order. The SNP encoder is live (it
    trains with the phenotype loss), so the SCATTER step (raw genotype ->
    SNP embedding -> full pedigree-node-order tensor) runs on every forward
    pass; this builds the fixed index tensors for it once.

    Parameters
    ----------
    ped_ids : array-like of str
        Full pedigree-node ordering (e.g. Ped["ped_ids"] from build_pedigree_graph).
    geno_ids : array-like of str
        Genotype-file ordering (e.g. Geno["Geno_Ids"] from build_geno_encoders).

    Returns
    -------
    scatter_idx : LongTensor, shape (num_common,)
        Row position (within the `ped_ids`-ordered array) that each common
        individual should be written to.
    geno_row_idx : LongTensor, shape (num_common,)
        Row position within the *raw genotype* tensor for that same
        individual, in matching order to scatter_idx (so
        `X_Geno_raw.index_select(0, geno_row_idx)` lines up with
        `scatter_idx` for an index_copy).
    g_full : LongTensor, shape (len(ped_ids),)
        1 where that pedigree-order individual is genotyped, else 0. Long
        dtype because TransformerCrossModalCombiner indexes an
        nn.Embedding with it.
    """
    # Defensive normalization here too, not just upstream in pedigree.py/
    # geno.py -- this function is reusable on its own, so it shouldn't
    # silently assume its inputs already went through those.
    ped_ids_arr = normalize_id_series(ped_ids).to_numpy()
    geno_ids_arr = normalize_id_series(geno_ids).to_numpy()

    ped_index = pd.Index(ped_ids_arr)
    geno_index = pd.Index(geno_ids_arr)
    common = ped_index.intersection(geno_index)

    ped_pos = {pid: i for i, pid in enumerate(ped_ids_arr)}
    geno_pos = {gid: i for i, gid in enumerate(geno_ids_arr)}

    scatter_idx = torch.tensor([ped_pos[i] for i in common], dtype=torch.long, device=device)
    geno_row_idx = torch.tensor([geno_pos[i] for i in common], dtype=torch.long, device=device)

    g_full = torch.zeros(len(ped_ids_arr), dtype=torch.long, device=device)
    g_full[scatter_idx] = 1

    return scatter_idx, geno_row_idx, g_full


def build_combiner_modules(
    geno_dim,
    ped_dim,
    hidden_dim=512,
    imputer_layers=2,
    imputer_heads=4,
    combiner_layers=3,
    combiner_heads=8,
    dropout=0.1,
    use_gate=True,
    gate_floor=0.05,
    device=None,
):
    """
    Freshly initialised DynamicPedigreeImputer + TransformerCrossModalCombiner
    (NO pretraining). Trained only later, end to end, by
    joint_training.run_joint_training.

    geno_dim = Geno["embedding_dim"], ped_dim = Ped["embedding_dim"].
    """
    imputer = DynamicPedigreeImputer(
        geno_dim=geno_dim, num_layers=imputer_layers, heads=imputer_heads, dropout=dropout
    ).to(device)
    combiner = TransformerCrossModalCombiner(
        geno_dim=geno_dim, ped_dim=ped_dim, hidden_dim=hidden_dim,
        nhead=combiner_heads, num_layers=combiner_layers, dropout=dropout,
        use_gate=use_gate, gate_floor=gate_floor
    ).to(device)
    return {"imputer": imputer, "combiner": combiner}



# ======================================================================
# RAW-SNP COMBINER (replaces SNP encoders + DynamicPedigreeImputer)
# ======================================================================
class RawSNPCombiner(nn.Module):
    """
    Takes the RAW standardized marker matrix and the pedigree embedding and
    fuses them.

        x (N, M) raw dosages --standardize--> Linear(M -> hidden) -> LayerNorm   = genotype token
        z_ped (N, ped_dim)   ----------------> Linear(ped_dim -> hidden)         = pedigree token
        tokens [geno, ped] (+ genotyped-flag embedding on the geno token) -> Transformer -> concat -> project

    Nothing is windowed, pooled, attended-over or reconstructed before the
    combiner: each marker keeps its own learned weight vector (the first
    Linear is a marker-effects layer, like the one in your marker MLP).
    The only dimensional reduction is that Linear's output width
    (hidden_dim); no information is averaged across markers by attention.

    Ungenotyped individuals (g == 0):
      ungeno_mode="impute": their rows of x already hold pedigree-imputed
          dosages (see geno.assemble_snp_inputs) and go through the same Linear.
      ungeno_mode="token" : their SNP token is replaced by a learned vector.
    The flag embedding tells the model which rows are real genotypes.

    geno_drop_prob > 0 (training only) randomly swaps the SNP token of some
    GENOTYPED individuals for the missing token and flag 0, so the pedigree
    path has to carry signal on its own (modality dropout).
    snp_dropout is elementwise dropout on the standardized markers.
    """
    def __init__(self, num_markers, ped_dim, hidden_dim=512, nhead=8, num_layers=3,
                 dropout=0.1, snp_dropout=0.0, marker_mean=None, marker_std=None,
                 ungeno_mode="impute", geno_drop_prob=0.0, use_gate=True, gate_floor=0.05):
        super().__init__()
        self.use_gate = use_gate
        self.gate = ModalityGate(hidden_dim, gate_floor) if use_gate else None
        self.last_gate = None      # (N, 2) [w_geno, w_ped] from the latest forward, for inspection
        if ungeno_mode not in ("impute", "token"):
            raise ValueError(f"ungeno_mode must be 'impute' or 'token', got {ungeno_mode!r}")
        self.ungeno_mode = ungeno_mode
        self.geno_drop_prob = geno_drop_prob

        mean = torch.zeros(num_markers) if marker_mean is None else torch.as_tensor(marker_mean, dtype=torch.float32).clone()
        std = torch.ones(num_markers) if marker_std is None else torch.as_tensor(marker_std, dtype=torch.float32).clone()
        self.register_buffer("marker_mean", mean)
        self.register_buffer("marker_std", std)

        self.snp_dropout = nn.Dropout(snp_dropout)
        self.snp_proj = nn.Linear(num_markers, hidden_dim)
        self.snp_norm = nn.LayerNorm(hidden_dim)
        self.missing_token = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.flag_embed = nn.Embedding(2, hidden_dim)     # 1 = real genotype, 0 = imputed / missing

        self.proj_ped = nn.Linear(ped_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.output_proj = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))

    def snp_tokens(self, x_raw, g):
        """x_raw (N, M) raw dosages, g (N,) long -> (N, hidden) genotype tokens."""
        return self._snp_tokens_and_flag(x_raw, g)[0]

    def _snp_tokens_and_flag(self, x_raw, g):
        xs = (x_raw - self.marker_mean) / self.marker_std
        h = self.snp_norm(self.snp_proj(self.snp_dropout(xs)))

        is_geno = g > 0
        use_missing = torch.zeros_like(is_geno)
        if self.ungeno_mode == "token":
            use_missing = use_missing | ~is_geno
        if self.training and self.geno_drop_prob > 0:
            use_missing = use_missing | (is_geno & (torch.rand(g.shape[0], device=g.device) < self.geno_drop_prob))

        h = torch.where(use_missing.unsqueeze(-1), self.missing_token.expand_as(h), h)
        flag = (is_geno & ~use_missing).long()
        return h + self.flag_embed(flag), flag.bool()

    def forward(self, x_raw, z_ped, g):
        h_geno, real_geno = self._snp_tokens_and_flag(x_raw, g)
        h_ped = self.proj_ped(z_ped)
        tokens = torch.stack([h_geno, h_ped], dim=1)            # (N, 2, hidden)
        fused = self.transformer(tokens)
        if self.use_gate:
            # real_geno is False for imputed/missing/modality-dropped genotypes, so the gate
            # can learn to lean on pedigree for exactly those individuals.
            w = self.gate(fused[:, 0], fused[:, 1], real_geno)
            self.last_gate = w.detach()
            fused = fused * (2.0 * w).unsqueeze(-1)
        return self.output_proj(fused.reshape(fused.shape[0], -1))


def build_raw_combiner(Geno, ped_dim, hidden_dim=512, nhead=8, num_layers=3, dropout=0.1,
                       snp_dropout=0.0, ungeno_mode="impute", geno_drop_prob=0.0,
                       use_gate=True, gate_floor=0.05, device=None):
    """
    Freshly initialised RawSNPCombiner (no pretraining). `Geno` is the dict
    from geno.build_raw_geno; ungeno_mode must match the one passed to
    geno.assemble_snp_inputs.
    """
    combiner = RawSNPCombiner(
        num_markers=Geno["num_markers"], ped_dim=ped_dim, hidden_dim=hidden_dim,
        nhead=nhead, num_layers=num_layers, dropout=dropout, snp_dropout=snp_dropout,
        marker_mean=Geno["marker_mean"], marker_std=Geno["marker_std"],
        ungeno_mode=ungeno_mode, geno_drop_prob=geno_drop_prob,
        use_gate=use_gate, gate_floor=gate_floor,
    ).to(device)
    return {"combiner": combiner}
