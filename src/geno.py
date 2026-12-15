import math

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.checkpoint import checkpoint

try:
    from .id_rename import normalize_id_series
except ImportError:
    from id_rename import normalize_id_series


# ----------------------------------------------------------------------
# Level 1: SNP-level attention inside each window
# ----------------------------------------------------------------------
class SNPWindowEncoder(nn.Module):
    """
    Every SNP in a window is a token; all SNPs in the window attend to each
    other (plus a CLS token). The CLS output is that window's vector.

    `mask` (bool, True = hidden) replaces the dosage embedding of hidden SNPs
    with a learned mask token, so the model cannot see the value it must
    predict. Windows are processed as one big batch: (B * num_windows, k + 1, snp_dim).
    """
    def __init__(self, num_markers, kernel_size=256, stride=128,
                 embedding_dim=128, snp_dim=32, snp_heads=4, snp_layers=1,
                 dropout=0.1, marker_mean=None, marker_std=None, linear_rank=16):
        super().__init__()
        assert num_markers >= kernel_size, "Fewer markers than one window."
        self.kernel_size = kernel_size
        self.stride = stride
        self.num_windows = (num_markers - kernel_size) // stride + 1

        # Per-marker standardisation (buffers, so they follow .to(device) and
        # are saved in the state_dict). Without it the encoder sees raw 0/1/2
        # dosages whose between-individual differences are tiny next to the
        # positional / CLS terms.
        mean = torch.zeros(num_markers) if marker_mean is None else torch.as_tensor(marker_mean, dtype=torch.float32)
        std = torch.ones(num_markers) if marker_std is None else torch.as_tensor(marker_std, dtype=torch.float32)
        self.register_buffer("marker_mean", mean)
        self.register_buffer("marker_std", std)

        # Direct additive path: each window gets its own low-rank linear map of
        # its k standardised dosages, so per-SNP effects are not averaged away
        # by attention. (nw, k, r) -> Linear(r, embedding_dim).
        self.lin_w = nn.Parameter(torch.randn(self.num_windows, kernel_size, linear_rank) / kernel_size ** 0.5)
        self.lin_out = nn.Linear(linear_rank, embedding_dim)

        self.snp_value = nn.Linear(1, snp_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, snp_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.snp_pos = nn.Parameter(torch.zeros(1, kernel_size, snp_dim))
        nn.init.normal_(self.snp_pos, std=0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, snp_dim) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=snp_dim, nhead=snp_heads, dim_feedforward=snp_dim * 4,
            dropout=dropout, batch_first=True
        )
        self.window_encoder = nn.TransformerEncoder(layer, num_layers=snp_layers)

        self.to_window = nn.Linear(snp_dim, embedding_dim)
        self.window_pos = nn.Parameter(torch.zeros(1, self.num_windows, embedding_dim))
        nn.init.normal_(self.window_pos, std=0.02)
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, mask=None):                      # x: (B, M), mask: (B, M) bool
        B = x.shape[0]
        k = self.kernel_size
        x = (x - self.marker_mean) / self.marker_std       # standardise per marker
        windows = x.unfold(1, k, self.stride)             # (B, nw, k)
        nw = windows.shape[1]

        t = self.snp_value(windows.reshape(B * nw, k, 1))  # (B*nw, k, snp_dim)
        lin_in = windows
        if mask is not None:
            m_w = mask.unfold(1, k, self.stride)              # (B, nw, k)
            m = m_w.reshape(B * nw, k, 1)
            t = torch.where(m, self.mask_token, t)
            lin_in = windows.masked_fill(m_w, 0.0)            # hidden SNPs must not leak via the linear path
        t = t + self.snp_pos
        t = torch.cat([self.cls.expand(B * nw, -1, -1), t], dim=1)

        cls_out = self.window_encoder(t)[:, 0]             # (B*nw, snp_dim)
        w = self.to_window(cls_out).view(B, nw, -1)        # (B, nw, d)
        w = w + self.lin_out(torch.einsum("bwk,wkr->bwr", lin_in, self.lin_w))
        return self.norm(w + self.window_pos)


# ----------------------------------------------------------------------
# Level 2: attention across windows, CLS-pooled to one vector per individual
# ----------------------------------------------------------------------
class SNPRegionAttention(nn.Module):
    def __init__(self, embedding_dim=128, nhead=4, num_layers=1, dropout=0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=nhead, dim_feedforward=embedding_dim * 4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.transformer(x)
        return x[:, 0, :]


# ----------------------------------------------------------------------
# Level 2 (alternative): full U-Net across windows
# ----------------------------------------------------------------------
class _TBlock(nn.Module):
    """`layers` standard Transformer encoder layers over a (B, L, d) sequence."""
    def __init__(self, d, nhead, layers, dropout):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=d * 4,
            dropout=dropout, batch_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)

    def forward(self, x):
        return self.enc(x)


class SNPRegionUNet(nn.Module):
    """
    Full U-Net over the window axis (SNPWindowEncoder is the stem).

        windows (nw) -> block -> down(/2) -> block -> down(/2) -> bottleneck
                          |                   |                       |
                        skip0               skip1                     |
        windows (nw) <- block <- fuse+up(x2) <- block <- fuse+up(x2) <-+

    Encoder: attention at each scale, then a learned stride-2 downsample, so
    deeper stages see broader genomic context (LD blocks, QTL regions).
    Decoder: learned x2 upsample, concatenate the same-scale skip, linear fuse,
    attention. The skips re-inject fine window-level signal that the
    bottleneck smooths away. A CLS token finally attends over the
    full-resolution decoder output and is the per-individual vector.

    Drop-in for SNPRegionAttention: (B, nw, d) -> (B, d), and it exposes
    `cls_token` (joint_training reads its last dim as geno_dim).
    """
    def __init__(self, num_windows, embedding_dim=128, nhead=4, depth=2,
                 layers_per_stage=1, dropout=0.1):
        super().__init__()
        d = embedding_dim
        self.depth = depth
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        lens = [num_windows]
        for _ in range(depth):
            lens.append(math.ceil(lens[-1] / 2))
        assert lens[-1] >= 1
        self.lens = lens

        self.enc_blocks = nn.ModuleList([_TBlock(d, nhead, layers_per_stage, dropout) for _ in range(depth)])
        self.down = nn.ModuleList([nn.Conv1d(d, d, kernel_size=2, stride=2) for _ in range(depth)])
        self.level_pos = nn.ParameterList([
            nn.Parameter(torch.randn(1, lens[i + 1], d) * 0.02) for i in range(depth)
        ])
        self.bottleneck = _TBlock(d, nhead, layers_per_stage, dropout)
        self.up = nn.ModuleList([nn.ConvTranspose1d(d, d, kernel_size=2, stride=2) for _ in range(depth)])
        self.fuse = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.LayerNorm(d)) for _ in range(depth)
        ])
        self.dec_blocks = nn.ModuleList([_TBlock(d, nhead, layers_per_stage, dropout) for _ in range(depth)])
        self.pool_block = _TBlock(d, nhead, 1, dropout)

    def forward(self, x):                                  # x: (B, nw, d)
        skips = []
        h = x
        for i in range(self.depth):
            h = self.enc_blocks[i](h)
            skips.append(h)
            if h.shape[1] % 2:                             # odd length: repeat last token
                h = torch.cat([h, h[:, -1:]], dim=1)
            h = self.down[i](h.transpose(1, 2)).transpose(1, 2) + self.level_pos[i]

        h = self.bottleneck(h)

        for i in reversed(range(self.depth)):
            skip = skips[i]
            h = self.up[i](h.transpose(1, 2)).transpose(1, 2)[:, :skip.shape[1]]
            h = self.fuse[i](torch.cat([h, skip], dim=-1))
            h = self.dec_blocks[i](h)

        cls = self.cls_token.expand(h.shape[0], -1, -1)
        return self.pool_block(torch.cat([cls, h], dim=1))[:, 0]


# ----------------------------------------------------------------------
# Forward helpers
# ----------------------------------------------------------------------
def snp_forward(snp_encoder1, snp_encoder2, X_Geno, mask=None):
    """SNP-level window attention -> cross-window attention -> one vector per individual."""
    return snp_encoder2(snp_encoder1(X_Geno, mask))


def snp_forward_chunked(snp_encoder1, snp_encoder2, X_Geno, mask=None,
                        chunk_size=16, use_checkpoint=True):
    """
    Runs snp_forward over individuals `chunk_size` at a time. When gradients
    are enabled and use_checkpoint=True, each chunk is wrapped in activation
    checkpointing: the chunk's intermediate activations are discarded after
    the forward pass and recomputed during backward, so peak memory is roughly
    ONE chunk's worth instead of all individuals'. Outputs are (N, d) vectors,
    which are tiny, so keeping all of them is cheap.

    Under torch.no_grad() (eval) checkpointing is skipped.
    """
    outs = []
    for s in range(0, X_Geno.shape[0], chunk_size):
        xc = X_Geno[s:s + chunk_size]
        mc = mask[s:s + chunk_size] if mask is not None else None

        def fn(x_, m_=mc):
            return snp_forward(snp_encoder1, snp_encoder2, x_, m_)

        if use_checkpoint and torch.is_grad_enabled():
            outs.append(checkpoint(fn, xc, use_reentrant=False))
        else:
            outs.append(fn(xc))
    return torch.cat(outs, dim=0)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def convert_geno(Geno_Data):
    Geno_Data = Geno_Data.copy()
    Geno_Data["sort_key"] = Geno_Data.iloc[:, 0].astype(str).str.extract(r'(\d+)').astype(float)
    Geno_Data = Geno_Data.sort_values(by="sort_key").drop(columns=["sort_key"])

    Geno_Ids = normalize_id_series(Geno_Data.iloc[:, 0])

    raw_values = Geno_Data.iloc[:, 1:].values.astype(float)
    # Convert -1, 0, 1 coding to standard dosage 0, 1, 2
    if np.nanmin(raw_values) < 0:
        raw_values = raw_values + 1.0

    # Missing calls (NaN): filled with 0 so tensors stay finite, but flagged in
    # obs_mask so they are hidden from the encoder and excluded from the loss.
    obs_mask = torch.tensor(~np.isnan(raw_values), dtype=torch.bool)
    X_Geno = torch.tensor(np.nan_to_num(raw_values, nan=0.0), dtype=torch.float32)
    return Geno_Ids, X_Geno, obs_mask


def build_geno_encoders(
    Geno_Data_IDs_First,
    embedding_dim=128,
    conv_kernel_size=256,
    conv_stride=128,
    attn_nhead=4,
    attn_num_layers=1,
    snp_dim=32,
    snp_heads=4,
    snp_layers=1,
    dropout=0.1,
    linear_rank=16,
    use_unet=True,
    unet_depth=2,
    unet_layers_per_stage=1,
    device=None,
):
    """
    Builds the two-level SNP encoder with fresh random weights (NO pretraining)
    and loads/aligns the genotype matrix. The encoders are trained only later,
    end to end, by joint_training.run_joint_training.

    Returns a dict with: Geno_Ids, X_Geno_raw (N, M) dosages on `device`,
    obs_mask (N, M) bool, snp_encoder1, snp_encoder2, embedding_dim.
    """
    Geno_Ids, X_Geno, obs_mask = convert_geno(Geno_Data_IDs_First)
    num_markers = X_Geno.shape[1]

    # Marker mean / SD from observed calls only (no phenotypes involved).
    obs = obs_mask.float()
    cnt = obs.sum(0).clamp(min=1.0)
    marker_mean = (X_Geno * obs).sum(0) / cnt
    marker_var = (((X_Geno - marker_mean) ** 2) * obs).sum(0) / cnt
    marker_std = marker_var.sqrt().clamp(min=0.1)   # floor so near-monomorphic markers aren't blown up

    snp_encoder1 = SNPWindowEncoder(
        num_markers=num_markers, kernel_size=conv_kernel_size, stride=conv_stride,
        embedding_dim=embedding_dim, snp_dim=snp_dim, snp_heads=snp_heads,
        snp_layers=snp_layers, dropout=dropout,
        marker_mean=marker_mean, marker_std=marker_std, linear_rank=linear_rank
    ).to(device)
    if use_unet:
        snp_encoder2 = SNPRegionUNet(
            num_windows=snp_encoder1.num_windows, embedding_dim=embedding_dim,
            nhead=attn_nhead, depth=unet_depth,
            layers_per_stage=unet_layers_per_stage, dropout=dropout
        ).to(device)
    else:
        snp_encoder2 = SNPRegionAttention(
            embedding_dim=embedding_dim, nhead=attn_nhead,
            num_layers=attn_num_layers, dropout=dropout
        ).to(device)

    return {
        "Geno_Ids": Geno_Ids.values,
        "X_Geno_raw": X_Geno.to(device),
        "obs_mask": obs_mask.to(device),
        "snp_encoder1": snp_encoder1,
        "snp_encoder2": snp_encoder2,
        "embedding_dim": embedding_dim,
    }


# ======================================================================
# RAW SNP INPUT (no SNP encoder, no windows, no pooling)
# ======================================================================
# Everything above this line (SNPWindowEncoder, SNPRegionAttention,
# SNPRegionUNet, snp_forward*, build_geno_encoders) is the LEGACY compressed
# path and is no longer used by joint_training. The functions below replace it:
# the full N x M marker matrix goes straight into the combiner.

def _solve_np(M, B):
    """Solve M X = B, least squares if M is singular."""
    try:
        return np.linalg.solve(M, B)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(M, B, rcond=None)[0]


def build_raw_geno(Geno_Data_IDs_First, device=None, ref_ids=None):
    """
    Loads the genotype table as a raw dosage matrix. No encoder, no weights.

    Returns a dict with
      Geno_Ids     (N_geno,) normalized ids, matrix row order
      X_Geno_raw   (N_geno, M) float32 dosages 0/1/2 on `device`
      obs_mask     (N_geno, M) bool, False = missing call (filled with the marker mean)
      marker_mean  (M,)  per-marker mean over observed calls
      marker_std   (M,)  per-marker SD, floored at 0.1 so near-monomorphic markers are not blown up
      num_markers  int
    The combiner standardizes with marker_mean / marker_std itself, so these
    are the only statistics that ever leave this function. They use markers
    only (no phenotypes).

    ref_ids : optional ids of the REFERENCE individuals whose genotypes define
        marker_mean / marker_std (and therefore the standardization and the
        imputation mean). In cross-validation pass the genotyped TRAINING
        individuals so validation/test genotypes do not enter these statistics.
        None = all rows (old behaviour). Every row is still returned.
    """
    Geno_Ids, X_Geno, obs_mask = convert_geno(Geno_Data_IDs_First)   # NaN were filled with 0 here

    if ref_ids is None:
        row_mask = torch.ones(X_Geno.shape[0], dtype=torch.bool)
    else:
        ref_set = set(normalize_id_series(pd.Series(list(ref_ids))))
        row_mask = torch.tensor([i in ref_set for i in Geno_Ids.values], dtype=torch.bool)
        if int(row_mask.sum()) < 2:
            raise ValueError("ref_ids matches fewer than two genotyped individuals.")

    obs = (obs_mask & row_mask.unsqueeze(1)).float()
    cnt = obs.sum(0).clamp(min=1.0)
    marker_mean = (X_Geno * obs).sum(0) / cnt
    marker_var = (((X_Geno - marker_mean) ** 2) * obs).sum(0) / cnt
    marker_std = marker_var.sqrt().clamp(min=0.1)

    n_missing = int((~obs_mask).sum())
    if n_missing:
        # a missing call becomes the marker mean, i.e. exactly 0 after standardization
        X_Geno = torch.where(obs_mask, X_Geno, marker_mean.expand_as(X_Geno))
        print(f"build_raw_geno: {n_missing} missing calls filled with the marker mean.")

    return {
        "Geno_Ids": Geno_Ids.values,
        "X_Geno_raw": X_Geno.to(device),
        "obs_mask": obs_mask.to(device),
        "marker_mean": marker_mean.to(device),
        "marker_std": marker_std.to(device),
        "num_markers": X_Geno.shape[1],
    }


def assemble_snp_inputs(Geno, ped_ids, A=None, ungeno_mode="impute", ridge=1e-6, device=None):
    """
    Puts the raw marker matrix into pedigree-NODE order (the order of the
    pedigree GNN's embedding table), and decides what the rows of
    ungenotyped individuals contain.

    ungeno_mode
      "impute" : expected dosage given all genotyped relatives, the standard
                 BLUP-of-marker-genotypes that underlies the H matrix:
                     x_U = mu + A_UG A_GG^-1 (x_G - mu)
                 A is the pedigree relationship matrix (the `A` returned by
                 build_relatedness_bias). Values are clipped to [0, 2].
                 Nodes that are not rows of A (parents only listed as a
                 parent) cannot be imputed and get the marker mean.
      "token"  : ungenotyped rows are left at the marker mean and the
                 combiner swaps their SNP token for a learned "missing" token.

    Either way the combiner also receives g_full (1 = really genotyped) and
    adds a learned flag embedding, so imputed rows are never mistaken for
    real genotypes.

    Returns dict: X_snp_full (N_nodes, M) raw dosages, g_full (N_nodes,) long,
    n_genotyped, n_imputed.
    """
    if ungeno_mode not in ("impute", "token"):
        raise ValueError(f"ungeno_mode must be 'impute' or 'token', got {ungeno_mode!r}")

    ped_ids_arr = normalize_id_series(pd.Series(np.asarray(ped_ids))).to_numpy()
    geno_ids_arr = normalize_id_series(pd.Series(np.asarray(Geno["Geno_Ids"]))).to_numpy()
    node_pos = {pid: i for i, pid in enumerate(ped_ids_arr)}
    geno_pos = {gid: i for i, gid in enumerate(geno_ids_arr)}

    mu = Geno["marker_mean"].detach().cpu()
    X_geno = Geno["X_Geno_raw"].detach().cpu()
    N, M = len(ped_ids_arr), X_geno.shape[1]

    common = [gid for gid in geno_ids_arr if gid in node_pos]
    if len(common) == 0:
        raise ValueError("No genotyped individual matches a pedigree node id.")
    rows_geno = torch.tensor([geno_pos[i] for i in common], dtype=torch.long)
    rows_node = torch.tensor([node_pos[i] for i in common], dtype=torch.long)

    X_full = mu.unsqueeze(0).repeat(N, 1)
    X_full[rows_node] = X_geno[rows_geno]
    g_full = torch.zeros(N, dtype=torch.long)
    g_full[rows_node] = 1

    n_imputed = 0
    if ungeno_mode == "impute":
        if A is None:
            raise ValueError("ungeno_mode='impute' needs the pedigree relationship matrix A.")
        A_ids = normalize_id_series(pd.Series(np.asarray(A.index))).to_numpy()
        A_pos = {aid: i for i, aid in enumerate(A_ids)}
        common_set = set(common)

        g_ids_in_A = [i for i in common if i in A_pos]
        u_ids_in_A = [i for i in A_ids if i in node_pos and i not in common_set]

        if len(u_ids_in_A) > 0:
            A_np = np.asarray(A.values, dtype=float)
            gi = np.array([A_pos[i] for i in g_ids_in_A])
            ui = np.array([A_pos[i] for i in u_ids_in_A])
            A_GG = A_np[np.ix_(gi, gi)] + ridge * np.eye(len(gi))
            A_UG = A_np[np.ix_(ui, gi)]

            Xc = (X_geno[torch.tensor([geno_pos[i] for i in g_ids_in_A])] - mu).double().numpy()
            X_imp = mu.double().numpy() + A_UG @ _solve_np(A_GG, Xc)
            X_imp = np.clip(X_imp, 0.0, 2.0)

            unode = torch.tensor([node_pos[i] for i in u_ids_in_A], dtype=torch.long)
            X_full[unode] = torch.tensor(X_imp, dtype=torch.float32)
            n_imputed = len(u_ids_in_A)

    print(
        f"assemble_snp_inputs: {N} pedigree nodes | genotyped {int(g_full.sum())} | "
        f"imputed {n_imputed} | other ungenotyped nodes at marker mean {N - int(g_full.sum()) - n_imputed} "
        f"| mode={ungeno_mode}"
    )

    return {
        "X_snp_full": X_full.to(device),
        "g_full": g_full.to(device),
        "n_genotyped": int(g_full.sum()),
        "n_imputed": n_imputed,
        "ungeno_mode": ungeno_mode,
    }
