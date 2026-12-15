import torch
import torch.nn as nn
import torch.nn.functional as F


class MoEFFN(nn.Module):
    """
    Mixture-of-experts feed-forward layer (drop-in for the dense FFN).

    Each expert is the same shape as the dense FFN (D -> 4D -> D, GELU). A linear router
    scores the experts per token (per individual):

        gates = softmax(router(h))                      (B, N, E)
        topk=None : soft routing, y = sum_e gates_e * expert_e(h)
        topk=k    : only the k largest gates are kept and renormalised to sum to 1

    The router starts near-uniform (small init), so training starts as an average of experts.
    No auxiliary load-balancing loss is added. `last_usage` holds the mean routing weight per
    expert from the latest forward pass (uniform = 1 / E), for inspection via HFormer.moe_usage().
    """
    def __init__(self, d_model, n_experts, topk=None):
        super().__init__()
        if n_experts < 2:
            raise ValueError("MoEFFN needs at least 2 experts.")
        self.n_experts = n_experts
        self.topk = None if topk is None else int(min(max(topk, 1), n_experts))
        self.router = nn.Linear(d_model, n_experts)
        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.zeros_(self.router.bias)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model))
            for _ in range(n_experts)
        ])
        self.last_usage = None

    def forward(self, h):
        gates = F.softmax(self.router(h), dim=-1)                      # (B, N, E)
        if self.topk is not None and self.topk < self.n_experts:
            top_val, top_idx = gates.topk(self.topk, dim=-1)
            kept = torch.zeros_like(gates).scatter(-1, top_idx, top_val)
            gates = kept / kept.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        self.last_usage = gates.detach().mean(dim=(0, 1))              # (E,)
        out = 0.0
        for e, expert in enumerate(self.experts):
            out = out + gates[..., e:e + 1] * expert(h)
        return out


class HFormerBlock(nn.Module):
    """One H-biased multi-head attention block + FFN.

    Attention is:  softmax( Q K^T / sqrt(d_k) + w1 * H ) V
    where H is the single-step relatedness matrix and w1 is a learned
    per-head scalar (each block has its own w1). The FFN is dense, or a
    mixture of experts when moe_experts >= 2 (moe_topk=None: soft routing, k: top-k).
    """
    def __init__(self, embedding_dims, n_heads, dropout, w1_init=3.0, moe_experts=0, moe_topk=None):
        super().__init__()
        assert embedding_dims % n_heads == 0
        self.H = n_heads
        self.d_k = embedding_dims // n_heads

        self.W_Q = nn.Linear(embedding_dims, embedding_dims, bias=False)
        self.W_K = nn.Linear(embedding_dims, embedding_dims, bias=False)
        self.W_V = nn.Linear(embedding_dims, embedding_dims, bias=False)
        self.W_O = nn.Linear(embedding_dims, embedding_dims, bias=False)

        # float init (an int fill would create a non-trainable int64 tensor).
        # 0.1 was effectively 'no H bias': Adam moves a scalar ~lr per step, so w1
        # could not grow, and attention over N individuals stayed uniform.
        self.w1 = nn.Parameter(torch.ones(n_heads) * w1_init)

        self.store_attn = False          # set True (by attention_H_correlation) to keep the last attention map
        self.last_attn = None

        self.dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(embedding_dims)
        self.ln2 = nn.LayerNorm(embedding_dims)

        # moe_experts < 2 -> ordinary dense FFN (state-dict keys unchanged); >= 2 -> mixture of experts
        if moe_experts is not None and moe_experts >= 2:
            self.ffn = MoEFFN(embedding_dims, moe_experts, moe_topk)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(embedding_dims, embedding_dims * 4),
                nn.GELU(),
                nn.Linear(embedding_dims * 4, embedding_dims),
            )

    @torch.no_grad()
    def qk_logit_std(self, h):
        """Per-head std of the content scores Q K^T / sqrt(d_k) for input h (B, N, D)."""
        B, N, _ = h.shape
        Q = self.W_Q(h).view(B, N, self.H, self.d_k).transpose(1, 2)
        K = self.W_K(h).view(B, N, self.H, self.d_k).transpose(1, 2)
        logits = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        return logits.std(dim=(0, 2, 3))                      # (n_heads,)

    def forward(self, h, H_mat, attn_mask=None):
        """
        h      : (B, N, D)
        H_mat  : (1, 1, N, N) or (B, 1, N, N), already expanded
        """
        B, N, _ = h.shape
        n_heads, d_k = self.H, self.d_k

        Q = self.W_Q(h).view(B, N, n_heads, d_k).transpose(1, 2)
        K = self.W_K(h).view(B, N, n_heads, d_k).transpose(1, 2)
        V = self.W_V(h).view(B, N, n_heads, d_k).transpose(1, 2)

        logits = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)


        logits = logits + self.w1.view(1, n_heads, 1, 1) * H_mat 

        if attn_mask is not None:
            logits = logits + attn_mask

        alpha = F.softmax(logits, dim=-1)
        if self.store_attn:
            self.last_attn = alpha.detach()
        alpha = self.dropout(alpha)

        o = torch.matmul(alpha, V)
        o = o.transpose(1, 2).contiguous().view(B, N, n_heads * d_k)

        h = self.ln1(h + self.W_O(o))
        h = self.ln2(h + self.ffn(h))
        return h


class HFormer(nn.Module):
    """Stack of num_layers HFormerBlocks, all biased by the same H (optional MoE FFNs)."""
    def __init__(self, embedding_dims, n_heads, dropout, num_layers=1, w1_init=3.0,
                 moe_experts=0, moe_topk=None):
        super().__init__()
        self.layers = nn.ModuleList([
            HFormerBlock(embedding_dims, n_heads, dropout, w1_init=w1_init,
                         moe_experts=moe_experts, moe_topk=moe_topk) for _ in range(num_layers)
        ])

    @torch.no_grad()
    def moe_usage(self):
        """Mean routing weight per expert from the latest forward pass, one (E,) tensor per MoE layer
        (uniform = 1/E). Empty list if the FFNs are dense or no forward pass has run yet."""
        return [layer.ffn.last_usage for layer in self.layers
                if isinstance(layer.ffn, MoEFFN) and layer.ffn.last_usage is not None]

    @torch.no_grad()
    def calibrate_w1(self, h, H, ratio=1.0, verbose=True):
        """
        Initialise every layer's w1 so the H bias has the SAME SCALE as the
        content attention scores:

            std( w1 * H )  =  ratio * std( Q K^T / sqrt(d_k) )      (per layer, per head)

        i.e. w1 = ratio * std(QK^T/sqrt(d_k)) / std(H). Run once before
        training with `h` = the HFormer input (B, N, D) built from the
        untrained upstream modules. Layers are calibrated in order, each on
        the output of the previous (already calibrated) one. Dropout is off.
        ratio > 1 starts with H dominating the attention, ratio < 1 with
        content dominating; w1 stays learnable either way.
        """
        was_training = self.training
        self.eval()
        H_exp = H.unsqueeze(0).unsqueeze(0) if H.dim() == 2 else H.unsqueeze(1)
        h_std = float(H.float().std())
        if h_std <= 0:
            raise ValueError("H has zero variance; cannot calibrate w1.")
        stats = []
        for i, layer in enumerate(self.layers):
            s = layer.qk_logit_std(h)
            layer.w1.copy_(ratio * s / h_std)
            stats.append({"layer": i, "qk_std": s.cpu().numpy(), "w1": layer.w1.detach().cpu().numpy().copy()})
            h = layer(h, H_exp)
        if was_training:
            self.train()
        if verbose:
            print(f"HFormer.calibrate_w1: std(H) = {h_std:.4f}, ratio = {ratio}")
            for st in stats:
                print(f"  layer {st['layer']}: QK score std/head = {st['qk_std'].round(3)} -> w1 = {st['w1'].round(3)}")
        return stats

    def forward(self, h, H, attn_mask=None):
        # Expand H once per forward pass; shared across all layers.
        if H.dim() == 2:
            H = H.unsqueeze(0).unsqueeze(0)   # (1, 1, N, N)
        else:
            H = H.unsqueeze(1)                # (B, 1, N, N)

        for layer in self.layers:
            h = layer(h, H, attn_mask)

        return h


def train_hformer(model, mlp_pred, h0, H, y,
                  train_idx, val_idx=None,
                  attn_mask=None,
                  epochs=150, lr=3e-4, weight_decay=1e-4,
                  device=None, verbose_every=10):

    device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    mlp_pred = mlp_pred.to(device)
    h0 = h0.to(device)
    H = H.to(device)
    y = y.to(device)
    train_idx = train_idx.to(device)

    if val_idx is not None:
        val_idx = val_idx.to(device)

    params = list(model.parameters()) + list(mlp_pred.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.01, patience=5, min_lr=1e-9
    )
    early_stopping_patience = 15
    epochs_without_improvement = 0
    best_val_loss = float("inf")
    best_model_state = None
    best_mlp_state = None
    best_epoch = 0
    history = {"train_loss": [], "val_loss": [], "lr": []}

    for epoch in range(1, epochs + 1):

        model.train()
        mlp_pred.train()
        optimizer.zero_grad()
        h = model(h0, H, attn_mask)
        y_hat = mlp_pred(h).squeeze(-1)

        if y_hat.dim() == 2:
            y_hat = y_hat.squeeze(0)

        train_loss = F.mse_loss(y_hat[train_idx], y[train_idx])
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        val_loss = None

        if val_idx is not None:
            model.eval()
            mlp_pred.eval()

            with torch.no_grad():
                h_val = model(h0, H, attn_mask)
                y_hat_val = mlp_pred(h_val).squeeze(-1)
                if y_hat_val.dim() == 2:
                    y_hat_val = y_hat_val.squeeze(0)
                val_loss = F.mse_loss(y_hat_val[val_idx], y[val_idx])

            val_loss_value = val_loss.item()
            scheduler.step(val_loss_value)
            if val_loss_value < best_val_loss:
                best_val_loss = val_loss_value
                best_epoch = epoch
                epochs_without_improvement = 0
                best_model_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                best_mlp_state = {
                    k: v.detach().cpu().clone()
                    for k, v in mlp_pred.state_dict().items()
                }
            else:
                epochs_without_improvement += 1

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss.item())

        if val_loss is not None:
            history["val_loss"].append(val_loss_value)
        history["lr"].append(current_lr)

        if epoch % verbose_every == 0 or epoch == 1:
            msg = f"Epoch {epoch:4d} | Train MSE: {train_loss.item():.6f}"
            if val_loss is not None:
                msg += f" | Val MSE: {val_loss_value:.6f}"
            msg += f" | LR: {current_lr:.2e}"
            print(msg)

        if val_idx is not None and epochs_without_improvement >= early_stopping_patience:
            print(f"\nEarly stopping at epoch {epoch}. "
                  f"Best validation MSE: {best_val_loss:.6f} (epoch {best_epoch}).")
            break

    if val_idx is not None and best_model_state is not None:
        model.load_state_dict(best_model_state)
        mlp_pred.load_state_dict(best_mlp_state)
        print(f"Restored best model from epoch {best_epoch} "
              f"with validation MSE: {best_val_loss:.6f}")

    return model, mlp_pred, history


# ======================================================================
# Prediction head option + learned-vs-fixed relationship heat map
# ======================================================================
def build_prediction_head(hidden_dim, dropout=0.1, nonlinear=True):
    """
    Phenotype head that sits on top of the H-former.

    nonlinear=True  (default): the MLP head  D -> D -> D/2 -> 1  (GELU + dropout).
    nonlinear=False          : MLP removed; a single linear layer  D -> 1  makes the prediction,
                               so the relationship structure lives in the attention matrix
                               (learned) rather than in a nonlinear head. Pair this with
                               show_attention_H_heatmap(..., nonlinear=False) to compare that
                               learned matrix with the fixed ssGBLUP H.
    """
    if not nonlinear:
        return nn.Linear(hidden_dim, 1)
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, 1),
    )


@torch.no_grad()
def attention_H_correlation(hformer, h0, H, attn_mask=None, offdiag=True):
    """
    Pearson correlation between the LEARNED attention matrix (softmax(QK^T/sqrt(d_k) + w1 H),
    the full matrix the model actually uses) and the FIXED ssGBLUP H, for every layer and head.

    h0 : (1, N, D) H-former input;  H : (N, N) in the same individual order as h0.
    offdiag=True drops the diagonal so self-attention does not dominate the comparison.
    Returns a numpy array (num_layers, n_heads) of correlations in [-1, 1].
    """
    import numpy as np
    was_training = hformer.training
    hformer.eval()
    H = H.to(h0.device)
    H2 = H if H.dim() == 2 else H[0]
    H_exp = H2.unsqueeze(0).unsqueeze(0)
    N = H2.shape[-1]
    sel = ~torch.eye(N, dtype=torch.bool, device=H2.device) if offdiag else torch.ones(N, N, dtype=torch.bool, device=H2.device)
    hv = H2[sel].float()
    hv = hv - hv.mean()

    rows, h = [], h0
    for layer in hformer.layers:
        layer.store_attn = True
        h = layer(h, H_exp, attn_mask)
        a = layer.last_attn[0]                                  # (heads, N, N)
        layer.store_attn, layer.last_attn = False, None
        row = []
        for k in range(a.shape[0]):
            av = a[k][sel].float()
            av = av - av.mean()
            denom = av.norm() * hv.norm()
            row.append(float((av * hv).sum() / denom) if denom > 0 else float("nan"))
        rows.append(row)
    if was_training:
        hformer.train()
    return np.array(rows)


def plot_attention_H_heatmap(corr, title="Learned attention vs fixed H (ssGBLUP)", show=True):
    """Heat map of a (layers x heads) correlation array: red = high correlation with H, blue = low."""
    import matplotlib.pyplot as plt
    L, nh = corr.shape
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * nh, 1.2 + 0.8 * L))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")   # blue (low) -> red (high)
    ax.set_xticks(range(nh)); ax.set_xticklabels([f"Head {i + 1}" for i in range(nh)])
    ax.set_yticks(range(L)); ax.set_yticklabels([f"Layer {i + 1}" for i in range(L)])
    for i in range(L):
        for j in range(nh):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(corr[i, j]) > 0.6 else "black")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Pearson r (attention vs H)")
    ax.set_title(title)
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def show_attention_H_heatmap(res_model, Ped, SNP, H, target_ids, nonlinear=True, attn_mask=None, show=True):
    """
    The single yes/no switch. nonlinear=True (default): nothing is shown (returns None).
    nonlinear=False: builds the H-former input from the trained modules in `res_model`
    (the "model" dict returned by run_joint_training_from_builds), computes the per-layer/head
    correlation between the learned attention and H, and displays the heat map.
    Returns (corr, fig) when shown. No phenotypes are used; this is a diagnostic only.

        res_model : result["model"]            Ped : dict from build_pedigree_graph
        SNP       : dict from assemble_snp_inputs   H : (N, N) tensor, target_ids order
    """
    if nonlinear:
        return None
    try:
        from .joint_training import build_reorder_index
    except ImportError:
        from joint_training import build_reorder_index

    ped_m, comb, hf = res_model["pedigree_model"].eval(), res_model["combiner"].eval(), res_model["hformer"].eval()
    device = next(hf.parameters()).device
    with torch.no_grad():
        z_ped = ped_m(Ped["edge_index_bi"].to(device))
        fused = comb(SNP["X_snp_full"].to(device), z_ped, SNP["g_full"].to(device))
        idx = build_reorder_index(Ped["ped_ids"], target_ids, device=device)
        h0 = fused.index_select(0, idx).unsqueeze(0)
    corr = attention_H_correlation(hf, h0, H, attn_mask=attn_mask)
    fig = plot_attention_H_heatmap(corr, show=show)
    return corr, fig
