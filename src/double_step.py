"""
Double-step model: ssGBLUP, then a STANDARD attention transformer on its residuals.

    step 1  ssGBLUP   y_hat_ss = mu + sigma2_u * H[:, train] V^-1 (y_train - mu 1)      (uses H)
    step 2  tokens    h_i = RawSNPCombiner( raw markers_i , pedigree-GNN embedding_i )   (existing Combiner)
            residual  r_hat = head( TransformerEncoder( h_1 .. h_N ) )                   (plain self-attention)
    final             y_hat = y_hat_ss + r_hat

H is used ONLY in step 1 (the BLUP). It is not an input to, and is not added to, the
attention of step 2: `ResidualTransformer.forward(h, attn_mask=None)` has no H argument and
the training loop is called with H=None.

Residual targets without leakage
--------------------------------
A BLUP fitted on the training animals reproduces them too well, so train - BLUP(train)
residuals are shrunk and unlike the residuals of unseen animals. The training residuals are
therefore CROSS-FITTED: each training animal's ssGBLUP prediction comes from a model that
did not see its phenotype (inner K-fold over the training set). Validation (and test)
animals are predicted by the ssGBLUP fitted on all training animals, i.e. they are already
out-of-sample. The transformer thus learns the residual distribution it will meet at
prediction time.

Training / validation / test
----------------------------
Only `train_idx` phenotypes are used to fit ssGBLUP, the cross-fitted residuals and the
transformer; `val_idx` selects the epoch (early stopping) and the weight decay. Test
phenotypes are never passed to this module.
"""

import numpy as np
import torch
import torch.nn as nn

try:
    from .joint_training import run_joint_training_from_builds, _pearson
except ImportError:
    from joint_training import run_joint_training_from_builds, _pearson


# ----------------------------------------------------------------------
# Step 1: ssGBLUP (with the single-step H) and cross-fitting
# ----------------------------------------------------------------------
def ssblup_predict(H_mat, y_raw, fit_idx, h2):
    """Single-step GBLUP predictions (mu + u) for ALL individuals, original units."""
    fit_idx = np.asarray(fit_idx)
    y_fit = y_raw[fit_idx]
    var_y = np.var(y_fit)
    sigma_u2 = h2 * var_y
    sigma_e2 = (1.0 - h2) * var_y

    V = sigma_u2 * H_mat[np.ix_(fit_idx, fit_idx)] + sigma_e2 * np.eye(len(fit_idx))
    ones = np.ones(len(fit_idx))
    Vinv_y = np.linalg.solve(V, y_fit)
    Vinv_1 = np.linalg.solve(V, ones)
    mu_hat = (ones @ Vinv_y) / (ones @ Vinv_1)
    alpha = Vinv_y - mu_hat * Vinv_1                      # V^-1 (y - mu 1)

    return mu_hat + sigma_u2 * (H_mat[:, fit_idx] @ alpha)


def ssblup_crossfit(H_mat, y_raw, fit_idx, h2, n_splits=5, seed=0):
    """
    Out-of-sample ssGBLUP predictions for the training animals themselves: an inner
    K-fold over `fit_idx`; each held-out inner fold is predicted by a BLUP that was fitted
    on the other inner folds only. Returns an (N,) array, NaN outside `fit_idx`.
    """
    fit_idx = np.asarray(fit_idx)
    n_splits = int(min(max(n_splits, 2), len(fit_idx)))
    rng = np.random.default_rng(seed)
    out = np.full(H_mat.shape[0], np.nan)
    for hold in np.array_split(rng.permutation(fit_idx), n_splits):
        inner_fit = np.setdiff1d(fit_idx, hold)
        out[hold] = ssblup_predict(H_mat, y_raw, inner_fit, h2)[hold]
    return out


# ----------------------------------------------------------------------
# Step 2: standard transformer over the Combiner tokens
# ----------------------------------------------------------------------
class ResidualTransformer(nn.Module):
    """
    Standard Transformer encoder (multi-head self-attention + FFN, post-norm) over the
    Combiner's per-individual tokens h (B, N, D). Plain softmax(Q K^T / sqrt(d_k)) V:
    no relatedness bias, no H, nothing but the tokens.
    """
    def __init__(self, d_model, nhead=8, num_layers=2, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, h, attn_mask=None):
        if attn_mask is not None:                       # optional additive (N, N) padding mask
            attn_mask = attn_mask.reshape(h.shape[1], h.shape[1])
        return self.encoder(h, mask=attn_mask)


def build_double_step_models(hidden_dim, n_heads=8, num_layers=2, dropout=0.1, device=None):
    """Fresh ResidualTransformer + prediction head (the head starts near zero => r_hat ~ 0)."""
    transformer = ResidualTransformer(hidden_dim, n_heads, num_layers, dropout).to(device)
    head = nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, 1),
    ).to(device)
    with torch.no_grad():
        head[-1].weight.mul_(0.1)
        head[-1].bias.zero_()
    return transformer, head


def _metrics(pred, true):
    mse = float(np.mean((true - pred) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = 1.0 - float(np.sum((true - pred) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return mse, r2, _pearson(torch.as_tensor(pred), torch.as_tensor(true))


def run_double_step_training(
    Ped, SNP, Comb, transformer, head,
    target_ids, H_np, y_raw, train_idx, val_idx, h2,
    inner_folds=5, inner_seed=0,
    **train_kwargs,
):
    """
    ssGBLUP -> residuals -> standard transformer on Combiner tokens -> final = ssGBLUP + residual.

    Ped, SNP, Comb  : dicts from build_pedigree_graph / assemble_snp_inputs / build_raw_combiner
    transformer, head : from build_double_step_models
    H_np            : (N, N) numpy single-step H; used ONLY by ssGBLUP (never by the transformer)
    y_raw           : (N,) phenotypes in original units, NaN where unavailable. TEST phenotypes
                      must already be masked (NaN); only train_idx / val_idx entries are read.
    h2              : heritability for ssGBLUP (chosen on the validation set by the caller)
    train_kwargs    : passed to joint_training.run_joint_training (epochs, lr_*, weight decays,
                      select_metric, ungeno_loss_weight, device, ...). `H`, `h_scale_init` and
                      `h_scale_ratio` are not accepted: there is no H in the attention.

    Returns dict: y_pred_all (final), base_pred_all (ssGBLUP), resid_pred_all, val_* for the final
    prediction and val_base_* for ssGBLUP alone, plus the joint_training result under "result".
    """
    for bad in ("H", "h_scale_init", "h_scale_ratio"):
        if bad in train_kwargs:
            raise ValueError(f"`{bad}` is not allowed: the residual transformer has no H in its attention.")

    train_idx = np.asarray(train_idx)
    val_idx = np.asarray(val_idx)
    y_raw = np.asarray(y_raw, dtype=float)
    N = len(y_raw)
    if np.isnan(y_raw[train_idx]).any() or np.isnan(y_raw[val_idx]).any():
        raise ValueError("Missing phenotypes among train/val individuals.")

    # ---- step 1: ssGBLUP on the training animals ----
    base_all = ssblup_predict(H_np, y_raw, train_idx, h2)                 # train+val+test, out-of-sample except train
    base_oof = ssblup_crossfit(H_np, y_raw, train_idx, h2, n_splits=inner_folds, seed=inner_seed)

    resid = np.zeros(N)
    resid[train_idx] = y_raw[train_idx] - base_oof[train_idx]             # cross-fitted (out-of-sample) residuals
    resid[val_idx] = y_raw[val_idx] - base_all[val_idx]                   # val is already out-of-sample

    r_mean = float(np.mean(resid[train_idx]))
    r_std = float(np.std(resid[train_idx]))
    if not np.isfinite(r_std) or r_std <= 0:
        raise ValueError("Training residual SD is zero or invalid.")
    r_scaled = torch.tensor((resid - r_mean) / r_std, dtype=torch.float32)

    # ---- step 2: standard transformer on Combiner tokens (H=None) ----
    res = run_joint_training_from_builds(
        Ped, SNP, Comb, hformer=transformer, mlp_pred=head,
        target_ids=target_ids, H=None, y=r_scaled,
        train_idx=torch.as_tensor(train_idx, dtype=torch.long),
        val_idx=torch.as_tensor(val_idx, dtype=torch.long),
        attn_mask=None, h_scale_init=None, y_mean=r_mean, y_std=r_std,
        **train_kwargs,
    )
    resid_pred = np.asarray(res["y_pred_all"], dtype=float)               # residual units
    final_all = base_all + resid_pred

    v_mse, v_r2, v_r = _metrics(final_all[val_idx], y_raw[val_idx])
    b_mse, b_r2, b_r = _metrics(base_all[val_idx], y_raw[val_idx])
    return {
        "y_pred_all": final_all,
        "base_pred_all": base_all,
        "resid_pred_all": resid_pred,
        "val_mse": v_mse, "val_r2": v_r2, "val_pearson": v_r,
        "val_base_mse": b_mse, "val_base_r2": b_r2, "val_base_pearson": b_r,
        "best_epoch": res["best_epoch"],
        "h2": h2,
        "result": res,
    }
