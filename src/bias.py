import numpy as np
import pandas as pd
import torch

try:
    from .id_rename import normalize_id, normalize_id_series
except ImportError:
    from id_rename import normalize_id, normalize_id_series


def _solve(M, B):
    """Solve M X = B, falling back to least squares if M is singular."""
    try:
        return np.linalg.solve(M, B)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(M, B, rcond=None)[0]


def build_relatedness_bias(
    pedigree,
    genotypes,
    g=None,
    id_col="ID",
    sire_col="Sire",
    dam_col="Dam",
    device=None,
    blend=0.05,
    ref_ids=None,
    A_cached=None,
):
    """
    Build A, G, and the single-step H matrix, and return H as the
    relatedness bias R.

    H partitions individuals into ungenotyped (1) and genotyped (2):

        H22 = Gw
        H12 = A12 A22^-1 Gw
        H11 = A11 + A12 A22^-1 (Gw - A22) A22^-1 A21

    where Gw = (1 - blend) * G_scaled + blend * A22 (standard blending so
    Gw is well conditioned).

    Parameters
    ----------
    pedigree, genotypes, id_col, sire_col, dam_col, device : as before.

    g : array-like, optional
        Genotyped indicator in pedigree-row order. If None, derived by
        matching normalized pedigree IDs to genotype IDs. If given, every
        individual marked 1 must be present in `genotypes`.

    blend : float
        Weight on A22 when forming Gw. 0.05 is the usual choice.

    ref_ids : array-like of ids, optional
        Reference individuals for everything ESTIMATED from genotypes: the allele
        frequencies p in VanRaden's G and the (a, b) used to scale G to A. Pass the
        genotyped TRAINING individuals of a CV fold so the test/validation animals'
        genotypes never influence these estimates. Every genotyped animal still gets
        its own row/column of G (its own genotype is needed to predict it; no
        phenotype is involved). None = use all genotyped animals (old behaviour).

    A_cached : pd.DataFrame, optional
        A previously returned pedigree NRM (it depends on the pedigree only, so it
        can be reused across CV folds). Must be in the same pedigree-row order.

    Returns
    -------
    R : torch.Tensor   (n x n) relatedness bias (H, as float32)
    A : pd.DataFrame   pedigree NRM (pedigree row order)
    H : pd.DataFrame   single-step H (pedigree row order)
    G_scaled : pd.DataFrame  VanRaden G rescaled to A
    """

    # ============================================================
    # 1. BUILD PEDIGREE A MATRIX
    # ============================================================

    ped = pedigree[[id_col, sire_col, dam_col]].copy()

    def clean_parent(x):
        normalized = normalize_id(x)
        return None if normalized == "0" else normalized

    ped[id_col] = normalize_id_series(ped[id_col])
    ped[sire_col] = ped[sire_col].apply(clean_parent)
    ped[dam_col] = ped[dam_col].apply(clean_parent)

    ids = ped[id_col].tolist()
    n = len(ids)
    id_to_index = {x: i for i, x in enumerate(ids)}

    if A_cached is not None:
        if list(A_cached.index) != list(ids):
            raise ValueError("A_cached is not in the same pedigree-row order as `pedigree`.")
        A = A_cached
    else:
        A = np.zeros((n, n), dtype=float)

        for i, row in ped.iterrows():
            sire_i = id_to_index.get(row[sire_col])
            dam_i = id_to_index.get(row[dam_col])

            if sire_i is None or dam_i is None:
                A[i, i] = 1.0
            else:
                A[i, i] = 1.0 + 0.5 * A[sire_i, dam_i]

            for j in range(i):
                if sire_i is None and dam_i is None:
                    A[i, j] = 0.0
                elif sire_i is None:
                    A[i, j] = 0.5 * A[dam_i, j]
                elif dam_i is None:
                    A[i, j] = 0.5 * A[sire_i, j]
                else:
                    A[i, j] = 0.5 * A[sire_i, j] + 0.5 * A[dam_i, j]
                A[j, i] = A[i, j]

        A = pd.DataFrame(A, index=ids, columns=ids)

    # ============================================================
    # 2. BUILD VANRADEN G MATRIX
    # ============================================================

    genotypes = genotypes.copy()

    if id_col in genotypes.columns:
        genotypes.index = genotypes[id_col]
        genotypes = genotypes.drop(columns=[id_col])

    genotypes.index = normalize_id_series(pd.Series(genotypes.index)).to_numpy()

    non_numeric_cols = genotypes.select_dtypes(exclude="number").columns
    if len(non_numeric_cols) > 0:
        print(
            f"Warning: dropping {len(non_numeric_cols)} non-numeric "
            f"genotype column(s) before building G: {list(non_numeric_cols)}"
        )
        genotypes = genotypes.drop(columns=non_numeric_cols)

    X = genotypes.astype(float).values

    if ref_ids is None:
        ref_mask = np.ones(X.shape[0], dtype=bool)
    else:
        ref_set = set(normalize_id_series(pd.Series(list(ref_ids))))
        ref_mask = np.array([i in ref_set for i in genotypes.index], dtype=bool)
        if ref_mask.sum() < 2:
            raise ValueError("ref_ids matches fewer than two genotyped individuals.")

    # allele frequencies from the reference (training) animals only
    p = np.nanmean(X[ref_mask], axis=0) / 2.0
    valid = (p > 0) & (p < 1)
    X = X[:, valid]
    p = p[valid]

    P = 2.0 * p
    Z = X - P
    denom = 2.0 * np.sum(p * (1.0 - p))
    G = (Z @ Z.T) / denom
    G = pd.DataFrame(G, index=genotypes.index, columns=genotypes.index)

    # ============================================================
    # 3. SCALE G TO A (off-diagonal mean/variance match)
    # ============================================================

    common = A.index.intersection(G.index)
    if ref_ids is not None:
        common = common.intersection(G.index[ref_mask])      # scale G to A on reference animals only

    A_sub = A.loc[common, common].values
    G_sub = G.loc[common, common].values
    n_common = len(common)

    offdiag = ~np.eye(n_common, dtype=bool)

    mean_off_A = np.mean(A_sub[offdiag])
    mean_off_G = np.mean(G_sub[offdiag])
    var_A = np.var(A_sub[offdiag])
    var_G = np.var(G_sub[offdiag])

    b = np.sqrt(var_A / var_G)
    a = mean_off_A - b * mean_off_G

    G_scaled = a + b * G

    # ============================================================
    # 4. GENOTYPED MASK (pedigree-row order)
    # ============================================================

    ids_arr = np.asarray(ids)
    in_G = np.isin(ids_arr, np.asarray(G_scaled.index))

    if g is None:
        geno_mask = in_G
    else:
        geno_mask = np.asarray(g).astype(float) > 0
        if geno_mask.shape[0] != n:
            raise ValueError(
                f"g has {geno_mask.shape[0]} entries but the pedigree has {n} rows; "
                f"g must be in pedigree-row order (or pass g=None to derive it)."
            )
        missing = geno_mask & ~in_G
        if missing.any():
            raise ValueError(
                f"{int(missing.sum())} individuals are marked genotyped in g "
                f"but have no row in `genotypes`."
            )

    # ============================================================
    # 5. BUILD H
    # ============================================================

    A_np = A.values

    i2 = np.where(geno_mask)[0]      # genotyped
    i1 = np.where(~geno_mask)[0]     # ungenotyped
    ids2 = ids_arr[i2]

    A22 = A_np[np.ix_(i2, i2)]
    G22 = G_scaled.loc[ids2, ids2].values
    Gw = (1.0 - blend) * G22 + blend * A22

    H_np = np.zeros((n, n), dtype=float)
    H_np[np.ix_(i2, i2)] = Gw

    if len(i1) > 0:
        A11 = A_np[np.ix_(i1, i1)]
        A12 = A_np[np.ix_(i1, i2)]
        A21 = A12.T

        # A12 A22^-1 Gw
        H12 = A12 @ _solve(A22, Gw)

        # A22^-1 (Gw - A22) A22^-1  (both A22 and Gw - A22 are symmetric)
        X = _solve(A22, Gw - A22)
        Y = _solve(A22, X.T).T

        H11 = A11 + A12 @ Y @ A21

        H_np[np.ix_(i1, i2)] = H12
        H_np[np.ix_(i2, i1)] = H12.T
        H_np[np.ix_(i1, i1)] = H11

    H_np = 0.5 * (H_np + H_np.T)
    H_df = pd.DataFrame(H_np, index=ids, columns=ids)
    R_np = H_np

    H = torch.tensor(R_np, dtype=torch.float32, device=device)

    print(
        f"R (H) shape is {H.shape}; number of individuals is {n}; "
        f"genotyped is {int(geno_mask.sum())}"
    )

    return H, A, H_df, G_scaled
