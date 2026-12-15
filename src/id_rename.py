import re

import pandas as pd


def normalize_id(value):
    """
    Collapse any ID formatting down to a bare numeric string, so "ID1234",
    "id_1234", "Animal-1234", "1234.0", and "1234" all resolve to the exact
    same key before any join/matching step in the pipeline.

    Rules (deliberately conservative):
      - Excel/pandas float artifacts ("1234.0", "1234.00") have the
        trailing ".0"/".00" stripped BEFORE anything else, so they don't
        get mangled into "12340" by naive non-digit stripping.
      - Every remaining non-digit character (letters, underscores,
        hyphens, whitespace, "ID"/"id_" prefixes, etc.) is removed.
      - Leading zeros are preserved as-is ("007" stays "007", not "7"),
        since silently collapsing them could merge two IDs that were meant
        to be distinct. If your IDs never rely on zero-padding, it's safe
        to additionally do `str(int(normalize_id(x)))` on the result.
      - Empty input, "0", "nan", "none", "null", or anything with no
        digits at all normalizes to "0" -- the existing missing-parent
        sentinel already used throughout the pedigree columns.
    """
    if value is None:
        return "0"

    s = str(value).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return "0"

    s = re.sub(r"\.0+$", "", s)  # "1234.0" / "1234.00" -> "1234"
    digits = re.sub(r"\D", "", s)

    return digits if digits != "" else "0"


def normalize_id_series(series):
    """Vectorized normalize_id for a pandas Series/column/array-like."""
    return pd.Series(series).apply(normalize_id).astype(str)


def rename_first_col(Ped_Data):
    Ped_Data.columns = ["ID"] + list(Ped_Data.columns[1:])
    return Ped_Data
