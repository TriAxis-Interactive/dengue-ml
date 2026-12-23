"""Load and clean Sri Lanka weekly dengue case panel data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Spellings seen in srilanka_weekly_data.xlsx → canonical display names
DISTRICT_NAME_MAP: dict[str, str] = {
    "Hambanthota": "Hambantota",
    "NuwaraEliya": "Nuwara Eliya",
    "Kalmune": "Kalmunai",
}

# RDHS reporting units in the weekly epi file (26), including Kalmunai.
# Aligned with dengue-shared/constants/rdhs.json; admin districts remain in districts.json (25).
RDHS_CODE_MAP: dict[str, str] = {
    "Colombo": "COL",
    "Gampaha": "GAM",
    "Kalutara": "KAL",
    "Kandy": "KAN",
    "Matale": "MAT",
    "Nuwara Eliya": "NUE",
    "Galle": "GAL",
    "Matara": "MTR",
    "Hambantota": "HAM",
    "Jaffna": "JAF",
    "Kilinochchi": "KIL",
    "Mannar": "MAN",
    "Vavuniya": "VAV",
    "Mullaitivu": "MUL",
    "Batticaloa": "BAT",
    "Ampara": "AMP",
    "Kalmunai": "KLM",
    "Trincomalee": "TRI",
    "Kurunegala": "KUR",
    "Puttalam": "PUT",
    "Anuradhapura": "ANU",
    "Polonnaruwa": "POL",
    "Badulla": "BAD",
    "Monaragala": "MON",
    "Ratnapura": "RAT",
    "Kegalle": "KEG",
}

RAW_COLUMNS = ["year", "week", "start.date", "end.date", "district", "cases"]
CASE_COLUMNS = ["year", "week", "start_date", "end_date", "district", "rdhs_code", "cases"]


def validate_cases(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate before casting; never resolve a conflicting count by input order."""
    out = frame[CASE_COLUMNS].copy()
    for col in ("year", "week", "cases"):
        nums = pd.to_numeric(out[col], errors="raise")
        if (nums.isna() | (nums < 0) | (nums % 1 != 0) | (nums > 2**31 - 1)).any():
            raise ValueError(f"{col} must contain non-negative integers")
        out[col] = nums.astype("int64")
    if not out.week.between(1, 53).all():
        raise ValueError("week must be in 1..53")
    for col in ("start_date", "end_date"):
        out[col] = pd.to_datetime(out[col], errors="raise")
        if out[col].isna().any() or out[col].ne(out[col].dt.normalize()).any():
            raise ValueError(f"invalid {col}")
    if out.rdhs_code.isna().any() or not out.district.map(RDHS_CODE_MAP).eq(out.rdhs_code).all():
        raise ValueError("invalid RDHS mapping")
    out = out.drop_duplicates()
    if out.duplicated(["year", "week", "rdhs_code"]).any():
        raise ValueError("conflicting district-week rows")
    calendar = out[["year", "week", "start_date", "end_date"]].drop_duplicates()
    if calendar.duplicated(["year", "week"]).any() or calendar.start_date.duplicated().any():
        raise ValueError("conflicting calendar dates")
    return out.reset_index(drop=True)


def audit_history(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain observed values only. Historical Saturday weeks are not ISO weeks."""
    if "source" in frame and not frame.source.eq("wer").all():
        raise ValueError("not WER history")
    df = validate_cases(frame)
    iso = df.start_date.dt.isocalendar()
    monday = df.year.ge(2026)
    invalid = (df.end_date - df.start_date).dt.days.ne(6) | (
        monday & (iso.day.ne(1) | iso.year.ne(df.year) | iso.week.ne(df.week))
    )
    issues = df[invalid].assign(reason="invalid_calendar")
    clean = df[~invalid & ((df.year < 2026) | ((df.year == 2026) & (df.week <= 37)))]
    clean = clean.sort_values(["rdhs_code", "start_date"]).reset_index(drop=True)
    gaps = []
    calendar = clean.drop_duplicates(["year", "week"]).sort_values("start_date")
    for year, group in calendar.groupby("year"):
        weeks = range(int(group.week.min()), int(group.week.max()) + 1)
        expected = pd.MultiIndex.from_product([[year], weeks, RDHS_CODE_MAP.values()],
                                               names=["year", "week", "rdhs_code"])
        observed = clean[clean.year == year].set_index(expected.names).index
        gaps.append(expected.difference(observed).to_frame(index=False).assign(reason="missing"))
    # Do not change week labels to bridge calendar regime changes.
    breaks = calendar.start_date.diff().dt.days.fillna(7).ne(7)
    transitions = calendar.loc[breaks, ["year", "week", "start_date"]].assign(reason="date_gap")
    return clean, pd.concat([issues, *gaps, transitions], ignore_index=True)


def load_raw_weekly_cases(path: str | Path) -> pd.DataFrame:
    """Load the raw Excel weekly cases sheet."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw file missing columns: {missing}")
    return df.copy()


def clean_weekly_cases(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return an analysis-ready weekly panel.

    - snake_case column names
    - standardized unit names + rdhs_code (includes Kalmunai)
    - typed dates / ints
    - sorted by name and start_date
    - collapse exact repetitions only
    """
    out = df.loc[:, RAW_COLUMNS].copy()
    out = out.rename(
        columns={
            "start.date": "start_date",
            "end.date": "end_date",
        }
    )

    out["district"] = (
        out["district"]
        .astype("string")
        .str.strip()
        .replace(DISTRICT_NAME_MAP)
    )
    unknown = sorted(set(out["district"]) - set(RDHS_CODE_MAP))
    if unknown:
        raise ValueError(f"Unexpected district/RDHS names after mapping: {unknown}")

    out["rdhs_code"] = out["district"].map(RDHS_CODE_MAP)

    return validate_cases(out).sort_values(
        ["district", "start_date", "year", "week"],
        kind="mergesort",
    ).reset_index(drop=True)


def save_processed_weekly_cases(
    df: pd.DataFrame,
    path: str | Path,
    *,
    sample_path: str | Path | None = None,
    sample_rows: int = 200,
) -> Path:
    """Write cleaned CSV to processed/; optionally a small sample CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    if sample_path is not None:
        sample_path = Path(sample_path)
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        df.head(sample_rows).to_csv(sample_path, index=False)

    return path


def build_processed_weekly_cases(
    raw_path: str | Path,
    processed_path: str | Path,
    *,
    sample_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load → clean → save. Returns the cleaned frame."""
    raw = load_raw_weekly_cases(raw_path)
    clean = clean_weekly_cases(raw)
    save_processed_weekly_cases(clean, processed_path, sample_path=sample_path)
    return clean
