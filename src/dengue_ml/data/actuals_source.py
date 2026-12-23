"""Weekly case actuals ingest and train-cut helpers (ADR 009 / 011).

Legacy CSV drops remain supported; verified WER snapshots use WerArchive.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

from dengue_ml.data.feature_engineering import load_processed_weekly_cases
from dengue_ml.data.preprocessing import CASE_COLUMNS, validate_cases

WEEKLY_CASES_REQUIRED_COLS = frozenset(
    {"year", "week", "start_date", "end_date", "district", "rdhs_code", "cases"}
)

# ADR 009 fixed train cut (inclusive).
TRAIN_CUT_YEAR = 2026
TRAIN_CUT_WEEK = 37

# Default artifact paths (holdout filename was an open item — locked here as the
# repo convention until amended).
DEFAULT_TRAIN_CASES_PATH = Path("data/processed/weekly_cases_clean.csv")
DEFAULT_HOLDOUT_CASES_PATH = Path(
    "data/processed/weekly_cases_holdout_2026w38_50.csv"
)
DEFAULT_ACTUALS_DROP_PATH = Path("data/raw/actuals/weekly_cases_drop.csv")


def epi_week_key(year: int, week: int) -> tuple[int, int]:
    """Comparable (year, week) key for ISO-style epi weeks used in the panel."""
    y = int(year)
    w = int(week)
    if w < 1 or w > 53:
        raise ValueError(f"week must be in 1..53, got {w}")
    return y, w


def assert_weekly_cases_schema(frame: pd.DataFrame) -> None:
    missing = sorted(WEEKLY_CASES_REQUIRED_COLS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def max_epi_week(frame: pd.DataFrame) -> tuple[int, int]:
    assert_weekly_cases_schema(frame)
    if frame.empty:
        raise ValueError("Cannot compute max epi week on an empty panel")
    idx = frame[["year", "week"]].astype(int).apply(tuple, axis=1)
    return max(idx)


def min_epi_week(frame: pd.DataFrame) -> tuple[int, int]:
    assert_weekly_cases_schema(frame)
    if frame.empty:
        raise ValueError("Cannot compute min epi week on an empty panel")
    idx = frame[["year", "week"]].astype(int).apply(tuple, axis=1)
    return min(idx)


def filter_through_epi_week(
    frame: pd.DataFrame,
    year: int,
    week: int,
) -> pd.DataFrame:
    """Keep rows with (year, week) ≤ the given closed epi week."""
    assert_weekly_cases_schema(frame)
    cut = epi_week_key(year, week)
    keys = frame[["year", "week"]].astype(int).apply(
        lambda r: epi_week_key(int(r["year"]), int(r["week"])),
        axis=1,
    )
    out = frame.loc[keys.map(lambda k: k <= cut)].copy()
    return out.sort_values(["rdhs_code", "start_date"], kind="mergesort").reset_index(
        drop=True
    )


def filter_epi_week(frame: pd.DataFrame, year: int, week: int) -> pd.DataFrame:
    """Keep only the single closed epi week (production arrival rule)."""
    assert_weekly_cases_schema(frame)
    y, w = epi_week_key(year, week)
    out = frame.loc[
        (frame["year"].astype(int) == y) & (frame["week"].astype(int) == w)
    ].copy()
    return out.sort_values(["rdhs_code", "start_date"], kind="mergesort").reset_index(
        drop=True
    )


def assert_at_most_epi_week(
    frame: pd.DataFrame,
    year: int = TRAIN_CUT_YEAR,
    week: int = TRAIN_CUT_WEEK,
    *,
    label: str = "panel",
) -> None:
    """Raise if any row is after the inclusive cut (train leakage guard)."""
    if frame.empty:
        return
    observed = max_epi_week(frame)
    cut = epi_week_key(year, week)
    if observed > cut:
        raise ValueError(
            f"{label} extends to {observed[0]}w{observed[1]:02d}, "
            f"but must be ≤ {cut[0]}w{cut[1]:02d}"
        )


def assert_in_epi_week_range(
    frame: pd.DataFrame,
    *,
    min_year: int,
    min_week: int,
    max_year: int,
    max_week: int,
    label: str = "panel",
) -> None:
    """Raise if any row falls outside the inclusive [min, max] epi range."""
    if frame.empty:
        raise ValueError(f"{label} is empty")
    lo = epi_week_key(min_year, min_week)
    hi = epi_week_key(max_year, max_week)
    observed_min = min_epi_week(frame)
    observed_max = max_epi_week(frame)
    if observed_min < lo or observed_max > hi:
        raise ValueError(
            f"{label} spans {observed_min[0]}w{observed_min[1]:02d}–"
            f"{observed_max[0]}w{observed_max[1]:02d}, "
            f"expected within {lo[0]}w{lo[1]:02d}–{hi[0]}w{hi[1]:02d}"
        )


def assert_no_holdout_leakage(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    train_cut_year: int = TRAIN_CUT_YEAR,
    train_cut_week: int = TRAIN_CUT_WEEK,
) -> None:
    """
    Ensure train respects the cut and does not share (rdhs_code, year, week)
    keys with holdout.
    """
    assert_at_most_epi_week(
        train,
        train_cut_year,
        train_cut_week,
        label="train panel",
    )
    if holdout.empty:
        return
    train_keys = set(
        zip(
            train["rdhs_code"].astype(str),
            train["year"].astype(int),
            train["week"].astype(int),
            strict=True,
        )
    )
    hold_keys = set(
        zip(
            holdout["rdhs_code"].astype(str),
            holdout["year"].astype(int),
            holdout["week"].astype(int),
            strict=True,
        )
    )
    overlap = train_keys & hold_keys
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            f"Holdout leaks into train for {len(overlap)} keys; e.g. {sample}"
        )


def load_train_cases_panel(
    path: str | Path = DEFAULT_TRAIN_CASES_PATH,
    *,
    cut_year: int = TRAIN_CUT_YEAR,
    cut_week: int = TRAIN_CUT_WEEK,
) -> pd.DataFrame:
    """
    Load a weekly cases CSV and keep only rows ≤ the ADR 009 train cut.

    The on-disk panel may extend past the cut (e.g. full history through later
    2026 weeks). Callers must use this filtered frame for training — never the
    raw uncut panel — so holdout weeks cannot leak into features.
    """
    frame = load_processed_weekly_cases(path)
    train = filter_through_epi_week(frame, cut_year, cut_week)
    assert_at_most_epi_week(train, cut_year, cut_week, label=f"train from {path}")
    return train


def extract_holdout_cases_panel(
    path: str | Path,
    *,
    min_year: int = 2026,
    min_week: int = 38,
    max_year: int = 2026,
    max_week: int = 51,
) -> pd.DataFrame:
    """Slice holdout weeks from a full panel and assert the expected range."""
    frame = load_processed_weekly_cases(path)
    lo = epi_week_key(min_year, min_week)
    hi = epi_week_key(max_year, max_week)
    keys = frame[["year", "week"]].astype(int).apply(
        lambda r: epi_week_key(int(r["year"]), int(r["week"])),
        axis=1,
    )
    holdout = frame.loc[keys.map(lambda k: lo <= k <= hi)].copy()
    holdout = holdout.sort_values(
        ["rdhs_code", "start_date"], kind="mergesort"
    ).reset_index(drop=True)
    assert_in_epi_week_range(
        holdout,
        min_year=min_year,
        min_week=min_week,
        max_year=max_year,
        max_week=max_week,
        label=f"holdout from {path}",
    )
    return holdout


@runtime_checkable
class ActualsSource(Protocol):
    """Pluggable weekly actuals (ADR 011)."""

    def load_panel(self) -> pd.DataFrame:
        """Full panel available from this source (sorted)."""
        ...

    def load_closed_week(self, year: int, week: int) -> pd.DataFrame:
        """Actuals for the single epi week that just closed."""
        ...

    def load_through(self, year: int, week: int) -> pd.DataFrame:
        """Actuals with (year, week) ≤ the given closed week."""
        ...


class CsvActualsSource:
    """
    v1 ActualsSource: read a schema-compatible weekly cases CSV.

    Used for production weekly drops and for the walk-forward holdout CSV.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_panel(self) -> pd.DataFrame:
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Actuals CSV not found: {self.path}. "
                "Place a weekly_cases_clean-schema file there, or pass another path."
            )
        return load_processed_weekly_cases(self.path)

    def load_closed_week(self, year: int, week: int) -> pd.DataFrame:
        return filter_epi_week(self.load_panel(), year, week)

    def load_through(self, year: int, week: int) -> pd.DataFrame:
        return filter_through_epi_week(self.load_panel(), year, week)


WER_COLUMNS = CASE_COLUMNS + ["source", "available_at"]
WER_URL = re.compile(
    r"https://(?:www\.)?epid\.gov\.lk/(?:epid/public/)?storage/post/pdfs/en_[^/?#]+\.pdf",
    re.I,
)
# Official development window: 2026 W38-W50 inclusive.
VALIDATION_WEEKS = range(38, 51)


def _timestamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("timestamp must include UTC offset")
    return stamp.astimezone(UTC)


def verified_week(frame: pd.DataFrame, total: int) -> pd.DataFrame:
    df = validate_cases(frame)
    if len(frame) != 26 or df.rdhs_code.nunique() != 26 or df.start_date.nunique() != 1:
        raise ValueError("expected exactly 26 distinct RDHS for one week")
    start = df.start_date.iloc[0].date()
    year, week, day = start.isocalendar()
    if (day != 1 or not df.year.eq(year).all() or not df.week.eq(week).all()
            or not df.end_date.eq(pd.Timestamp(start) + pd.Timedelta(days=6)).all()):
        raise ValueError("dates do not match covered week")
    if df.cases.sum() != total:
        raise ValueError("weekly total mismatch")
    return df.sort_values("rdhs_code").reset_index(drop=True)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"checksum mismatch: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)


class WerArchive:
    """Single-writer, content-addressed raw evidence and verified weekly revisions."""

    def __init__(self, root: Path = Path("data/raw/wer")):
        self.root = Path(root)

    def review(self, raw: bytes) -> None:
        df = pd.read_csv(io.BytesIO(raw), dtype=str)
        metadata = {"source", "source_url", "available_at", "reviewed_by", "weekly_total"}
        if set(df.columns) != set(CASE_COLUMNS) | metadata or len(df) != 26:
            raise ValueError("invalid reviewed CSV schema or row count")
        for key in metadata:
            if df[key].isna().any() or df[key].nunique() != 1 or not df[key].iloc[0].strip():
                raise ValueError(f"missing or inconsistent {key}")
        row = df.iloc[0]
        if row.source != "wer" or not WER_URL.fullmatch(row.source_url):
            raise ValueError("expected official English WER source")
        for key in ("year", "week", "cases", "weekly_total"):
            if not df[key].str.fullmatch(r"[0-9]+").fillna(False).all():
                raise ValueError(f"invalid {key}")
        panel = verified_week(df, int(row.weekly_total))
        self._record(raw, row.source_url, panel, _timestamp(row.available_at), row.reviewed_by)

    def ingest_pdf(self, raw: bytes, url: str) -> None:
        from dengue_ml.data.wer import parse_pdf

        if not WER_URL.fullmatch(url):
            raise ValueError("untrusted WER URL")
        _write_once(self.root / "raw" / f"{_digest(raw)}.pdf", raw)
        self._record(raw, url, parse_pdf(raw), datetime.now(UTC), None)

    def _record(self, raw, url, panel, available, reviewer):
        now = datetime.now(UTC)
        local = available.astimezone(timezone(timedelta(hours=5, minutes=30)))
        if local.date() <= panel.end_date.iloc[0].date() or available > now:
            raise ValueError("availability precedes week close or is in the future")
        sha = _digest(raw)
        ext = "csv" if reviewer else "pdf"
        _write_once(self.root / "raw" / f"{sha}.{ext}", raw)
        for record in self._records():
            if record["sha256"] == sha:
                return
            if (record["start_date"] == panel.start_date.iloc[0].date().isoformat()
                    and _timestamp(record["available_at"]) == available):
                raise ValueError("ambiguous revision at identical availability")
        record = dict(source="wer", source_url=url, sha256=sha, reviewed_by=reviewer,
                      retrieved_at=now.isoformat(), available_at=available.isoformat(),
                      start_date=panel.start_date.iloc[0].date().isoformat(),
                      weekly_total=int(panel.cases.sum()), panel=panel.to_csv(index=False))
        content = json.dumps(record, sort_keys=True).encode()
        _write_once(self.root / "revisions" / f"{_digest(content)}.json", content)

    def _records(self):
        for path in sorted((self.root / "revisions").glob("*.json")):
            content = path.read_bytes()
            if path.stem != _digest(content):
                raise ValueError(f"revision checksum mismatch: {path}")
            record = json.loads(content)
            ext = "csv" if record["reviewed_by"] else "pdf"
            raw = self.root / "raw" / f"{record['sha256']}.{ext}"
            if _digest(raw.read_bytes()) != record["sha256"]:
                raise ValueError(f"raw checksum mismatch: {raw}")
            yield record

    def load_panel(self, *, as_of: str | None = None) -> pd.DataFrame:
        cutoff = _timestamp(as_of) if as_of else datetime.now(UTC)
        latest = {}
        for record in self._records():
            key = record["start_date"]
            if _timestamp(record["available_at"]) > cutoff:
                continue
            if key not in latest or record["available_at"] > latest[key]["available_at"]:
                latest[key] = record
        if not latest:
            return pd.DataFrame(columns=WER_COLUMNS)
        frames = []
        for record in latest.values():
            panel = verified_week(pd.read_csv(io.StringIO(record["panel"])), record["weekly_total"])
            frames.append(panel.assign(source="wer", available_at=record["available_at"]))
        return pd.concat(frames).sort_values(["rdhs_code", "start_date"]).reset_index(drop=True)

    def load_closed_week(self, year: int, week: int) -> pd.DataFrame:
        return filter_epi_week(self.load_panel(), year, week)

    def load_through(self, year: int, week: int) -> pd.DataFrame:
        panel = self.load_panel()
        return filter_through_epi_week(panel, year, week) if len(panel) else panel

    def snapshot(self, output: Path = Path("data/processed")) -> dict:
        panel = self.load_panel()
        data = panel[panel.year.eq(2026) & panel.week.isin(VALIDATION_WEEKS)]
        pending = sorted(set(VALIDATION_WEEKS) - set(data.week))
        raw = data.to_csv(index=False).encode()
        version = _digest(raw)
        _write_once(output / "wer_snapshots" / f"{version}.csv", raw)
        expected = len(VALIDATION_WEEKS) * 26
        status = dict(version=version, rows=len(data), pending=pending, complete=len(data) == expected)
        for name, payload in (("wer_actuals.csv", raw), ("wer_actuals.json", json.dumps(status).encode())):
            tmp = output / (name + ".tmp")
            tmp.write_bytes(payload)
            tmp.replace(output / name)
        return status
