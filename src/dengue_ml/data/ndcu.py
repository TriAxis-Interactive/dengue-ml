"""Fetch NDCU weekly suspected-case reports from dengue.health.gov.lk."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from datetime import UTC, date, datetime, time, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

import pandas as pd
import pdfplumber

from dengue_ml.data.actuals_source import (
    _digest,
    _timestamp,
    _write_once,
    filter_epi_week,
    filter_through_epi_week,
    verified_week,
)
from dengue_ml.data.preprocessing import CASE_COLUMNS, DISTRICT_NAME_MAP, RDHS_CODE_MAP

INDEX = "https://www.dengue.health.gov.lk/weekly-report/"
HOST = "www.dengue.health.gov.lk"
NDCU_URL = re.compile(
    r"https://(?:www\.)?dengue\.health\.gov\.lk/wp-content/uploads/\d{4}/\d{2}/"
    r"[Ww]eekly-[Dd]engue-[Uu]pdate-[^/?#]+\.pdf"
)
VALIDATION_WEEKS = range(38, 51)
FIRST_LABEL_WEEK = 38
COLOMBO = timezone(timedelta(hours=5, minutes=30))
OUTPUT = Path("data/processed")
COLUMNS = CASE_COLUMNS + ["source", "available_at", "source_url", "simulated_availability"]
CAPTION = re.compile(
    r"Week\s+(\d{1,2})\s*\(\s*(\d{1,2})(?:st|nd|rd|th)?"
    r"(?:\s+([A-Za-z]+))?(?:\s+(\d{4}))?\s*[-–—−]\s*"
    r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s+(\d{4})\s*\)",
    re.I,
)


def _key(value: str | None) -> str:
    return re.sub("[^a-z]", "", (value or "").lower())


NAMES = {_key(name): name for name in RDHS_CODE_MAP}
NAMES.update({_key(alias): canonical for alias, canonical in DISTRICT_NAME_MAP.items()})
NAMES.update({
    "moneragala": "Monaragala", "rathnapura": "Ratnapura", "kegalla": "Kegalle",
    "mulativu": "Mullaitivu", "kalmuney": "Kalmunai", "nuwaraeliya": "Nuwara Eliya",
})


def covered_week(text: str) -> tuple[int, date, date]:
    """Read the report caption, never the filename or issue masthead."""
    match = CAPTION.search(re.sub(r"\s+", " ", text or ""))
    if not match:
        raise ValueError("missing NDCU week caption")
    week, start_day, start_month, start_year, end_day, end_month, end_year = match.groups()
    end = datetime.strptime(f"{int(end_day)} {end_month[:3]} {end_year}", "%d %b %Y").date()
    month = datetime.strptime((start_month or end_month)[:3], "%b").month
    year = int(start_year) if start_year else end.year - int(month > end.month)
    start = date(year, month, int(start_day))
    iso_year, iso_week, iso_day = start.isocalendar()
    if (end - start).days != 6 or iso_day != 1 or iso_week != int(week) or iso_year != start.year:
        raise ValueError("caption dates do not match the ISO week")
    return int(week), start, end


def _count(value: str | None) -> int | None:
    text = re.sub(r"\s+", "", value or "")
    if not text:
        return None
    if text.lower() in {"nil", "ni", "-"}:
        return 0
    text = text.replace("*", "").replace(",", "")
    if not re.fullmatch(r"\d+", text):
        raise ValueError(f"unreadable NDCU count: {value!r}")
    return int(text)


def _name(value: str | None) -> str | None:
    key = _key(value)
    if not key or key.startswith("total"):
        return None
    return NAMES.get(key)


def _column_count(table: list, index: int, column: int) -> int:
    value = _count(table[index][column] if len(table[index]) > column else None)
    if value is not None:
        return value
    for neighbor in (index - 1, index + 1):
        if 0 <= neighbor < len(table) and not _name(table[neighbor][0] if table[neighbor] else None):
            value = _count(table[neighbor][column] if len(table[neighbor]) > column else None)
            if value is not None:
                return value
    raise ValueError("missing district count")


def parse_table(caption: str, table: list) -> pd.DataFrame:
    week, start, end = covered_week(caption)
    if not table or max(len(row) for row in table) < 7:
        raise ValueError("unexpected NDCU table shape")
    header = next((row for row in table if sum(bool(re.fullmatch(r"\d{1,2}", str(cell or "").strip()))
                                             for cell in row) >= 4), None)
    if header is None or str(header[4]).strip() != str(week):
        raise ValueError("current-week column is not the covered week")
    values, totals = [], []
    for index, row in enumerate(table):
        label = row[0] if row else None
        if _key(label).startswith("total"):
            totals.append(_column_count(table, index, 4))
            continue
        district = _name(label)
        if district is None:
            continue
        values.append(dict(
            year=start.year, week=week, start_date=start, end_date=end,
            district=district, rdhs_code=RDHS_CODE_MAP[district],
            cases=_column_count(table, index, 4),
        ))
    if len(totals) != 1 or len(values) != 26 or len({row["rdhs_code"] for row in values}) != 26:
        raise ValueError("missing or duplicate national total or RDHS")
    return verified_week(pd.DataFrame(values), totals[0])


def parse_pdf(raw: bytes) -> pd.DataFrame:
    panels = []
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        caption = "\n".join(page.extract_text() or "" for page in pdf.pages[:1])
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                names = [str(row[0] or "") for row in table if row]
                if not any(name.startswith("Colombo") for name in names):
                    continue
                if not any(_key(name).startswith("total") for name in names):
                    continue
                try:
                    panels.append(parse_table(caption, table))
                except ValueError:
                    continue
    if len(panels) != 1:
        raise ValueError("no unique verified NDCU district table")
    return panels[0]


def report_links(html: str, base: str = INDEX) -> list[str]:
    links = []

    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "a":
                url = urljoin(base, dict(attrs).get("href") or "")
                if NDCU_URL.fullmatch(url) and url not in links:
                    links.append(url)

    Links().feed(html)
    return links


def _allowed(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.hostname in {HOST, "dengue.health.gov.lk"}


def fetch(url: str) -> bytes:
    if url != INDEX and not url.startswith(INDEX) and not NDCU_URL.fullmatch(url):
        raise ValueError("not an official NDCU URL")
    request = Request(url, headers={
        "User-Agent": "Mozilla/5.0 (compatible; DengueAware/1.0; +https://www.dengue.health.gov.lk/)",
        "Accept": "text/html,application/pdf,*/*",
    })
    with urlopen(request, timeout=30) as response:
        final = response.geturl()
        if not _allowed(final):
            raise ValueError("unexpected redirect")
        raw = response.read(32_000_001)
    if len(raw) > 32_000_000 or (NDCU_URL.fullmatch(url) and not raw.startswith(b"%PDF-")):
        raise ValueError("unexpected NDCU response")
    return raw


def discover(fetch_page=fetch) -> list[str]:
    links = []
    for page in range(1, 8):
        url = INDEX if page == 1 else f"{INDEX}page/{page}/"
        found = report_links(fetch_page(url).decode("utf-8", "replace"), url)
        fresh = [item for item in found if item not in links]
        if not fresh:
            break
        links.extend(fresh)
    if not links:
        raise ValueError("no NDCU weekly PDF links discovered")
    return links


def simulated_available(end: date) -> datetime:
    """NDCU pages do not publish a release time; assume Monday 00:00 after close."""
    return datetime.combine(end + timedelta(days=1), time(0, 0), COLOMBO)


class NdcuArchive:
    """Content-addressed NDCU PDFs and the latest verified revision of each week."""

    def __init__(self, root: Path = Path("data/raw/ndcu")):
        self.root = Path(root)

    def ingest_pdf(self, raw: bytes, url: str, *, retrieved_at: datetime | None = None) -> None:
        if not NDCU_URL.fullmatch(url):
            raise ValueError("untrusted NDCU URL")
        panel = parse_pdf(raw)
        retrieved = retrieved_at or datetime.now(UTC)
        if retrieved.tzinfo is None:
            raise ValueError("retrieval timestamp must include UTC offset")
        retrieved = retrieved.astimezone(UTC)
        end = panel.end_date.iloc[0].date()
        simulated = simulated_available(end)
        if retrieved < simulated.astimezone(UTC):
            raise ValueError("retrieval precedes week close")
        sha = _digest(raw)
        _write_once(self.root / "raw" / f"{sha}.pdf", raw)
        for record in self._records():
            if record["sha256"] == sha:
                return
        record = dict(
            source="ndcu", source_url=url, sha256=sha, retrieved_at=retrieved.isoformat(),
            available_at=retrieved.isoformat(), simulated_available_at=simulated.isoformat(),
            simulated_availability=True, start_date=panel.start_date.iloc[0].date().isoformat(),
            week=int(panel.week.iloc[0]), year=int(panel.year.iloc[0]),
            weekly_total=int(panel.cases.sum()), panel=panel.to_csv(index=False),
        )
        content = json.dumps(record, sort_keys=True).encode()
        _write_once(self.root / "revisions" / f"{_digest(content)}.json", content)

    def _records(self):
        folder = self.root / "revisions"
        if not folder.exists():
            return
        for path in sorted(folder.glob("*.json")):
            content = path.read_bytes()
            if path.stem != _digest(content):
                raise ValueError(f"revision checksum mismatch: {path}")
            record = json.loads(content)
            raw = self.root / "raw" / f"{record['sha256']}.pdf"
            if _digest(raw.read_bytes()) != record["sha256"]:
                raise ValueError(f"raw checksum mismatch: {raw}")
            yield record

    def load_panel(self, *, as_of: str | None = None) -> pd.DataFrame:
        cutoff = _timestamp(as_of) if as_of else datetime.now(UTC)
        latest = {}
        for record in self._records():
            if _timestamp(record["available_at"]) > cutoff:
                continue
            key = record["start_date"]
            previous = latest.get(key)
            if previous is None or record["retrieved_at"] > previous["retrieved_at"]:
                latest[key] = record
        if not latest:
            return pd.DataFrame(columns=COLUMNS)
        frames = []
        for record in latest.values():
            panel = verified_week(pd.read_csv(io.StringIO(record["panel"])), record["weekly_total"])
            frames.append(panel.assign(
                source="ndcu", available_at=record["available_at"], source_url=record["source_url"],
                simulated_availability=record["simulated_availability"],
            ))
        return pd.concat(frames).sort_values(["rdhs_code", "start_date"]).reset_index(drop=True)

    def load_closed_week(self, year: int, week: int) -> pd.DataFrame:
        return filter_epi_week(self.load_panel(), year, week)

    def load_through(self, year: int, week: int) -> pd.DataFrame:
        panel = self.load_panel()
        return filter_through_epi_week(panel, year, week) if len(panel) else panel

    def snapshot(self, output: Path = OUTPUT) -> dict:
        panel = self.load_panel()
        if len(panel):
            data = panel.loc[
                (panel.year.gt(2026)) | (panel.year.eq(2026) & panel.week.ge(FIRST_LABEL_WEEK))
            ].copy()
        else:
            data = panel
        present = set(data.loc[data.year.eq(2026), "week"]) if len(data) else set()
        pending = sorted(set(VALIDATION_WEEKS) - present)
        expected = len(VALIDATION_WEEKS) * 26
        validation_rows = int(data.year.eq(2026).mul(data.week.isin(VALIDATION_WEEKS)).sum()) if len(data) else 0
        raw = data.to_csv(index=False).encode()
        version = _digest(raw)
        output.mkdir(parents=True, exist_ok=True)
        _write_once(output / "ndcu_snapshots" / f"{version}.csv", raw)
        status = dict(
            version=version, rows=len(data), validation_rows=validation_rows,
            pending=pending, complete=validation_rows == expected and not pending,
            source="ndcu", series="suspected_cases",
        )
        for name, payload in (
            ("ndcu_actuals.csv", raw),
            ("ndcu_actuals.json", json.dumps(status).encode()),
        ):
            tmp = output / (name + ".tmp")
            tmp.write_bytes(payload)
            tmp.replace(output / name)
        return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["poll", "snapshot"])
    parser.add_argument("--url", action="append", help="specific official PDF; repeat as needed")
    args = parser.parse_args(argv)
    archive = NdcuArchive()
    failed = False
    if args.action == "poll":
        try:
            urls = args.url or discover()
        except (OSError, ValueError) as error:
            print(INDEX, error, file=sys.stderr)
            return 1
        for url in urls:
            week = re.search(r"[Ww]eek-(\d{1,2})", url)
            if week and int(week.group(1)) < FIRST_LABEL_WEEK:
                continue
            try:
                archive.ingest_pdf(fetch(url), url)
            except Exception as error:
                failed = True
                print(url, error, file=sys.stderr)
    print(json.dumps(archive.snapshot()))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
