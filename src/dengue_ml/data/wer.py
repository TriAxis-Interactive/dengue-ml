"""Fetch official WER reports, retain revisions, and materialize independent inputs."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import pandas as pd
import pdfplumber

from dengue_ml.data.actuals_source import (
    DEFAULT_TRAIN_CASES_PATH,
    WER_URL,
    WerArchive,
    verified_week,
)
from dengue_ml.data.preprocessing import (
    DISTRICT_NAME_MAP,
    RDHS_CODE_MAP,
    audit_history,
    clean_weekly_cases,
    load_raw_weekly_cases,
)

INDEX = "https://www.epid.gov.lk/weekly-epidemiological-report"
NDCU_PATH = Path("data/raw/actuals/srilanka_weekly_data_W38-W49_2026.xlsx")
# The local workbook covers W38-W49 only; official validation is VALIDATION_WEEKS.
WORKBOOK_WEEKS = range(38, 50)
OUTPUT = Path("data/processed")


def _key(value: str | None) -> str:
    return re.sub("[^a-z]", "", (value or "").lower())


NAMES = {_key(name): name for name in RDHS_CODE_MAP}
NAMES.update({_key(k): v for k, v in DISTRICT_NAME_MAP.items()})
NAMES.update({"moneragala": "Monaragala", "rathnapura": "Ratnapura",
              "kegalla": "Kegalle", "mulativu": "Mullaitivu",
              "kalmuney": "Kalmunai", "kilinochchi": "Kilinochchi"})


def covered_dates(text: str) -> tuple[date, date]:
    """Only consider ranges in the surveillance caption, never the masthead."""
    text = re.sub(r"(?<=\d)(?:th|nd|st|rd)\b", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text.replace(",", " "))
    caption = re.search(r"(?:surveillance|notifiable diseases|notifications of)[^:]{0,220}", text, re.I)
    if not caption:
        raise ValueError("no surveillance caption")
    section = text[caption.start():caption.start() + 250]
    sep = r"\s*(?:[-–—−]|to)\s*"
    numeric = re.search(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})" + sep
                        + r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})", section, re.I)
    if numeric:
        d, m, y, dd, mm, yy = map(int, numeric.groups())
        start, end = date(y, m, d), date(yy, mm, dd)
    else:
        match = re.search(r"\b(\d{1,2})(?:\s+([a-z]{3,9})\.?)?(?:\s+(\d{4}))?" + sep
                          + r"(\d{1,2})\s+([a-z]{3,9})\.?\s+(\d{4})", section, re.I)
        if not match:
            raise ValueError("missing covered dates")
        d, m, y, dd, mm, yy = match.groups()
        end = datetime.strptime(f"{dd} {mm[:3]} {yy}", "%d %b %Y").date()
        month = datetime.strptime((m or mm)[:3], "%b").month
        start = date(int(y) if y else end.year - int(month > end.month), month, int(d))
    if (end - start).days != 6 or start.weekday() != 0:
        raise ValueError("invalid Monday–Sunday coverage")
    return start, end


def _number(value: str | None) -> int:
    text = (value or "").strip()
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)", text):
        raise ValueError(f"unreadable notification count: {text!r}")
    return int(text.replace(",", ""))


def parse_table(caption: str, rows: list) -> pd.DataFrame:
    start, end = covered_dates(caption)
    year, week, _ = start.isocalendar()
    headers = [(i, j) for i, row in enumerate(rows) for j, cell in enumerate(row)
               if _key(cell) in {"dengue", "denguefever", "denguefeverdhf", "dfdhf"}]
    if len(headers) != 1:
        raise ValueError("missing or ambiguous dengue column")
    i, j = headers[0]
    # WER's merged disease heading spans A (weekly), B (cumulative).
    if i + 1 >= len(rows) or [_key(c) for c in rows[i + 1][j:j + 2]] not in (
        ["a", "b"], ["currentweek", "cumulative"], ["week", "cumulative"]
    ):
        raise ValueError("unverified current-week column")
    values, totals = [], []
    for row in rows[i + 2:]:
        if len(row) <= j:
            continue
        names = [_key(c) for c in row[:j] if _key(c)]
        if len(names) != 1:
            continue
        key = names[0]
        if key in {"total", "srilanka", "nationaltotal", "srilankatotal"}:
            totals.append(_number(row[j]))
        elif key in NAMES:
            name = NAMES[key]
            values.append(dict(year=year, week=week, start_date=start, end_date=end,
                               district=name, rdhs_code=RDHS_CODE_MAP[name], cases=_number(row[j])))
    if len(totals) != 1 or len(values) != 26:
        raise ValueError("missing or duplicate national total or RDHS")
    return verified_week(pd.DataFrame(values), totals[0])


def parse_pdf(raw: bytes) -> pd.DataFrame:
    panels = []
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        for page in pdf.pages:
            caption = page.extract_text()
            if not re.search("surveillance|notifiable diseases|notifications of", caption, re.I):
                continue
            for rows in page.extract_tables():
                for grid in (rows, list(zip(*rows, strict=True))):
                    try:
                        panels.append(parse_table(caption, grid))
                    except ValueError:
                        continue
    if len(panels) != 1:
        raise ValueError("no unique verified WER table; review the archived PDF manually")
    return panels[0]


def report_links(html: str) -> list[str]:
    links = []

    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "a":
                url = urljoin(INDEX, dict(attrs).get("href") or "")
                if WER_URL.fullmatch(url) and url not in links:
                    links.append(url)

    Links().feed(html)
    return links


def fetch(url: str) -> bytes:
    if url != INDEX and not WER_URL.fullmatch(url):
        raise ValueError("not an official WER URL")
    request = Request(url, headers={
        "User-Agent": "Mozilla/5.0 (compatible; DengueAware/1.0; +https://www.epid.gov.lk/)",
        "Accept": "text/html,application/pdf,*/*",
    })
    with urlopen(request, timeout=30) as response:
        if response.geturl() != url:
            raise ValueError("unexpected redirect")
        raw = response.read(32_000_001)
    if len(raw) > 32_000_000 or (url != INDEX and not raw.startswith(b"%PDF-")):
        raise ValueError("unexpected WER response")
    return raw


def crosscheck(path: Path, wer: pd.DataFrame) -> pd.DataFrame:
    """A diagnostic only: never expose a canonical 'cases' column."""
    raw = load_raw_weekly_cases(path)
    ndcu = clean_weekly_cases(raw)
    expected = len(WORKBOOK_WEEKS) * 26
    if len(raw) != expected or len(ndcu) != expected or set(ndcu.week) != set(WORKBOOK_WEEKS):
        raise ValueError("expected all 312 NDCU workbook observations")
    for _, group in ndcu.groupby("week"):
        verified_week(group, int(group.cases.sum()))
    if not ndcu.year.eq(2026).all() or not wer.source.eq("wer").all():
        raise ValueError("invalid crosscheck source")
    keys = ["year", "week", "rdhs_code"]
    result = ndcu.rename(columns={"cases": "ndcu_cases"}).merge(
        wer[keys + ["cases"]].rename(columns={"cases": "wer_cases"}),
        how="left", on=keys, validate="one_to_one",
    )
    return result.assign(source="ndcu", difference=result.ndcu_cases - result.wer_cases)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["history", "poll", "review", "snapshot", "crosscheck"])
    parser.add_argument("--url", action="append", help="specific official PDF; repeat as needed")
    parser.add_argument("--csv", type=Path, help="one reviewed WER week")
    parser.add_argument("--limit", type=int, default=16, help="first N archive links")
    args = parser.parse_args()
    archive = WerArchive()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.action == "history":
        clean, audit = audit_history(pd.read_csv(DEFAULT_TRAIN_CASES_PATH))
        clean.to_csv(OUTPUT / "wer_history.csv", index=False)
        audit.to_csv(OUTPUT / "wer_history_audit.csv", index=False)
        print(len(clean), "observations;", audit.reason.value_counts().to_dict())
        return 0
    if args.action == "crosscheck":
        frame = crosscheck(NDCU_PATH, archive.load_panel())
        frame.to_csv(OUTPUT / "ndcu_crosscheck.csv", index=False)
        print(len(frame), "NDCU observations;", frame.wer_cases.notna().sum(), "WER matches")
        return 0
    failed = False
    if args.action == "review":
        if not args.csv:
            parser.error("review requires --csv")
        archive.review(args.csv.read_bytes())
    if args.action == "poll":
        try:
            urls = args.url or report_links(fetch(INDEX).decode())[:args.limit]
            if not urls:
                raise ValueError("no English WER links discovered")
        except (OSError, ValueError) as error:
            print(INDEX, error, file=sys.stderr)
            return 1
        for url in urls:
            try:
                archive.ingest_pdf(fetch(url), url)
            except Exception as error:
                failed = True
                print(url, error, file=sys.stderr)
    print(json.dumps(archive.snapshot()))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
