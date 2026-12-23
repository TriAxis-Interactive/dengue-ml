from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from dengue_ml.data import ndcu
from dengue_ml.data.preprocessing import RDHS_CODE_MAP

URL = "https://www.dengue.health.gov.lk/wp-content/uploads/2026/09/Weekly-Dengue-Update-2026-Week-38-2.pdf"


def table(week=38, counts=None):
    counts = list(range(26) if counts is None else counts)
    rows = [
        ["", "No. of cases", None, None, None, None, None],
        [None, "", None, "", None, f"Up to Week {week}", None],
        ["District/", "2025", None, "2026", None, None, None],
        ["RDHS", "", None, "", None, "", ""],
        ["", "Week", "Week", "Week", "Week", "2025", "2026"],
        [None, str(week - 1), str(week), str(week - 1), str(week), "", ""],
    ]
    for name, value in zip(RDHS_CODE_MAP, counts, strict=True):
        cell = "Nil" if value == 0 else f"{value}*"
        rows.append([name + ("*" if name == "Kalmunai" else ""), "1", "1", "1", cell, "1", "1"])
    rows.append(["Total*", "1", "1", "1", str(sum(counts)), "1", "1"])
    return rows


def caption(week=38):
    start = date.fromisocalendar(2026, week, 1)
    end = date.fromisocalendar(2026, week, 7)
    return f"WEEKLY DENGUE UPDATE Week {week} ({start.day}th – {end.day}th {end:%B %Y})"


def test_official_validation_window_is_shared():
    from dengue_ml.data import actuals_source
    from dengue_ml.forecasting.benchmark import WEEKS

    assert list(actuals_source.VALIDATION_WEEKS) == list(range(38, 51))
    assert list(ndcu.VALIDATION_WEEKS) == list(actuals_source.VALIDATION_WEEKS)
    assert WEEKS == 13


def test_caption_and_current_week_column():
    frame = ndcu.parse_table(caption(), table())
    assert set(frame.week) == {38}
    assert frame.start_date.iloc[0] == pd.Timestamp("2026-09-14")
    assert frame.set_index("rdhs_code").cases["COL"] == 0
    assert frame.cases.sum() == sum(range(26))
    bad = table()
    bad[-1][4] = "999"
    with pytest.raises(ValueError):
        ndcu.parse_table(caption(), bad)
    shifted = table()
    shifted[5][4] = "37"
    with pytest.raises(ValueError, match="current-week"):
        ndcu.parse_table(caption(), shifted)


def test_split_district_row_keeps_current_week():
    rows = table()
    galle = next(i for i, row in enumerate(rows) if row[0] == "Galle")
    previous = int(str(rows[galle][4]).replace("*", ""))
    rows[galle] = ["Galle", None, None, None, "66", None, None]
    rows.insert(galle, ["", "31", "29", "70*", "", "1", "1"])
    rows[-1][4] = str(sum(range(26)) - previous + 66)
    frame = ndcu.parse_table(caption(), rows)
    assert frame.set_index("rdhs_code").cases["GAL"] == 66


def test_discovery_rejects_foreign_hosts():
    html = (
        f'<a href="{URL}">Week 38</a>'
        '<a href="https://evil.example/Weekly-Dengue-Update-2026-Week-38.pdf">x</a>'
        '<a href="/wp-content/uploads/2026/06/weekly-dengue-update-2026-week-23.pdf">y</a>'
    )
    assert ndcu.report_links(html) == [
        URL,
        "https://www.dengue.health.gov.lk/wp-content/uploads/2026/06/weekly-dengue-update-2026-week-23.pdf",
    ]


def test_snapshot_keeps_post_w37_weeks_and_latest_revision(tmp_path, monkeypatch):
    archive = ndcu.NdcuArchive(tmp_path)
    first = ndcu.parse_table(caption(), table())
    revised = first.assign(cases=first.cases + 1)

    def fake_parse(raw):
        return revised if raw == b"revised" else first

    monkeypatch.setattr(ndcu, "parse_pdf", fake_parse)
    archive.ingest_pdf(b"first", URL, retrieved_at=pd.Timestamp("2026-09-22T09:00:00Z").to_pydatetime())
    archive.ingest_pdf(b"revised", URL, retrieved_at=pd.Timestamp("2026-09-23T09:00:00Z").to_pydatetime())
    status = archive.snapshot(tmp_path / "out")
    out = pd.read_csv(tmp_path / "out/ndcu_actuals.csv")
    assert status["pending"] == list(range(39, 51)) and not status["complete"]
    assert len(out) == 26 and set(out.source) == {"ndcu"}
    assert out.cases.sum() == first.cases.sum() + 26
    next((tmp_path / "raw").glob("*.pdf")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        archive.load_panel()


@pytest.mark.parametrize("week", [38, 50])
def test_local_probe_pdf_matches_published_total(week):
    path = Path(f"data/raw/ndcu_probe/week-{week}.pdf")
    if not path.exists():
        pytest.skip("local NDCU probe PDF is absent")
    frame = ndcu.parse_pdf(path.read_bytes())
    assert set(frame.week) == {week} and len(frame) == 26
    assert frame.cases.sum() == {38: 1276, 50: 2767}[week]
