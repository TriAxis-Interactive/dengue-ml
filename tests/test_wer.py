from datetime import date

import pandas as pd
import pytest

from dengue_ml.data import preprocessing as prep
from dengue_ml.data import actuals_source as source

URL = "https://www.epid.gov.lk/epid/public/storage/post/pdfs/en_abc_Vol_53_no_39-english.pdf"


def panel(week=38):
    start = date.fromisocalendar(2026, week, 1)
    return pd.DataFrame({
        "year": 2026, "week": week, "start_date": start.isoformat(),
        "end_date": date.fromisocalendar(2026, week, 7).isoformat(),
        "district": list(prep.RDHS_CODE_MAP), "rdhs_code": list(prep.RDHS_CODE_MAP.values()),
        "cases": range(26),
    })


def reviewed():
    return panel().assign(source="wer", available_at="2026-09-22T09:30:00+05:30",
                          source_url=URL, reviewed_by="unit-reviewer", weekly_total=325)


def test_reject_conflicting_or_truncated_raw_counts():
    raw = panel().rename(columns={"start_date": "start.date", "end_date": "end.date"})
    with pytest.raises(ValueError, match="conflict"):
        prep.clean_weekly_cases(pd.concat([raw, raw.iloc[:1].assign(cases=50)]))
    with pytest.raises(ValueError, match="integer"):
        prep.clean_weekly_cases(raw.assign(cases=1.25))


def test_history_flags_calendar_exclusions_and_missing_units():
    bad = panel(53).assign(start_date="2025-12-20", end_date="2025-12-26")
    history = pd.concat([bad, panel(7).query("rdhs_code != 'PUT'"), panel(9), panel()])
    clean, audit = prep.audit_history(history)
    assert set(clean.week) == {7, 9}
    assert len(clean) == 51
    assert audit.query("week == 7").rdhs_code.tolist() == ["PUT"]
    assert len(audit.query("week == 8 and reason == 'missing'")) == 26
    assert len(audit.query("week == 53")) == 26


@pytest.mark.parametrize("column,value", [
    ("source", "ndcu"), ("reviewed_by", " "), ("cases", -1), ("cases", 0.5),
    ("weekly_total", 100), ("rdhs_code", "XX"), ("source_url", "https://evil.example/a.pdf"),
    ("available_at", "2026-09-21"), ("available_at", "2026-09-20T12:00:00Z"),
    ("start_date", "2026-09-21"), ("week", 39),
])
def test_unverified_review_never_enters_snapshot(tmp_path, column, value):
    archive = source.WerArchive(tmp_path)
    with pytest.raises(ValueError):
        archive.review(reviewed().assign(**{column: value}).to_csv(index=False).encode())
    assert archive.load_panel().empty


def test_immutable_revisions_and_asof_snapshot(tmp_path):
    archive = source.WerArchive(tmp_path)
    first = reviewed()
    archive.review(first.to_csv(index=False).encode())
    second = first.assign(cases=2, weekly_total=52, available_at="2026-10-01T00:00:00Z")
    archive.review(second.to_csv(index=False).encode())
    archive.review(first.to_csv(index=False).encode())
    assert archive.load_closed_week(2026, 38).cases.sum() == 52
    assert archive.load_panel(as_of="2026-09-29T00:00:00Z").cases.sum() == 325
    assert archive.load_panel(as_of="2026-09-21T00:00:00Z").empty
    with pytest.raises(ValueError):
        archive.review(first.iloc[:-1].to_csv(index=False).encode())
    with pytest.raises(ValueError):
        archive.review(first.assign(cases=1, weekly_total=26).to_csv(index=False).encode())
    result = archive.snapshot(tmp_path / "out")
    assert not result["complete"] and result["pending"] == list(range(39, 50))
    assert len(pd.read_csv(tmp_path / "out/wer_actuals.csv")) == 26
    next(tmp_path.glob("raw/*.csv")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        archive.load_panel()


def test_table_uses_covered_week_not_issue_or_cumulative():
    from dengue_ml.data.wer import parse_table

    title = "Vol 53 No 39\nTable 1: Surveillance of Notifiable Diseases 14/09/2026 - 20/09/2026"
    rows = [["RDHS", "Other", "Dengue Fever", None], ["", "A", "A", "B"]]
    rows += [[name, "9", str(i), "800"] for i, name in enumerate(prep.RDHS_CODE_MAP)]
    rows += [["Sri Lanka", "234", "325", "20800"]]
    frame = parse_table(title, rows)
    assert set(frame.week) == {38}
    assert frame.set_index("rdhs_code").cases["GAM"] == 1
    rows[-1][2] = "324"
    with pytest.raises(ValueError):
        parse_table(title, rows)


def test_discovery_official_english_only():
    from dengue_ml.data.wer import report_links

    alt = "https://www.epid.gov.lk/storage/post/pdfs/en_abc_Vol_53_no_40-english.pdf"
    html = (
        f'<a href="{URL}">English</a><a href="{alt}">alt</a>'
        '<a href="https://fake.example/en_a.pdf">x</a>'
    )
    assert report_links(html) == [URL, alt]


def test_ndcu_cannot_become_wer(tmp_path):
    from dengue_ml.data.wer import crosscheck

    raw = pd.concat([panel(i) for i in range(38, 50)])
    path = tmp_path / "ndcu.xlsx"
    raw.rename(columns={"start_date": "start.date", "end_date": "end.date"}).to_excel(path, index=False)
    frame = crosscheck(path, reviewed())
    assert len(frame) == 312 and frame.wer_cases.isna().sum() == 286
    assert "cases" not in frame and set(frame.source) == {"ndcu"}
