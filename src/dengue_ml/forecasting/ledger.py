"""Single-host, durable forecast outbox, model registry and weekly score history.

Keep this database private to the ML job. Model blobs are locally trained Python
objects, never imported from the report feed, HTTP responses or user uploads.
"""

from __future__ import annotations

import json
import pickle
import sqlite3
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .export import RDHS_TO_DISTRICT_CODE, points_to_forecast_batch, validate_forecast_batch
from .registry import HYBRID, Artifact

COLOMBO = ZoneInfo("Asia/Colombo")
DEFAULT_DB = Path("data/processed/forecast.sqlite3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
 version TEXT PRIMARY KEY, kind TEXT, cutoff TEXT, created TEXT, inputs TEXT, artifact BLOB
);
CREATE TABLE IF NOT EXISTS deployments (
 id INTEGER PRIMARY KEY, version TEXT REFERENCES models(version), action TEXT, created TEXT
);
CREATE TABLE IF NOT EXISTS issues (
 id INTEGER PRIMARY KEY, mode TEXT, slot TEXT, version TEXT, issued TEXT,
 target TEXT, origin TEXT, inputs TEXT, payload TEXT, accepted TEXT, receipt TEXT,
 failure TEXT, UNIQUE(mode, slot, target)
);
CREATE TABLE IF NOT EXISTS predictions (
 issue INTEGER REFERENCES issues(id), target TEXT, horizon INTEGER, lead INTEGER,
 geography TEXT, code TEXT, prediction REAL, method TEXT,
 PRIMARY KEY(issue, horizon, geography, code)
);
CREATE TABLE IF NOT EXISTS observations (
 target TEXT, revision TEXT, geography TEXT, code TEXT, cases INTEGER,
 PRIMARY KEY(target, revision, geography, code)
);
CREATE VIEW IF NOT EXISTS latest AS
 SELECT o.* FROM observations o JOIN
 (SELECT target, MAX(revision) AS revision FROM observations GROUP BY target)
 USING (target, revision);
CREATE VIEW IF NOT EXISTS scores AS
 SELECT p.*, i.mode, i.version, o.revision, o.cases, ABS(p.prediction-o.cases) AS error
 FROM predictions p JOIN issues i ON p.issue=i.id
 LEFT JOIN latest o ON o.target=p.target AND o.geography=p.geography AND o.code=p.code
 WHERE i.accepted IS NOT NULL OR i.mode='shadow';
"""


def stamp(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("expected timezone-aware timestamp")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


class Ledger:
    def __init__(self, path: Path = DEFAULT_DB):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def register(self, model: Artifact, inputs: str, now: datetime):
        if not model.version.strip():
            raise ValueError("model version required")
        try:
            with self.db:
                self.db.execute("INSERT INTO models VALUES(?,?,?,?,?,?)", (
                    model.version, model.kind, model.cutoff.isoformat(), stamp(now),
                    inputs, pickle.dumps(model),
                ))
        except sqlite3.IntegrityError as exc:
            raise ValueError("model versions are immutable") from exc

    def load(self, version: str) -> Artifact:
        row = self.db.execute("SELECT artifact FROM models WHERE version=?", (version,)).fetchone()
        if not row:
            raise ValueError(f"model not registered: {version}")
        return pickle.loads(row[0])

    def active(self) -> Artifact:
        row = self.db.execute("SELECT version FROM deployments ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            raise ValueError("no active model; bootstrap the reviewed hybrid first")
        return self.load(row[0])

    def comparison(self, version: str) -> dict:
        """Match the candidate and incumbent on the very same unseen weeks."""
        current = self.active().version
        rows = self.db.execute("""
            SELECT a.target, AVG(a.error), AVG(b.error)
            FROM scores a JOIN scores b USING(target, geography, horizon, code)
            WHERE a.mode='live' AND a.version=? AND b.mode='shadow' AND b.version=?
            AND a.geography='district' AND a.horizon=1 AND a.error IS NOT NULL
            GROUP BY a.target HAVING COUNT(*)=25 AND
              SUM(b.method LIKE 'fallback%')=0
            ORDER BY a.target
        """, (current, version)).fetchall()
        return {"active": current, "candidate": version, "weeks": len(rows),
                "active_mae": sum(r[1] for r in rows) / len(rows) if rows else None,
                "candidate_mae": sum(r[2] for r in rows) / len(rows) if rows else None}

    def activate(self, version: str, action: str, now: datetime):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            model = self.load(version)
            prior = {r[0] for r in self.db.execute("SELECT version FROM deployments")}
            if action == "bootstrap":
                if prior or model.kind != HYBRID:
                    raise ValueError("bootstrap is only for the first hybrid")
            elif action == "rollback":
                if version not in prior:
                    raise ValueError("rollback requires a previous deployment")
            elif action == "promote":
                match = self.comparison(version)
                if not match["weeks"] or match["candidate_mae"] >= match["active_mae"]:
                    raise ValueError("candidate must beat the active model on paired shadow weeks")
            else:
                raise ValueError("unknown deployment action")
            self.db.execute("INSERT INTO deployments(version,action,created) VALUES(?,?,?)",
                            (version, action, stamp(now)))

    def lookup(self, mode: str, target: date, slot: str = ""):
        return self.db.execute(
            "SELECT * FROM issues WHERE mode=? AND target=? AND slot=?",
            (mode, target.isoformat(), slot),
        ).fetchone()

    def stage(self, mode: str, version: str, points: pd.DataFrame, now: datetime, inputs: dict) -> int:
        if mode not in {"live", "shadow", "rehearsal"}:
            raise ValueError("unknown forecast mode")
        slot = version if mode == "shadow" else ""
        target = min(points.target)
        if now >= datetime.combine(target, time.min, COLOMBO):
            raise ValueError("late forecast")
        batch = points_to_forecast_batch(points, model_version=version, generated_at=now)
        if len(points) != 78 or len(batch["items"]) != 75 or validate_forecast_batch(batch):
            raise ValueError("expected complete 26-unit and 25-district forecasts")
        with self.db:
            insert = self.db.execute("""
                INSERT INTO issues(mode,slot,version,issued,target,origin,inputs,payload)
                VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(mode,slot,target) DO NOTHING
            """, (mode, slot, version, stamp(now), target.isoformat(),
                  points.origin.iloc[0].isoformat(), _json(inputs), _json(batch)))
            if not insert.rowcount:
                return self.lookup(mode, target, slot)["id"]
            run = insert.lastrowid
            rows = []
            by_horizon = {}
            for p in points.itertuples():
                by_horizon[p.horizon_week] = p
                rows.append((run, p.target.isoformat(), p.horizon_week, p.actual_lead,
                             "rdhs", p.rdhs_code, p.predicted_incidence, p.forecast_method))
            for item in batch["items"]:
                p = by_horizon[item["horizonDays"] // 7]
                rows.append((run, p.target.isoformat(), p.horizon_week, p.actual_lead,
                             "district", item["districtCode"], item["predictedIncidence"],
                             p.forecast_method))
            self.db.executemany("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?)", rows)
            return run

    def deliver(self, run: int, send, clock) -> dict:
        row = self.db.execute("SELECT * FROM issues WHERE id=?", (run,)).fetchone()
        if row["mode"] == "shadow":
            raise ValueError("shadow forecasts cannot be sent")
        if row["accepted"]:
            return json.loads(row["receipt"])
        boundary = datetime.combine(date.fromisoformat(row["target"]), time.min, COLOMBO)
        try:
            if clock() >= boundary:
                raise ValueError("too late to publish")
            receipt = send(json.loads(row["payload"]))
            received = clock()
            if receipt.get("accepted") is not True or receipt.get("count") != 75:
                raise ValueError("incomplete backend acknowledgement")
            if received >= boundary:
                raise ValueError("late acknowledgement; reconcile before scoring")
        except Exception as exc:
            with self.db:
                self.db.execute("UPDATE issues SET failure=? WHERE id=? AND accepted IS NULL",
                                (type(exc).__name__, run))
            raise
        with self.db:
            self.db.execute("""UPDATE issues SET accepted=?,receipt=?,failure=NULL
                               WHERE id=? AND accepted IS NULL""", (stamp(received), _json(receipt), run))
        return receipt

    def score(self, actuals: pd.DataFrame):
        """Append observed revisions; the view always scores the newest one once."""
        with self.db:
            for start, group in actuals.groupby("start_date"):
                revision = stamp(group.available_at.iloc[0])
                target = start.date().isoformat()
                rdhs = dict(zip(group.rdhs_code, group.cases, strict=True))
                if set(rdhs) != set(RDHS_TO_DISTRICT_CODE) or len(group) != 26:
                    raise ValueError("incomplete weekly actuals")
                district = rdhs.copy()
                district["AMP"] += district.pop("KLM")
                old = dict(self.db.execute(
                    "SELECT code,cases FROM observations WHERE target=? AND revision=? AND geography='rdhs'",
                    (target, revision),
                ))
                if old:
                    if old != rdhs:
                        raise ValueError("conflicting observations for one revision")
                    continue
                self.db.executemany("INSERT INTO observations VALUES(?,?,?,?,?)", [
                    (target, revision, geo, code, int(n))
                    for geo, counts in (("rdhs", rdhs), ("district", district))
                    for code, n in counts.items()
                ])

    def summary(self, mode="live") -> dict:
        def metric(geo, horizon):
            row = self.db.execute("""
                SELECT COUNT(error), AVG(error), COUNT(*)-COUNT(error) FROM scores
                WHERE mode=? AND geography=? AND horizon=? AND target >=
                   date((SELECT MAX(target) FROM issues WHERE mode=?), '-77 days')
            """, (mode, geo, horizon, mode)).fetchone()
            return {"n": row[0], "mae": row[1], "pending": row[2]}

        counts = self.db.execute("""
            SELECT COUNT(accepted),COUNT(failure),MAX(accepted),MAX(origin) FROM issues WHERE mode=?
        """, (mode,)).fetchone()
        return {"accepted": counts[0], "failures": counts[1], "last_accepted": counts[2],
                "latest_input": counts[3], "next_week": metric("district", 1),
                "rdhs_next_week": metric("rdhs", 1),
                "week_2": metric("district", 2), "week_4": metric("district", 4)}
