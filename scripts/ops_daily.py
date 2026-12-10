"""Daily ops: CNN pending cycle + forecast champion MAE snapshot (ADR 003/004)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from dengue_ml.cnn.pipeline import process_pending_photos


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def forecast_mae_snapshot(
    comparison_csv: Path = Path("data/sample/baseline_vs_naive_comparison.csv"),
) -> dict:
    """Read tracked Module-1 comparison table for ops dashboards."""
    if not comparison_csv.is_file():
        return {"ok": False, "error": f"missing {comparison_csv}"}
    import pandas as pd

    df = pd.read_csv(comparison_csv)
    # Expect columns like model, mae — be tolerant of naming.
    cols = {c.lower(): c for c in df.columns}
    model_col = cols.get("model") or cols.get("name") or list(df.columns)[0]
    mae_col = cols.get("mae") or cols.get("block_mae") or list(df.columns)[1]
    rows = [
        {"model": str(r[model_col]), "mae": float(r[mae_col])}
        for _, r in df.iterrows()
    ]
    naive = next((r for r in rows if "naïve" in r["model"].lower() or "naive" in r["model"].lower()), None)
    return {
        "ok": True,
        "source": str(comparison_csv).replace("\\", "/"),
        "rows": rows,
        "naiveMae": None if naive is None else naive["mae"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-cnn", action="store_true")
    parser.add_argument("--skip-forecast-mae", action="store_true")
    parser.add_argument(
        "--ops-log",
        type=Path,
        default=Path("data/processed/ops_daily.jsonl"),
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--service-token", default=None)
    args = parser.parse_args(argv)

    payload: dict = {"ts": _utc_now(), "job": "ops_daily"}
    exit_code = 0

    if not args.skip_cnn:
        try:
            cnn = process_pending_photos(
                base_url=args.base_url,
                service_token=args.service_token,
            )
            payload["cnn"] = cnn
            if cnn.get("errors"):
                exit_code = 1
        except Exception as exc:  # noqa: BLE001
            payload["cnn"] = {"ok": False, "error": str(exc)}
            exit_code = 1

    if not args.skip_forecast_mae:
        payload["forecastMae"] = forecast_mae_snapshot()

    args.ops_log.parent.mkdir(parents=True, exist_ok=True)
    with args.ops_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")
    print(json.dumps(payload, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
