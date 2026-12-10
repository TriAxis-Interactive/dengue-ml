"""Daily ops: CNN pending + MAE snapshot + optional HITL pull / torch retrain."""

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
    cols = {c.lower(): c for c in df.columns}
    model_col = cols.get("model") or cols.get("name") or list(df.columns)[0]
    mae_col = cols.get("mae") or cols.get("block_mae") or list(df.columns)[1]
    rows = [
        {"model": str(r[model_col]), "mae": float(r[mae_col])}
        for _, r in df.iterrows()
    ]
    naive = next(
        (
            r
            for r in rows
            if "naïve" in r["model"].lower() or "naive" in r["model"].lower()
        ),
        None,
    )
    return {
        "ok": True,
        "source": str(comparison_csv).replace("\\", "/"),
        "rows": rows,
        "naiveMae": None if naive is None else naive["mae"],
    }


def _count_trainable(root: Path) -> int:
    n = 0
    for label in ("breeding_likely", "breeding_unlikely", "uncertain"):
        folder = root / label
        if folder.is_dir():
            n += sum(1 for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-cnn", action="store_true")
    parser.add_argument("--skip-forecast-mae", action="store_true")
    parser.add_argument(
        "--hitl-pull",
        action="store_true",
        help="Pull citizen HITL reviews from backend and write processed ImageFolder",
    )
    parser.add_argument(
        "--retrain-torch",
        action="store_true",
        help="Fine-tune torch model when HITL ImageFolder has enough images",
    )
    parser.add_argument(
        "--hitl-min-images",
        type=int,
        default=12,
        help="Minimum labeled images required before --retrain-torch runs",
    )
    parser.add_argument(
        "--hitl-out-dir",
        type=Path,
        default=Path("data/processed/cnn_labeled_hitl"),
    )
    parser.add_argument(
        "--bootstrap-dir",
        type=Path,
        default=Path("data/sample/cnn_labeled"),
        help="Commons/HITL bootstrap ImageFolder merged before torch retrain",
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("data/processed/cnn_train_merged"),
        help="Merged bootstrap+citizen ImageFolder used for --retrain-torch",
    )
    parser.add_argument(
        "--merge-bootstrap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge bootstrap + citizen labels before torch retrain (default: on)",
    )
    parser.add_argument(
        "--ops-log",
        type=Path,
        default=Path("data/processed/ops_daily.jsonl"),
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--service-token", default=None)
    parser.add_argument("--epochs", type=int, default=6)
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

    if args.hitl_pull:
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "hitl_pull_reviews",
                Path(__file__).with_name("hitl_pull_reviews.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            hitl = mod.pull_reviews(
                out_dir=args.hitl_out_dir,
                reviews_jsonl=Path("data/processed/cnn_hitl_reviews_citizen.jsonl"),
                base_url=args.base_url,
                service_token=args.service_token,
            )
            payload["hitlPull"] = hitl
        except Exception as exc:  # noqa: BLE001
            payload["hitlPull"] = {"ok": False, "error": str(exc)}
            exit_code = 1

    if args.retrain_torch:
        train_dir = args.hitl_out_dir
        merge_info: dict | None = None
        if args.merge_bootstrap:
            try:
                import importlib.util

                spec = importlib.util.spec_from_file_location(
                    "prepare_hitl_train_dir",
                    Path(__file__).with_name("prepare_hitl_train_dir.py"),
                )
                mod = importlib.util.module_from_spec(spec)
                assert spec.loader is not None
                spec.loader.exec_module(mod)
                merge_info = mod.prepare_train_dir(
                    bootstrap_dir=args.bootstrap_dir,
                    citizen_dir=args.hitl_out_dir,
                    out_dir=args.train_dir,
                )
                payload["hitlTrainMerge"] = merge_info
                train_dir = args.train_dir
            except Exception as exc:  # noqa: BLE001
                payload["hitlTrainMerge"] = {"ok": False, "error": str(exc)}
                exit_code = 1
                train_dir = args.hitl_out_dir

        n = _count_trainable(train_dir)
        payload["hitlImageCount"] = n
        payload["hitlTrainDir"] = str(train_dir).replace("\\", "/")
        if n < args.hitl_min_images:
            payload["retrainTorch"] = {
                "ok": False,
                "skipped": True,
                "reason": f"need>={args.hitl_min_images} images, have {n}",
                "hint": (
                    "Seed data/sample/cnn_labeled or pull citizen reviews; "
                    "weekly cron merges bootstrap+citizen by default"
                ),
            }
        else:
            try:
                from dengue_ml.cnn.torch_model import (
                    DEFAULT_TORCH_PATH,
                    train_torch_classifier,
                )

                metrics = train_torch_classifier(
                    train_dir,
                    model_path=DEFAULT_TORCH_PATH,
                    epochs=args.epochs,
                )
                metrics_path = Path("data/sample/cnn_torch_v1_metrics.json")
                metrics_path.write_text(
                    json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
                )
                try:
                    import importlib.util

                    spec = importlib.util.spec_from_file_location(
                        "write_model_manifest",
                        Path(__file__).with_name("write_model_manifest.py"),
                    )
                    man = importlib.util.module_from_spec(spec)
                    assert spec.loader is not None
                    spec.loader.exec_module(man)
                    payload["modelManifest"] = man.write_manifest(Path("models"))
                except Exception as man_exc:  # noqa: BLE001
                    payload["modelManifest"] = {"ok": False, "error": str(man_exc)}
                payload["retrainTorch"] = {
                    "ok": True,
                    "trainDir": str(train_dir).replace("\\", "/"),
                    **metrics,
                }
            except Exception as exc:  # noqa: BLE001
                payload["retrainTorch"] = {"ok": False, "error": str(exc)}
                exit_code = 1

    args.ops_log.parent.mkdir(parents=True, exist_ok=True)
    with args.ops_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")
    print(json.dumps(payload, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
