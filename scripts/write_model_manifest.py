"""Write models/MANIFEST.json with sha256 + sizes for shippable CNN weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ARTIFACTS = (
    "cnn_sklearn_v1.joblib",
    "cnn_torch_v1.pt",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(
    models_dir: Path,
    *,
    artifacts: tuple[str, ...] = DEFAULT_ARTIFACTS,
    out_name: str = "MANIFEST.json",
) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    missing: list[str] = []
    for name in artifacts:
        path = models_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        entries.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    payload = {
        "generatedAt": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "artifacts": entries,
        "missing": missing,
        "note": (
            "Commit allowlisted *.joblib / *.pt with this MANIFEST. "
            "Ops copies models/ onto the cron host or pulls from the deploy bundle."
        ),
    }
    out = models_dir / out_name
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["manifestPath"] = str(out).replace("\\", "/")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args(argv)
    payload = write_manifest(args.models_dir)
    print(json.dumps(payload, indent=2))
    return 0 if payload["artifacts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
