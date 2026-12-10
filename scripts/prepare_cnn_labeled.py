"""Replace synthetic cnn_labeled sample with real Wikimedia Commons photos.

Uses Commons **category** membership (not free-text search) so samples are
actual outdoor habitat / pavement photos. Labels are still curated category
maps, not HITL. Provenance → data/sample/cnn_labeled/MANIFEST.json.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

USER_AGENT = "dengue-ml-cnn-prepare/0.1 (research; https://github.com/TriAxis-Interactive/dengue-ml)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
DEFAULT_OUT = Path("data/sample/cnn_labeled")
DEFAULT_PER_CLASS = 32
THUMB_WIDTH = 512

# Category → habitat label (citizen-photo bootstrap).
LABEL_CATEGORIES: dict[str, list[str]] = {
    "breeding_likely": [
        "Category:Abandoned tires",
        "Category:Used tires",
        "Category:Tire piles",
        "Category:Storm drains",
        "Category:Puddles",
        "Category:Drainage",
        "Category:Littering",
        "Category:Plastic bottles",
        "Category:Waste in water",
    ],
    "breeding_unlikely": [
        "Category:Asphalt roads",
        "Category:Sidewalks",
        "Category:Parking facilities",
        "Category:Pedestrian zones",
        "Category:Concrete pavements",
        "Category:Urban squares",
        "Category:Dry river beds",
        "Category:Deserts of the United States",
    ],
    "uncertain": [
        "Category:Bird baths",
        "Category:Rain gutters",
        "Category:Planters (containers)",
        "Category:Garden ponds",
        "Category:Water butts",
        "Category:Fountains",
        "Category:Flowerpots",
        "Category:Roof gardens",
    ],
}

SKIP_TITLE_RE = re.compile(
    r"\.(ogg|ogv|webm|svg|pdf|djvu)$|"
    r"\b(map|diagram|chart|logo|icon|flag|coat of arms|painting|watercolor|"
    r"drawing|sketch|cartoon|stamp|coin|medal)\b",
    re.I,
)


def _api_get(params: dict) -> dict:
    qs = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(
        f"{COMMONS_API}?{qs}",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def category_file_titles(category: str, *, limit: int = 40) -> list[str]:
    titles: list[str] = []
    cont: dict[str, str] = {}
    while len(titles) < limit:
        params: dict[str, str] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "file",
            "cmlimit": str(min(50, limit - len(titles))),
        }
        params.update(cont)
        data = _api_get(params)
        members = data.get("query", {}).get("categorymembers", [])
        if not members:
            break
        for hit in members:
            title = hit.get("title") or ""
            if title and not SKIP_TITLE_RE.search(title):
                titles.append(title)
        cont_raw = data.get("continue") or {}
        if "cmcontinue" not in cont_raw:
            break
        cont = {"cmcontinue": cont_raw["cmcontinue"]}
        time.sleep(0.2)
    return titles[:limit]


def image_info(titles: list[str]) -> list[dict]:
    if not titles:
        return []
    out: list[dict] = []
    # Commons allows ~50 titles per request.
    for i in range(0, len(titles), 40):
        chunk = titles[i : i + 40]
        data = _api_get(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "prop": "imageinfo",
                "iiprop": "url|mime|size|extmetadata",
                "iiurlwidth": str(THUMB_WIDTH),
            }
        )
        for page in data.get("query", {}).get("pages", {}).values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = (info.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            meta = info.get("extmetadata") or {}
            license_short = (meta.get("LicenseShortName") or {}).get("value", "unknown")
            artist = (meta.get("Artist") or {}).get("value", "")
            artist_plain = re.sub(r"<[^>]+>", "", artist).strip()
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue
            title = page.get("title", "")
            out.append(
                {
                    "title": title,
                    "url": url,
                    "pageUrl": (
                        "https://commons.wikimedia.org/wiki/"
                        + urllib.parse.quote(title.replace(" ", "_"))
                    ),
                    "mime": mime,
                    "license": license_short,
                    "artist": artist_plain[:200],
                }
            )
        time.sleep(0.25)
    return out


def download_image(url: str, dest: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(raw)
    try:
        with Image.open(tmp) as im:
            rgb = im.convert("RGB")
            # Drop near-uniform / tiny junk frames.
            if min(rgb.size) < 64:
                tmp.unlink(missing_ok=True)
                return False
            rgb.thumbnail((THUMB_WIDTH, THUMB_WIDTH))
            rgb.save(dest, format="JPEG", quality=85)
    except OSError:
        tmp.unlink(missing_ok=True)
        return False
    tmp.unlink(missing_ok=True)
    return dest.is_file() and dest.stat().st_size > 0


def clear_label_dirs(root: Path) -> None:
    for label in LABEL_CATEGORIES:
        folder = root / label
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in {
                ".png",
                ".jpg",
                ".jpeg",
                ".webp",
                ".part",
            }:
                path.unlink()


def collect_candidates(label: str, *, per_category: int) -> list[dict]:
    seen: set[str] = set()
    items: list[dict] = []
    for category in LABEL_CATEGORIES[label]:
        titles = category_file_titles(category, limit=per_category)
        for info in image_info(titles):
            key = info["title"]
            if key in seen:
                continue
            seen.add(key)
            items.append({**info, "query": category, "label": label})
        time.sleep(0.35)
    return items


def prepare(
    out_dir: Path,
    *,
    per_class: int = DEFAULT_PER_CLASS,
    clear: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if clear:
        clear_label_dirs(out_dir)

    manifest: list[dict] = []
    counts: dict[str, int] = {}

    for label in LABEL_CATEGORIES:
        folder = out_dir / label
        folder.mkdir(parents=True, exist_ok=True)
        candidates = collect_candidates(label, per_category=24)
        saved = 0
        for item in candidates:
            if saved >= per_class:
                break
            dest = folder / f"{label}_{saved:03d}.jpg"
            if not download_image(item["url"], dest):
                continue
            manifest.append(
                {
                    "path": str(dest.relative_to(out_dir)).replace("\\", "/"),
                    "label": label,
                    "source": "wikimedia_commons",
                    "title": item["title"],
                    "pageUrl": item["pageUrl"],
                    "license": item["license"],
                    "artist": item["artist"],
                    "query": item["query"],
                }
            )
            saved += 1
            time.sleep(0.15)
        counts[label] = saved
        if saved < max(8, per_class // 4):
            raise RuntimeError(
                f"only saved {saved} images for {label}; expand LABEL_CATEGORIES"
            )

    payload = {
        "source": "wikimedia_commons",
        "labeling": "commons_category_map",
        "note": (
            "Real photos from Wikimedia Commons categories mapped to habitat "
            "labels (not HITL). Replace with reviewed citizen photos when available."
        ),
        "counts": counts,
        "images": manifest,
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "README.md").write_text(
        "\n".join(
            [
                "# cnn_labeled (real photos)",
                "",
                "Outdoor JPEGs from **Wikimedia Commons categories**.",
                "",
                "- **Labels**: category → "
                "`breeding_likely` / `breeding_unlikely` / `uncertain`",
                "- **Not HITL**: bootstrap set until reviewed citizen photos exist",
                "- **Provenance**: `MANIFEST.json` (title, license, page URL, category)",
                "",
                "Regenerate:",
                "",
                "```bash",
                "uv run python scripts/prepare_cnn_labeled.py --clear --per-class 32",
                "uv run python -m dengue_ml.cnn.train --data-dir data/sample/cnn_labeled",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS)
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete existing images under each label folder first",
    )
    args = parser.parse_args(argv)
    payload = prepare(args.out_dir, per_class=args.per_class, clear=args.clear)
    print(json.dumps({"counts": payload["counts"], "n": len(payload["images"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
