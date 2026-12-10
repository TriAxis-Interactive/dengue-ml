# cnn_labeled (real photos)

Outdoor JPEGs from **Wikimedia Commons categories**.

- **Labels**: category → `breeding_likely` / `breeding_unlikely` / `uncertain`
- **Not HITL**: bootstrap set until reviewed citizen photos exist
- **Provenance**: `MANIFEST.json` (title, license, page URL, category)

Regenerate:

```bash
uv run python scripts/prepare_cnn_labeled.py --clear --per-class 32
uv run python -m dengue_ml.cnn.train --data-dir data/sample/cnn_labeled
```
