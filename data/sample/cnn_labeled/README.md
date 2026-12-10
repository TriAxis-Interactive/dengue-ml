# cnn_labeled (HITL-reviewed)

ImageFolder after human-in-the-loop review (ADR 005).

Apply reviews:

```bash
uv run python scripts/hitl_apply_reviews.py \
  --data-dir data/sample/cnn_labeled \
  --reviews data/sample/cnn_hitl_reviews.jsonl
```
