# Human-reviewed A+B challenge scoring snapshot

Use `pairs.csv`, split `challenge`, for frozen-model inference. The table contains 248 rows (124 matched/mismatched tasks), 122 distinct photos and 120 provisional product groups. Kira contributed 36 tasks, Sean 88. Independent review and adjudication are complete. Model owners still need to confirm eligibility against the data used for training, selection and calibration before releasing final benchmark metrics. Record that decision before examining challenge scores. If an eligibility filter changes, apply it uniformly to saved per-pair predictions.

## Scoring handoff

1. Verify the table SHA-256 against `manifest.json`. Run `python3 data/releases/abo-challenge-reviewed-20261203/download_images.py` from the repository root. The image root is this release’s `images/` directory.
2. Use each model's existing checkpoint, tokenizer/preprocessing, seed and ID-val threshold. Save the raw score keyed by the new `pair_id`, input SHA-256 and model revision. Jack/Jinlin can score the existing CLIP entries; Jane can run BLIP/SigLIP/ALIGN from her scoring checkout with this table and image root.
3. For matched comparisons pair by `anchor_item_id` (source-prefixed task ID); use `image_item_id` for actual ABO identity and `anchor_group_id` for product-level resampling. The same photo can appear in multiple tasks. Report both-title correctness and strict matched ranking, overall and by perturbation, alongside independent decisions at frozen thresholds.
4. Use `label` from this table. CB1_049, CB1_051 and CB1_057 have adjudicated directions opposite to the source-review submission. Historical IDs, including their original suffixes, are available via `source_pair_id`; they are unsuitable for inferring final labels.

[Review provenance](../../reviews/abo-challenge-20261203/adjudication/) includes the independent export, two adjudication exports, 22 excluded rows (11 tasks) and exact legacy item-ID hits for retained rows. Family-level overlap and actual exposure depend on the model inputs.
