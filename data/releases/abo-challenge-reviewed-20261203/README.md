# Human-reviewed A+B challenge scoring snapshot

Use `pairs.csv`, split `challenge`, for frozen-model inference. The table contains 246 rows (123 matched/mismatched tasks), 121 distinct photos and 119 provisional product groups. Kira contributed 36 tasks, Sean 87. Visual labels are fixed after independent review and Sean’s final adjudication of 35 B disagreements. Model owners still need to confirm eligibility against the data used for training, selection and calibration before releasing final benchmark metrics. Record that decision before examining challenge scores. If an eligibility filter changes, apply it uniformly to saved per-pair predictions.

## Run from the repository root

Use the integrated main checkout for code. The scoring input is pinned to data commit `6b61818`, SHA-256 `b7af56a89529d2e76e168d1845ba15c83a7a252f4de6773a0712594767d8f176`. The earlier 270 rows are candidates; the 248-row intermediate snapshot used a different assignment of pair IDs. Use the actual `pairs.csv` below for all ten model entries.

```sh
export RELEASE=data/releases/abo-challenge-reviewed-20261203
export PAIRS="$RELEASE/pairs.csv"
export IMAGE_ROOT="$RELEASE/images"
export OUT=scores/challenge_ab_246
python3 -c 'import hashlib,os,pathlib; assert hashlib.sha256(pathlib.Path(os.environ["PAIRS"]).read_bytes()).hexdigest()=="b7af56a89529d2e76e168d1845ba15c83a7a252f4de6773a0712594767d8f176"'
python3 "$RELEASE/download_images.py"
```

### Jack / Jinlin · seven CLIP entries

Use your existing V3 training environment and the six local checkpoint directories referenced by `configs/clip_v3_final_selection.json`. Run from the checkout where those checkpoints are available. This loads the zero-shot model and the three selected LoRA and three full-tuning seeds and verifies their frozen artifacts. Preserve the per-entry CSVs and metadata files.

```sh
python src/models/score_v3_final.py --dataset challenge --output-dir "$OUT/jack"
```

Jack confirmed that the legacy mini-version was unused for CLIP training, checkpoint selection and calibration. Please record final-list family/near-duplicate exposure against actual inputs before examining results.

### Jane · three pretrained references

Use the WP8 environment and the three pinned revisions and thresholds in `configs/wp8_v3_reference_freeze.json`. Your 269 blind judgments are archived separately in [the review folder](../../reviews/abo-challenge-20261203/adjudication/jane_independent_review.csv). They provide agreement evidence; the scoring labels remain those from `6b61818`. Please confirm actual legacy-data and near-duplicate exposure for model selection and ID-val calibration.

```sh
CONFIRM_FROZEN=yes OUT="$OUT/jane" bash src/baselines/run_challenge.sh
```

This flag selects challenge inference with the fixed inputs. Eligibility for the final report is tracked separately. Return three raw `*_challenge.csv` files with their metadata and run record.

### Aaron · join and report

Collect ten separate `pair_id,score` files. Verify each producer’s input hash and model/seed provenance before opening results. Run the following commands after both owners record eligibility and agree to the 246-row population. If any items are ineligible, first publish a common revised table and hash, then evaluate every model on it. Keep the original scores for audit.

```sh
for entry in clip_zero_shot_v3 clip_lora_v3_r16_both_seed{0,1,2} clip_full_v3_both_seed{0,1,2}; do
  python src/eval/report_reviewed_challenge.py --model "$entry" --scores "$OUT/jack/${entry}_challenge.csv" || exit 1
done
for entry in blip-itm-b siglip-b16 align-b; do
  stem=$(printf '%s' "$entry" | tr '-' '_')
  python src/eval/report_reviewed_challenge.py --model "$entry" --scores "$OUT/jane/${stem}_challenge.csv" || exit 1
done
```

Use Bash for the loops. The report rejects duplicate, missing, nonfinite or extraneous scores, reads the entry’s frozen threshold, and writes the shared evaluator's reports and a task summary (precision, strict ranking and both titles correct). Pair by `anchor_item_id`; resample by `anchor_group_id`. Keep 36 A single-attribute, 31 B binding and 56 B same-category tasks visible. The B-only 194-row experiment in PR #26 is a separate preliminary result.

### If an entry was already scored on 248 rows

Prefer fresh inference. To reuse raw scores with identical weights and preprocessing, join old scores to the old table at `d665a37` by old `pair_id`, then to the current table by `source_pair_id`. Confirm image path and exact title match on every retained row, require 246 unique new IDs, drop CB1_079 and use the new labels. CB1_040, CB1_045 and CB1_069 changed direction. Record both input hashes and the model provenance.

[Review provenance](../../reviews/abo-challenge-20261203/adjudication/) includes the independent export, the earlier adjudication exports, Sean’s final B adjudication receipt, 24 excluded rows (12 tasks) and exact legacy item-ID hits for retained rows. Family-level overlap and actual exposure depend on the model inputs.
