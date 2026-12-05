# CLIP exposure check for the 246-row ABO challenge set

This check was made before scoring the final challenge table. Evaluation input:
`data/releases/abo-challenge-reviewed-20261203/pairs.csv` at data commit
`6b61818`, SHA-256
`b7af56a89529d2e76e168d1845ba15c83a7a252f4de6773a0712594767d8f176`.
It contains 246 rows, 123 positive/negative tasks, and 121 distinct photos.

The seven final CLIP entries in `configs/clip_v3_final_selection.json` use
the frozen `abo-home-reciprocal-v3-candidate/pairs.csv` for fine-tuning and
ID validation. The zero-shot weights are the pinned pretrained CLIP revision;
its classification threshold is also selected on V3 ID validation. The old
`docs/mini_version` data were not used for these final weights, checkpoint
selections, or thresholds.

Before reading final challenge scores, I compared challenge rows with the
actual V3 train and validation table. No exact overlaps were found in
`image_item_id`, `text_item_id`, `image_path`, or `anchor_group_id`; no image
bytes or normalized full titles matched either. The same exact checks against
V3 test also found zero shared IDs, paths, or groups. A low-resolution image
dHash screen produced candidate matches, but its closest examples were
different product kinds (for example, a planter versus wall art, and a
headboard versus a bench). A character n-gram title screen similarly found
related product lines but no identical listing; examples include a Haraden
headboard versus a Haraden bench and a Mason table versus a Mason chair.

These checks found no evidence that a retained challenge product or its exact
image/title entered CLIP fine-tuning, checkpoint selection, or ID-val
calibration. They do not prove that every possible product-family resemblance
has been excluded, or say anything about the pretrained model's original
corpus. On the available evidence, all 123 challenge tasks are eligible for
the final CLIP comparison. Apply any later team-wide exclusion uniformly to
all model score files and record a new common evaluation hash.

## Scoring handoff

After the exposure check, the seven frozen CLIP entries were scored with the
main-branch `src/models/score_v3_final.py --dataset challenge` entry point.
Raw `pair_id,score` files and per-entry metadata are under
`scores/challenge_ab_246/jack/`. Each file has exactly the 246 unique IDs in
the pinned table, finite scores, the same input SHA-256, and its own frozen
ID-val threshold from `configs/clip_v3_final_selection.json`. No model,
checkpoint, or threshold was selected on challenge data. The local inference
device was CPU; the frozen model revision and checkpoint hashes are recorded
in each metadata file. Final metrics and any team-wide eligibility exclusions
are Aaron's shared reporting step.
