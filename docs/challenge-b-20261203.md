# Sean / Yichi: challenge B handoff — 2026-12-03

Sean completed B construction, visual review and self-recheck. The retained B subset contains **97 image anchors in 96 heuristic product groups / 194 pairs**: 31 component-attribute binding swaps and 66 same-type real-title mismatches. Three candidate directions were corrected according to the submitted human judgments; three candidates were excluded. Both submitted review exports are preserved.

The [A+B review package in PR #25](https://github.com/kkkira-1212/cse6740/pull/25) contains **270 source image–title rows** (76 A + 194 B), **269 distinct blind-review questions**, **133 distinct photos** and **131 provisional product groups**. The files and scores in this handoff cover the earlier B-only snapshot of **194 rows, 97 anchors and 96 heuristic product groups**.

## Data and review evidence

Start with [the manifest](../data/reviews/challenge-b-20261203/manifest.json) and [pairs.csv](../data/reviews/challenge-b-20261203/pairs.csv). The manifest records sources, hashes, counts, exclusions, direction corrections and the limits of the team update. Other files preserve the original 100 candidates, initial/rechecked judgments, accepted/excluded rows and changes. Original listing titles are provenance, not guaranteed positive labels. Binding-swap descriptions were both authored and visually reviewed by Sean.

The pairs table is byte-identical to the preliminary scoring input. Its normalized `pair_id = anchor_item_id + '_' + neg_type` meets the shared evaluator contract; `review_pair_id` preserves the prior candidate-side ID. No image, text, label or group changed during this normalization. `B_binding_swap` is not old reciprocal-color N3 and has no reciprocal-exchange mapping.

No raw ABO images, embedded-image HTML, ZIPs or weights are committed. Fetch only the retained 97 images and check SHA-256:

```sh
python src/data/download_challenge_b_images.py
```

Image paths are relative to `data/challenge-b-20261203/images/`. The original full dataset scan excluded known ID/OOD populations via IDs, shared main images, exact and repository-normalized titles. Grouping is heuristic; Kira's merged-set deduplication and independent review remain separate evidence.

## Preliminary zero-shot results

[Report](../scores/challenge_b_20261203/REPORT.md), [full metrics with 95% CIs](../scores/challenge_b_20261203/metrics_summary.csv), [per-row errors](../scores/challenge_b_20261203/error_cases.csv).

| Model | Accuracy | AUC | Positive recall | Negative recall | Paired ranking |
|---|---:|---:|---:|---:|---:|
| CLIP B/32 | 58.8% | 0.6378 | 80.4% | 37.1% | 69.1% |
| SigLIP B/16 | 66.5% | 0.7263 | 99.0% | 34.0% | 90.7% |
| BLIP ITM base | 61.9% | 0.7484 | 88.7% | 35.1% | 86.6% |
| ALIGN base | 58.8% | 0.7118 | 96.9% | 20.6% | 86.6% |

On the 31 binding-swap negatives, SigLIP and ALIGN reject none at their fixed ID-val thresholds, despite ranking accuracies of 87.1% and 77.4%. BLIP ranks 93.5% correctly but rejects 12.9%. These show an ordering-versus-independent-classification gap. Additional subtypes and authored descriptions confound a pure difficulty-only interpretation; the B sample is not a deployment prevalence estimate. No fine-tuning results or significance of model differences are claimed.

Four public revisions were fixed before challenge scoring. Thresholds come from original saved V3 ID-val scores; all 656 ID-val predictions were replayed before challenge inference. Maximum absolute replay differences were CLIP 6.12e-8, SigLIP 4.50e-7, BLIP 2.86e-6, ALIGN 2.41e-7, all below the predeclared 5e-5 tolerance. Non-CLIP historical metadata did not pin revisions; replay supports matching score behavior, not proof of identical old checkpoint bytes. Exact locally used validation reference snapshots are included, including harmless trailing blank lines; their hashes in run_freeze.json refer to those snapshots, and parsed rows match the repository values.

Bootstrap uses 1,000 draws, seed 0, resampling complete product groups with positive/negative pairs together. There are 96 overall groups, including one group holding two Larson shelf variants. Precision assumes this balanced challenge distribution. No challenge-derived threshold tuning, model selection, relabeling or exclusions occurred.

## Reproduce

Use an isolated Python 3.12 environment with [the recorded dependencies](../scores/challenge_b_20261203/requirements.txt). The scoring wrapper reuses the existing shared scorer. Original V3 val images must also be available at the v2 release image root.

```sh
python src/baselines/challenge_b_zero_shot.py \
  --image-root data/challenge-b-20261203/images \
  --val-image-root data/releases/abo-home-v2-20261103/images \
  --output-dir scores/challenge_b_20261203_rerun

python src/eval/challenge_b_report.py \
  --results-dir scores/challenge_b_20261203_rerun
```

Scoring writes the exact run freeze to the results directory for the reporting command. Models sharing a directory must use identical freeze bytes. Scoring also refuses existing output scores, checks the frozen input and validation-reference hashes, and requires successful ID-val replay. Reporting reuses the shared evaluator and adds precision, strict paired ranking and product-cluster intervals. It can also summarize the checked-in scores with `--results-dir scores/challenge_b_20261203`.

## Remaining team handoff

PR #25 tracks the A+B review, adjudication and merge provenance. Confirm model eligibility before freezing the common evaluation population. Jack, Jane and Aaron can then score and report that same population. The B-only preliminary results remain tied to their original input hash.
