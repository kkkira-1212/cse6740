# Reviewed B subset, 2026-12-03

See [the handoff](../../../docs/challenge-b-20261203.md) for status, interpretation and reproduction. `pairs.csv` has 97 anchors, 96 heuristic groups, and 194 labeled rows. These are B-only counts. The [A+B review package in PR #25](https://github.com/kkkira-1212/cse6740/pull/25) has 270 source image–title rows (76 A + 194 B), 269 distinct blind-review questions, 133 distinct photos and 131 provisional product groups.

`candidates.csv` records all 100 original candidates. `review_initial.csv` and `review_rechecked.csv` are Sean's submitted exports. `accepted_candidates.csv`, `excluded_candidates.csv`, `direction_corrections.csv` and `review_changes.csv` preserve the decisions. `image_manifest.csv` lists exact public ABO URLs/hashes; images are downloaded separately. `reference_val_scores/` preserves the small exact saved-score snapshots used in validation replay, not new validation inference or training data.

Images and original listing information are sourced from Amazon Berkeley Objects (Amazon.com / ABO authors); derived pairs, captions, grouping and review records are coursework modifications. Retain the original dataset terms for reuse.
