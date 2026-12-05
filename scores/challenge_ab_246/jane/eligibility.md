# WP8 eligibility for abo-challenge-reviewed-20261203 (246 rows)

Decision: all 246 rows are eligible for BLIP, SigLIP and ALIGN. Recorded before scoring.

- No training: the three models are used zero-shot at pinned Hugging Face revisions; nothing was fine-tuned on ABO.
- Model selection: revisions were fixed from the cached snapshots before the V3 val run, not chosen by performance.
- Calibration: thresholds come only from V3 ID-val scores (configs/wp8_v3_reference_freeze.json). No legacy mini-version, V2, test, OOD or challenge data was used.
- Exposure check against every split of abo-home-reciprocal-v3-candidate (train/val/test): 0 shared item IDs (264 challenge IDs), 0 shared product groups (119), 0 shared image paths (121), 0 identical titles (233).
