# December image–title challenge candidates

This snapshot hands off the independently reviewable candidates. Jack’s independent export and the earlier adjudications are in [adjudication](adjudication/). [Sean’s final B adjudication](adjudication/ABO_B_final_adjudication.csv) records 31 retained directions, three reversals and one excluded task after comparing the preliminary labels with Jane’s blind review. Its base hash and displayed source IDs identify the exact review inputs. Use the [reviewed scoring snapshot](../../releases/abo-challenge-reviewed-20261203/) for inference. Keep this evaluation separate from the frozen V3 benchmark. Training, checkpoint selection and threshold selection use the existing ID splits.

| Source | Construction | Retained after source review | Pairs |
|---|---|---:|---:|
| Kira A | Fixed ABO image and verbatim English listing title. Substitute one visible attribute in the negative. | 19 of 25 decor items and 19 of 25 furniture items | 76 |
| Sean B | Swap which component owns an attribute, or pair an image with a real title from the same category. | 31 binding edits and 66 same-category items out of 100 total candidates | 194 |

A preserves each batch’s full candidate manifest, proposed labels and first-review export. Retention required a match on the original and a mismatch on the edit. The separate pilot records document development. B includes its self-recheck, exclusions and the corrected title directions for CB1_040, CB1_049 and CB1_051. For B binding edits both English captions were authored for the image. For the three reversed cases use the human-reviewed labels and text provenance. Sean reviewed and rechecked his own material.

Jane independently answered the same 269 questions. Her [per-question decisions](adjudication/jane_independent_review.csv) are archived for agreement analysis. She and Jack agreed on 217 of 269 questions. Jane’s judgments leave the published visual labels at `6b61818` intact.

## Independent review

Download [review.html](review.html) and open it locally in a browser with internet access for the ABO images. Give the reviewer the HTML alone. English is authoritative. Chinese translations, optional notes, three decisions and local progress saving are provided. Keep the same browser and local path when resuming. Export the CSV before moving devices. The review IDs and order match the offline package already distributed.

[candidate_pairs.csv](candidate_pairs.csv) is the organizer table with 270 source rows. One identical photo/title occurs twice, so the reviewer sees 269 questions across 133 distinct photos. Merge answers by review ID, retaining both source rows. [images.csv](images.csv) gives ABO paths relative to the public images prefix and SHA-256 checksums of the reviewed bytes.

From this directory, reconcile the returned file with:

```sh
python3 reconcile.py ABO_independent_review_20261203.csv adjudication.csv
```

The output flags uncertain and conflicting decisions. Adjudicate both titles of each affected item together, document exclusions and hash the final evaluation inputs before scoring.

## Grouping and eligibility

The joint table has 131 provisional product groups. CB1_001 and CB1_020 share a Larson bookcase family. CB1_028 and CB1_085 repeat A anchors exactly. CB1_043 and A’s B075HWMCDD are different sizes of the same triangular wall vase. Preserve distinct tasks and use the joint group ID when resampling.

Sean’s retained anchor and donor item IDs have no exact hits in the V2 item list underlying V3. Against the legacy mini-version, 55 B anchor records hit train, 5 hit validation and 7 hit test. For donors the corresponding record counts are 28, 6 and 6. Model owners should check actual training and model-selection inputs, including product families, before freezing a common eligible subset.

## Evaluation handoff

Jack/Jinlin scores the frozen CLIP zero-shot, LoRA and full-tuning entries. Jane scores BLIP, SigLIP and ALIGN. Aaron joins scores by pair ID and applies each entry’s frozen ID-validation threshold. Report paired ranking, both titles correctly classified, individual accuracy, precision, positive and negative recall, and ROC-AUC overall and by perturbation. Retain seeds, group-based paired intervals and sample counts. Document any undefined small-cell metrics. Keep independent decisions, final labels and model outputs separately traceable.
