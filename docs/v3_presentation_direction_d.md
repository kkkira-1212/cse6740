# V3 presentation discussion · Direction D

## Main question

**A model can choose the better title for one image. Can it also make the right accept/reject decision when it sees just one title? Which part does fine-tuning improve, and what transfers to held-out categories?**

The contribution is a paired ABO image–title benchmark that makes these questions measurable on the same examples, plus a controlled CLIP comparison that locates the gains and regressions. The three measurements answer different questions:

| Measure | Interpretation |
| --- | --- |
| Same-image ranking | Does the listing title score strictly above its mismatched title? Ties count as failures. |
| Matched ROC AUC | Across a mismatch type's pooled negatives and their corresponding positives, how well do scores separate the two classes? |
| Single-title decision | Under the model's frozen ID-validation threshold, are correct titles accepted and mismatches rejected? Report the two recalls, and whether both titles received the correct decision on the same image. |

## Talk sequence

1. **Task and dataset.** Start with one product listing and one accept/reject decision. Use fixed images and distinguish N1 (different product type), N2 (another product of the same type), and N3 (color mismatch). Explain why N2 required a sampling audit. Show the actual N3 reciprocal color exchange, what the training and held-out review covered, and how lighting and footwear were constructed as ABO category holdouts.
2. **Why the construction matters.** Use one short data-design result. The same 208 development training anchors gave a word-only AUC of .955 under the old rewrite and .541 under reciprocal rewrites. Keep this development diagnostic separate from Aaron's frozen V3 test controls and the historical V2 test results.
3. **Establish the ranking–decision gap with N2.** Use 157 frozen home test anchors scored by four zero-shot models. CLIP / BLIP / SigLIP / ALIGN ranked 146 / 152 / 155 / 157 correctly, but both titles were correctly classified on only 83 / 129 / 127 / 125. All four ranked the correct title higher on 143 examples, and on six of those no model made both threshold decisions correctly.
4. **Use N3 to isolate the observed change in performance.** Zero-shot CLIP and all three LoRA seeds rank 30/30 home N3 pairs correctly. Matched AUC rises from .919 to .997–1.000, both titles correctly classified from 14/30 to 28, 28, and 29/30, and complete correctly classified exchanges from 3/15 to 13, 13, and 14/15. The higher AUC shows improved score separation on these examples independent of threshold choice. Home N2 is the contrast where ranking and classification both improve.
5. **Use one OOD page to show ranking regression.** Full tuning reduces N1 same-image ranking relative to zero-shot by 12.5–23.5 percentage points across lighting and footwear. In direct same-seed comparisons, LoRA loses less ranking accuracy than full tuning. Show lighting and footwear separately. LoRA's lighting improvement at the frozen operating point and the possible reversal at a higher acceptance target are useful backup results.

A five-speaker handoff for the current 40-minute slot is task and benchmark overview, data construction and QC, evaluation protocol, zero-shot comparisons, and CLIP adaptation with transfer. The main results need three visuals: N2 across four pretrained models, N3 paired decisions plus matched AUC, and N1 ranking gains or losses on the two OOD sets. Grouped bars or counts suffice for N2. For N3, show 14/16/0 (both correct / both accepted / both rejected) for zero-shot and 28/2/0, 28/2/0, 29/0/1 for the three LoRA seeds.

## Decisions and Q&A

- **Why D.** It focuses the benchmark and transfer results on a single testable question. The broader benchmark and transfer stories are useful context. Attributing improvement to the N3 training examples would require a controlled training-data ablation.
- **How thresholds were chosen.** The original evaluation maximizes accuracy on home validation independently for each model/seed and applies its threshold unchanged. The training-free sensitivity analysis also tests validation-only policies targeting 90% and 95% positive acceptance. A post hoc threshold search or ROC comparison on test labels answers a diagnostic question about the available scores. It is not a deployment estimate.
- **Does the conclusion depend on threshold choice?** A global test-oracle threshold increases the four zero-shot models' home accuracy by only 0.44–0.73 percentage points. CLIP's N3-only test-oracle threshold does increase slice accuracy from 73.3% to 86.7%. LoRA reaches 96.7–98.3% at its original frozen thresholds, and the matched AUC gain is threshold-independent on this set.
- **How much can 15 exchanges show?** This is an illustrative home N3 result. N2 establishes the main phenomenon on 157 shared anchors. Group-level resampling keeps both N3 directions together. The number of test exchanges remains 15 across all seeds. OOD N3 has only six lighting and five footwear exchanges, so use OOD N1 for the main transfer comparison.
- **What the data justify.** The study measures constructed ABO pairs and held-out categories within ABO. Coverage and label quality vary, and the reviewed subsets do not certify the whole table. The observed regressions do not identify the underlying feature mechanism. The full LoRA recipe is the intervention tested.
- **What to treat as supplementary.** The score-fusion combinations, equal-type weighting, threshold sensitivity and ROC operating-point sweeps are exploratory follow-ups. The paired intervals account for common test units between models, but do not combine training seeds or correct for multiple comparisons.

## Experiment records

- [Expanded training-free report](../scores/v3_presentation_d/training_free_report.md)
- [Initial paired analysis](../scores/v3_presentation_d/paired_analysis.md)
- [Slice metrics](../scores/v3_presentation_d/slice_metrics.csv), [paired deltas](../scores/v3_presentation_d/paired_deltas.csv), [model agreement](../scores/v3_presentation_d/model_agreement.csv), and [matched operating points](../scores/v3_presentation_d/matched_operating_curve.csv)
- [Frozen V3 protocol](v3_evaluation_protocol.md), [home release](../data/releases/abo-home-v3-20261115/README.md), [OOD release](../data/releases/abo-ood-v3-20261115-candidate/README.md), [Jack's CLIP artifacts](jack_v3_ood_scoring.md), and [Jane's reference scores in PR #23](https://github.com/kkkira-1212/cse6740/pull/23)

## Reproduction

With Python 3.11, NumPy and scikit-learn (verified on NumPy 2.4.6 and scikit-learn 1.9.1), run the following from the repository root. The analyses read pinned Git blobs and do not require model weights or released images. PR #23's head must be present locally for the expanded analysis.

```sh
git fetch origin refs/pull/23/head
python src/eval/run_d_paired_analysis.py . /path/to/output/paired_analysis.md
python src/eval/run_d_training_free.py . /path/to/output
```
