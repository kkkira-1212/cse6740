# Visual attribute edits as a companion diagnostic

**Proposed protocol for Aaron.** The primary challenge fixes the image and varies the title. This diagnostic asks whether changing the title reverses the model’s preference between an original and a minimally edited photo. All four scores measure image–text matching.

## Build and validate a pilot

Start with one photographed product whose authentic listing explicitly names a visible attribute. Record its dataset, item ID, exact original title and image. Aaron’s [ConfusingAmazon implementation](https://github.com/kkkira-1212/cse6740/tree/b7679061ac7c51876924db86016decfafc956dd5/src/data/Amazon2023/ConfusingAmazon) uses Amazon Reviews 2023 pilot inputs. Record that source for its examples and verify provenance before describing any item as ABO.

Change one attribute in the photo and only its corresponding words in a copy of the title. Preserve pose, crop, background, lighting and unrelated product details. Prefer clear geometry or a recognizable pattern. Material identity often requires more evidence than a photograph supplies. Record the image-edit instruction, generator/version, seed if available and file hashes. Related edits share the original product group.

For example, a bench with visibly rolled arms can be edited to have square arms **if its original title mentions rolled arms**. Independently review the four combinations in shuffled order before looking at model scores. Retain a complete block only when the two matches and two mismatches are visually supported. Log uncertain labels, collateral changes, obvious artifacts and exclusions. Freeze the pilot inputs and report plan before scoring.

| Input | Original title (rolled arms) | Minimally edited title (square arms) |
|---|---|---|
| Original photo | A · match | B · mismatch |
| Edited photo | C · mismatch | D · match |

## Score and report

Use the same frozen checkpoint, preprocessing and similarity score for all four cells of each model/seed. Start with CLIP zero-shot, LoRA and full tuning. Apply each model’s existing ID-validation threshold with its original decision rule. Keep the score table keyed by product, edit, model, seed and cell. Store raw score, predicted label, reference label and threshold.

1. **Primary image ranking.** Report A > C and D > B separately, then the fraction of edits satisfying both. Strict inequalities count ties as unsuccessful. A model that always prefers the original photo cannot pass both comparisons.
2. **Independent decisions.** Report match acceptance for A and D, mismatch rejection for B and C, and the fraction of edits with all four decisions correct. D tests whether the model can accept a correctly described edited image. For image-only artifact detection as a separate control, the input would exclude the title.
3. **Companion title ranking.** Report A > B and D > C to connect to the text-perturbation benchmark. Show all four scores for a worked example.
4. **Denominators.** Report unique products, edits and exclusion counts. For pooled per-pair metrics count an identical original photo/title once. For edit-level paired comparisons retain its linkage to each edit. Cluster uncertainty estimates by original product and keep model comparisons paired. For a single product show the raw outcomes; broader claims require independent products.

A reversal supports sensitivity to the tested attribute. Generation artifacts, unnatural captions and source-domain shifts can still affect the result. Report this pilot separately from the ABO challenge. The four numbers and decisions are to be populated after the inputs and models are fixed.
