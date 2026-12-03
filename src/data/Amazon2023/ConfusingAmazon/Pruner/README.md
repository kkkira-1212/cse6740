# Pruner — manual review of ConfusingAmazon edits

Keyboard-driven Tkinter window for reviewing generated confusion edits one by
one. The original `source.jpg` is on the left, the generated confusion image on
the right, and the sidecar's `title` / `point` / `prompt` under the right image.

## Run

```bash
# defaults to data/processed/amr-home-v1/ConfusingAmazon/flux3_edit/pilot_batch
python src/data/Amazon2023/ConfusingAmazon/Pruner/prune_review.py

# review another batch folder
python src/data/Amazon2023/ConfusingAmazon/Pruner/prune_review.py \
  --root data/processed/amr-home-v1/ConfusingAmazon/flux3_edit/pilot_batch

# print the traversal order and current pruned status, without opening a window
python src/data/Amazon2023/ConfusingAmazon/Pruner/prune_review.py --list
```

Requires `tkinter` (bundled with Python on Windows) and Pillow.

## Keys

| Key | Action |
| --- | --- |
| `←` / `→` | previous / next image |
| `X` | prune the current image and advance to the next one |
| `R` | restore the current image, or undo the most recent prune |
| `Home` / `End` | first / last image |
| `Esc` / `Q` | save the position and quit |

## Where pruned files go

Pruning **moves, never deletes**. Both the image and its same-named `.json`
sidecar go to a mirrored path under `pruned/`:

```
pilot_batch/
  CHAIR/B08GL9SBPV/01_grey.png          # pruned, no longer here
  CHAIR/B08GL9SBPV/01_grey.json         # pruned, no longer here
  pruned/
    CHAIR/B08GL9SBPV/
      01_grey.png
      01_grey.json
```

`source.jpg` and `item_meta.json` always stay in the item folder. Restoring
moves the image and sidecar back to their original paths. A pre-existing file
is never overwritten; the status bar reports the conflict instead.

## Resume and traversal order

The list is every reviewable image under `--root`, sorted naturally by relative
path (so `02_...` comes before `10_...`). Images already in `pruned/` are still
listed, marked **已剔除**, so they can be restored in a later session; the
header shows the total pruned count.

The last viewed path is written to `<root>/.pruner_state.json` on every move,
on `X` / `R`, and on quit. The next launch resumes at that image. Useful
options:

- `--no-resume` — ignore the saved position (progress is still saved)
- `--start N` — start at 1-based index `N`
- `--pruned-dir NAME` — use a different pruned folder name
- `--state-file PATH` — put the resume state elsewhere
- `--geometry WIDTHxHEIGHT` — initial window size (default `1500x940`)

The batch's `batch_manifest.csv` is not modified; the folder layout is the
source of truth for what was pruned.
