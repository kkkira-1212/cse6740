#!/usr/bin/env bash
# WP8 reference models (BLIP, SigLIP, ALIGN) on the challenge set, run from the repository root.
# Uses the frozen setup in configs/wp8_v3_reference_freeze.json: exact HF revision + ID-val
# threshold per model. Nothing is trained or re-selected; thresholds are only applied.
#
# Interface check before the challenge set is frozen (20 V3 val pairs, no challenge data read):
#   SMOKE=1 bash src/baselines/run_challenge.sh
#
# Pilot or final challenge table (pair_id, image_path, text, label, neg_type [+ anchor_item_id, split]):
#   PAIRS=data/challenge/pairs.csv CONFIRM_FROZEN=yes bash src/baselines/run_challenge.sh
#
# Optional: IMAGE_ROOT (default: <pairs dir>/images; missing ABO 'small/' images are downloaded),
# OUT (default: scores/challenge/<pairs dir name>), MODELS="siglip-b16 blip-itm-b align-b".
# Outputs per model: <key>_challenge.csv (pair_id,score), its _meta.json, and a preliminary
# _summary.md at the frozen threshold. Official metrics come from the shared evaluator.
set -euo pipefail

FREEZE="configs/wp8_v3_reference_freeze.json"
[ -f "$FREEZE" ] || { echo "missing $FREEZE (needs the jane/v3-final-freeze commits)" >&2; exit 1; }

eval "$(conda shell.bash hook)"
conda activate cse6740   # never updates the environment

# Same library versions as the frozen val run.
python - "$FREEZE" <<'PY'
import json, sys, torch, transformers
for key, m in json.load(open(sys.argv[1]))["models"].items():
    env = m["val_environment"]
    if (env["torch"], env["transformers"]) != (torch.__version__, transformers.__version__):
        sys.exit(f"{key}: environment differs from frozen val run {env} vs {torch.__version__}/{transformers.__version__}")
print("environment matches the frozen val run")
PY

if [ "${SMOKE:-}" = "1" ]; then
  PAIRS="data/releases/abo-home-reciprocal-v3-candidate/pairs.csv"
  IMAGE_ROOT="data/releases/abo-home-v2-20261103/images"
  OUT="${OUT:-scores/challenge_smoke}"
  SPLITS="val"
  LIMIT="--limit 20"
else
  [ -n "${PAIRS:-}" ] && [ -f "$PAIRS" ] || { echo "set PAIRS=<challenge pairs.csv>" >&2; exit 1; }
  [ "${CONFIRM_FROZEN:-}" = "yes" ] || { echo "Scores the challenge set. Set CONFIRM_FROZEN=yes." >&2; exit 2; }
  if [ -n "$(git status --porcelain -- src configs)" ]; then
    echo "uncommitted changes under src/configs; commit first so the run binds to a code commit" >&2; exit 1
  fi
  IMAGE_ROOT="${IMAGE_ROOT:-$(dirname "$PAIRS")/images}"
  OUT="${OUT:-scores/challenge/$(basename "$(dirname "$PAIRS")")}"
  SPLITS="all"
  LIMIT=""
fi

if [ "${SMOKE:-}" = "1" ]; then
  python data/releases/abo-home-v2-20261103/tools/download_images.py
else
  python src/baselines/challenge_check.py --pairs "$PAIRS" --image-root "$IMAGE_ROOT" --fetch-missing
fi

mkdir -p "$OUT"
python - "$OUT/run_record.json" "$PAIRS" <<'PY'
import datetime, hashlib, json, platform, subprocess, sys, torch, transformers
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
pairs_sha = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
json.dump({"code_commit": commit, "pairs_csv": sys.argv[2], "pairs_sha256": pairs_sha,
           "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "torch": torch.__version__, "transformers": transformers.__version__,
           "mps": torch.backends.mps.is_available(), "platform": platform.platform()},
          open(sys.argv[1], "w"), indent=2)
print("code commit", commit, "pairs sha256", pairs_sha[:12])
PY

MODELS="${MODELS:-$(python -c "import json; print(' '.join(json.load(open('$FREEZE'))['models']))")}"
frozen() {  # frozen <model> <field>
  python -c "import json,sys; print(json.load(open('$FREEZE'))['models'][sys.argv[1]][sys.argv[2]])" "$1" "$2"
}

for model in $MODELS; do
  key="${model//-/_}"
  revision="$(frozen "$model" revision)"
  threshold="$(frozen "$model" id_val_threshold)"
  echo "== $model revision=$revision threshold=$threshold"
  # shellcheck disable=SC2086
  python src/baselines/zero_shot_baselines.py --model "$model" --revision "$revision" \
    --pairs-csv "$PAIRS" --image-root "$IMAGE_ROOT" --splits $SPLITS $LIMIT --batch-size 16 \
    --out-csv "$OUT/${key}_challenge.csv"
  if [ "${SMOKE:-}" = "1" ]; then
    echo "(smoke: scored $(($(wc -l < "$OUT/${key}_challenge.csv") - 1)) val pairs)"
  else
    python src/baselines/challenge_check.py --pairs "$PAIRS" --scores "$OUT/${key}_challenge.csv" \
      --threshold "$threshold" --out-md "$OUT/${key}_challenge_summary.md"
  fi
done

echo "Done. Scores in $OUT"
