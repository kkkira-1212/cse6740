"""Evaluate a frozen CLIP or WP8 score file on the reviewed challenge."""
import argparse
import csv
import json
from pathlib import Path

import eval as shared

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ROOT / "data/releases/abo-challenge-reviewed-20261203/pairs.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    clip = json.loads((ROOT / "configs/clip_v3_final_selection.json").read_text())
    wp8 = json.loads((ROOT / "configs/wp8_v3_reference_freeze.json").read_text())
    thresholds = {entry["name"]: entry["threshold"] for entry in clip["models"]}
    thresholds.update({name: entry["id_val_threshold"] for name, entry in wp8["models"].items()})
    if args.model not in thresholds:
        parser.error("Choose a frozen entry: " + ", ".join(sorted(thresholds)))
    threshold = thresholds[args.model]
    pairs = shared.load_pairs(PAIRS)
    scores = shared.load_scores(args.scores)
    if set(scores) != {row["pair_id"] for row in pairs}:
        parser.error("Score IDs must cover the entire reviewed pairs table exactly.")
    shared.main(["--pairs-csv", str(PAIRS), "--scores-csv", str(args.scores),
                 "--test-splits", "challenge", "--fixed-threshold", str(threshold),
                 "--matched-type-metrics", "--bootstrap", "1000", "--seed", "0"])
    shared.merge_scores(pairs, scores)
    types = sorted({r["neg_type"] for r in pairs if r["label"] == 0})
    slices = {t: shared.matched_metrics.matched_units(pairs, t) for t in types}
    slices["overall"] = [unit for group in slices.values() for unit in group]
    path = args.scores.with_name(args.scores.stem + "_task_summary.csv")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scope", "tasks", "precision", "both_correct", "strict_ranking"])
        for scope, units in slices.items():
            pos = [u.positive["score"] for u in units]
            neg = [u.negative["score"] for u in units]
            tp = sum(s >= threshold for s in pos)
            predicted = tp + sum(s >= threshold for s in neg)
            both = sum(p >= threshold > n for p, n in zip(pos, neg))
            ranked = sum(p > n for p, n in zip(pos, neg))
            writer.writerow([scope, len(units), tp / predicted if predicted else "",
                             both / len(units), ranked / len(units)])


if __name__ == "__main__":
    main()
