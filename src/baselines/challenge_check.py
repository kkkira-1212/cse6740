"""Check a challenge-set pairs table and, given scores, summarise frozen-threshold decisions.

This is an interface and sanity check for the WP8 reference models (BLIP, SigLIP, ALIGN).
The team's official challenge-set metrics come from the shared evaluator (src/eval/eval.py).

Schema check (and optional download of missing ABO images):
  python src/baselines/challenge_check.py --pairs data/challenge/pairs.csv \
      --image-root data/challenge/images --fetch-missing

Decision summary for one model's scores at its frozen ID-val threshold:
  python src/baselines/challenge_check.py --pairs data/challenge/pairs.csv \
      --scores scores/challenge/siglip_b16_challenge.csv --threshold 0.04772732
"""
import argparse
import csv
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

REQUIRED = ("pair_id", "image_path", "text", "label", "neg_type")
# The challenge candidate table names the mismatch type 'perturbation'.
ALIASES = {"neg_type": "perturbation"}
# Ranking compares a negative with the positive of the same candidate/anchor.
ANCHOR_KEYS = ("candidate_id", "anchor_item_id", "anchor_group_id", "image_item_id")
ABO_SMALL_URL = "https://amazon-berkeley-objects.s3.amazonaws.com/images/"


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_pairs(path):
    """Read a pairs table, filling canonical columns from known aliases."""
    rows = read_csv(path)
    for row in rows:
        for name, alias in ALIASES.items():
            if not row.get(name) and row.get(alias):
                row[name] = row[alias]
    return rows


def anchor_of(row):
    for key in ANCHOR_KEYS:
        if row.get(key):
            return row[key]
    return row["image_path"]


def check_schema(rows):
    """Return (errors, warnings) for the pairs table."""
    errors, warnings = [], []
    if not rows:
        return ["table is empty"], warnings
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        return [f"missing columns: {missing}"], warnings
    if not any(k in rows[0] for k in ANCHOR_KEYS):
        warnings.append(f"no anchor column ({', '.join(ANCHOR_KEYS)}); grouping by image_path instead")
    ids = Counter(r["pair_id"] for r in rows)
    dup = [k for k, n in ids.items() if n > 1]
    if dup:
        errors.append(f"{len(dup)} duplicate pair_id, e.g. {dup[:3]}")
    bad_label = [r["pair_id"] for r in rows if r["label"] not in ("0", "1")]
    if bad_label:
        errors.append(f"{len(bad_label)} rows with label not in {{0,1}}, e.g. {bad_label[:3]}")
    empty = [r["pair_id"] for r in rows if not (r["image_path"] and r["text"])]
    if empty:
        errors.append(f"{len(empty)} rows with empty image_path or text, e.g. {empty[:3]}")
    pos_per_anchor = Counter(anchor_of(r) for r in rows if r["label"] == "1")
    anchors = {anchor_of(r) for r in rows}
    no_pos = [a for a in anchors if pos_per_anchor[a] == 0]
    multi_pos = [a for a, n in pos_per_anchor.items() if n > 1]
    if no_pos:
        warnings.append(f"{len(no_pos)} anchors without a positive (no ranking for them), e.g. {no_pos[:3]}")
    if multi_pos:
        warnings.append(f"{len(multi_pos)} anchors with more than one positive, e.g. {multi_pos[:3]}")
    for key in ("split", "label_status"):
        if key not in rows[0]:
            warnings.append(f"no '{key}' column")
    return errors, warnings


def fetch_abo(rel, root):
    """Download one ABO image given its 'small/xx/xxxxxxxx.jpg' path; return an error string or None."""
    target = Path(root) / rel
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(ABO_SMALL_URL + rel, timeout=30) as resp:
            target.write_bytes(resp.read())
        with Image.open(target) as image:
            image.verify()
        return None
    except Exception as exc:  # report and keep going; the caller stops on any failure
        target.unlink(missing_ok=True)
        return f"{type(exc).__name__}: {exc}"


def check_images(rows, root, fetch):
    paths = sorted({r["image_path"] for r in rows})
    root = Path(root).resolve()
    unsafe = {p: "image path outside image root" for p in paths
              if Path(p).is_absolute() or ".." in Path(p).parts
              or not (root / p).resolve().is_relative_to(root)}
    if unsafe:
        return len(paths), list(unsafe), unsafe
    missing = [p for p in paths if not (root / p).is_file()]
    failures = {}
    if missing and fetch:
        for rel in missing:
            if not rel.startswith("small/"):
                failures[rel] = "not an ABO 'small/' path; cannot fetch"
                continue
            error = fetch_abo(rel, root)
            if error:
                failures[rel] = error
        missing = [p for p in paths if not (Path(root) / p).is_file()]
    return len(paths), missing, failures


def summarise(rows, scores, threshold):
    """Per mismatch type: pass rate of positives, rejection of negatives, ranking vs own positive."""
    lines = []
    absent = [r["pair_id"] for r in rows if r["pair_id"] not in scores]
    if absent:
        lines.append(f"WARNING: {len(absent)} pairs have no score, e.g. {absent[:3]}")
    rows = [r for r in rows if r["pair_id"] in scores]
    pos = {anchor_of(r): scores[r["pair_id"]] for r in rows if r["label"] == "1"}
    stats = defaultdict(lambda: Counter())
    for r in rows:
        s = scores[r["pair_id"]]
        t = r["neg_type"] if r["label"] == "0" else "positive"
        stats[t]["n"] += 1
        stats[t]["correct"] += (s >= threshold) == (r["label"] == "1")
        if r["label"] == "0" and anchor_of(r) in pos:
            stats[t]["paired"] += 1
            stats[t]["ranked"] += pos[anchor_of(r)] > s
    total = sum(v["n"] for v in stats.values())
    correct = sum(v["correct"] for v in stats.values())
    lines.append(f"threshold {threshold} (score >= threshold means match); {total} scored pairs; "
                 f"accuracy {correct / total:.1%}")
    lines.append("")
    lines.append("| type | n | decided right | own positive scored higher (ranking) |")
    lines.append("|---|---|---|---|")
    for t in ["positive"] + sorted(k for k in stats if k != "positive"):
        if t not in stats:
            continue
        v = stats[t]
        rank = f"{v['ranked']}/{v['paired']} ({v['ranked'] / v['paired']:.1%})" if v["paired"] else "-"
        label = "pass (positive kept)" if t == "positive" else "rejected"
        lines.append(f"| {t} | {v['n']} | {v['correct']}/{v['n']} {label} ({v['correct'] / v['n']:.1%}) | {rank} |")
    lines.append("")
    lines.append("Preliminary check only; official metrics and intervals come from src/eval/eval.py.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--image-root")
    ap.add_argument("--fetch-missing", action="store_true", help="download missing ABO 'small/' images")
    ap.add_argument("--scores", help="pair_id,score CSV to summarise")
    ap.add_argument("--threshold", type=float, help="frozen ID-val threshold for --scores")
    ap.add_argument("--out-md", help="write the summary here as well")
    args = ap.parse_args()

    rows = read_pairs(args.pairs)
    errors, warnings = check_schema(rows)
    for w in warnings:
        print("WARNING:", w)
    if errors:
        for e in errors:
            print("ERROR:", e)
        sys.exit(1)
    types = Counter(r["neg_type"] if r["label"] == "0" else "positive" for r in rows)
    print(f"{len(rows)} pairs, {len({anchor_of(r) for r in rows})} anchors; types: {dict(types)}")

    if args.image_root:
        n, missing, failures = check_images(rows, args.image_root, args.fetch_missing)
        print(f"images: {n} referenced, {len(missing)} missing under {args.image_root}")
        for rel, err in list(failures.items())[:10]:
            print(f"  fetch failed {rel}: {err}")
        if missing:
            sys.exit(f"{len(missing)} images missing, e.g. {missing[:3]}")

    if args.scores:
        if args.threshold is None:
            sys.exit("--scores needs --threshold (the model's frozen ID-val threshold)")
        scores = {r["pair_id"]: float(r["score"]) for r in read_csv(args.scores)}
        text = summarise(rows, scores, args.threshold)
        print(text)
        if args.out_md:
            Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_md).write_text(f"# Challenge-set check: {Path(args.scores).name}\n\n{text}\n")


if __name__ == "__main__":
    main()
