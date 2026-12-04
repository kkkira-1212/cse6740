"""Join a complete independent export to the candidate table for adjudication."""
import argparse
import csv
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def reconcile(export, destination):
    pairs = read_rows(Path(__file__).with_name("candidate_pairs.csv"))
    answers = read_rows(export)
    by_id = {row["review_id"]: row for row in answers}
    expected = {pair["review_id"] for pair in pairs}
    if len(answers) != len(by_id) or by_id.keys() != expected:
        raise ValueError("Expected exactly one answer for each blind review ID.")
    resolved = []
    for pair in pairs:
        answer = by_id[pair["review_id"]]
        decision = answer["decision"]
        if answer["title"] != pair["text"] or decision not in {"match", "mismatch", "uncertain"}:
            raise ValueError(f"Incomplete decision or title mismatch for {pair['review_id']}")
        proposed = "match" if pair["label"] == "1" else "mismatch"
        resolved.append(dict(pair, independent_decision=decision,
                             independent_note=answer.get("visible_evidence", ""),
                             needs_adjudication=int(decision != proposed)))
    with destination.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=resolved[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(resolved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    reconcile(args.export, args.destination)
