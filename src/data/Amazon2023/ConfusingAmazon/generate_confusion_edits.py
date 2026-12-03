"""Title-only confusion-point extraction and image-edit instruction generation.

DeepSeek reads ONLY the product title (never the image), extracts up to five
"confusion points" -- title attributes that a near-duplicate listing could
plausibly differ in and that a shopper would have to inspect the photo to
verify -- and writes one image-to-image editing instruction per point.

Quantity/count, absolute size, dimension, scale and proportion attributes are
deliberately excluded (v9): image-to-image edits cannot reproduce those changes
reliably.

Example
-------
Title: "Boss Office Products Classic Executive Caressoft Chair with Mahogany
Finish in Burgundy, high-Back (B905-BY)"
Confusion points: Boss / Caressoft / Mahogany / Burgundy.
Each point gets one instruction such as:

    Change the visible wood finish on the frame and base from mahogany to
    walnut. Keep the burgundy upholstery, seat, base and camera angle fixed.
    Reconstruct the frame edges and the background where the finish changes.

The script does not edit images. It produces plans/instructions that a later
image-to-image stage can run.

Pilot, one item per product type:
    python src/data/Amazon2023/ConfusingAmazon/generate_confusion_edits.py \
      --items-csv data/processed/amr-home-v1/items.csv \
      --image-root data/processed/amr-home-v1/images \
      --out-dir data/processed/amr-home-v1/ConfusingAmazon/pilot \
      --per-type 1 --seed 20261118

Needs DEEPSEEK_API_KEY in the environment. Uses only `requests`.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

PROMPT_VERSION = "confusing-amazon-v9"
DEFAULT_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-flash"
MAX_POINTS = 5

TITLE_ATTRIBUTE_KEYS = [
    "brand",
    "product_type",
    "color",
    "material_finish",
    "size_shape",
    "style",
    "configuration",
    "pattern",
    "model",
]

ATTRIBUTE_TYPES = [
    "color",
    "material_finish",
    "shape_style",
    "configuration",
    "brand_marking",
    "printed_graphic",
    "pattern",
    "product_subtype",
    "other",
]

SYSTEM_PROMPT = """\
You are an e-commerce catalog image-editing planner. You receive ONLY a product title (text); you never see the product photo. Work only from what the title states.

Your job:
1. Extract up to 5 "confusion points": the specific title attributes that a near-duplicate product could plausibly differ in and that a shopper would have to inspect the photo to verify.
   Example title: "Mid-Century Style Contemporary Beige Fabric Accent Chair Lounge Living Bedroom Room with Wood legs"
   Example confusion points: Mid-Century Style / Fabric / Wood legs.
2. For each confusion point, write exactly one self-contained image-to-image editing instruction that edits ONLY that attribute in the product's main catalog photo, producing a plausible near-duplicate variant.

Confusion-point selection rules:
- Do NOT use quantity/count, absolute size, dimensions, scale or proportion as confusion points. Image-to-image edits cannot reliably reproduce those changes.
- Do not merge distinct facets: a compound phrase that names two independently visible attributes, such as "Corded Twill" (corded edge + twill weave), becomes separate points when the five-point budget allows. A brand + model phrase remains one point at most.
- A product_subtype point must not be a size, height, count or dimension variant. Use it only when the title itself names a different product type or a type-defining structural feature (for example, "wingback" vs straight back, or "ottoman bench" vs "end chair"). Do not turn a generic product name into an invented subtype.
- At most one brand/marking point per title. Prefer the marking most likely to be visibly printed on the product. If the title names both a licensed theme/team and a manufacturer, choose the theme/team mark because it is the visible differentiator. Use attribute_type brand_marking for brands, team marks and licensed marks; use printed_graphic for slogans, quotes, artwork and other printed wording that is not a brand.
- Ignore manufacturer addresses, country-of-origin text, shipping/legal text and model numbers unless the title clearly frames them as a visible design element.
- Vague style words (modern, classic, elegant, contemporary) do not by themselves define a visual edit. Skip them unless the title also names a concrete feature to change; never invent a shape the title does not state.
- Attribute taxonomy: material_finish covers fabric weave/texture/finish (twill, velvet, linen, wood finish); pattern covers printed or applied motifs (paisley, geometric, stripes); color covers color and color blocking (including two-tone pairings); configuration covers structural parts (arms, legs, back, edge trim, piping); printed_graphic covers printed quotes, slogans, character names and artwork; brand_marking is only for brands, team marks and licensed marks.
- Return distinct facets, not restatements.
- Order the points by how visually discriminative they are in a single catalog photo, not by their order in the title. Brand/marking points are usually weak (a small sewn tag is barely visible) unless the marking is the dominant printed graphic, such as a team logo on a mat; put weak brand points last and drop them first when the title yields more than five points.

Instruction rules:
- One edit per instruction. Never combine two visual changes in one instruction (e.g., changing the fabric weave and removing edge piping are two points, not one).
- Never create an instruction whose only change is item count, size, dimensions or scale; those points must be skipped entirely.
- Name the concrete visual edit and a magnitude, e.g. "recolor ... to charcoal", "change ... from mahogany to walnut", "replace ... with a geometric print".
- Keep anchors fixed, e.g. "keep the seat, base and camera angle fixed".
- Preserve the other title-stated attributes and the overall product identity, materials, lighting, framing and camera angle. For everything else say "all other visible features".
- Add a reconstruction clause for the region the edit exposes, e.g. "reconstruct the top seam and the background above the backrest".
- Use generic structural terms (backrest, seat, legs, frame, base, surface, background) instead of guessed details. Do NOT invent tufting, hardware, labels or accessories that the title does not state.
- The result must remain a realistic catalog photo of the same product class, with the same framing and background.
- Brand: only edit visible brand markings; if the brand is not visibly marked, do not invent a logo. The instruction may say to leave branding unchanged if no marking is visible.
- Model numbers are not visually editable; do not create an instruction for one unless the title implies a visible label.
- A confusion point must be visually checkable. If the title is too sparse for 5 points, return fewer; never pad.

Return only the JSON object described by the schema.
"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "product": {
            "type": "string",
            "description": 'Short product noun phrase, e.g. "executive office chair".',
        },
        "title_attributes": {
            "type": "object",
            "properties": {key: {"type": "string"} for key in TITLE_ATTRIBUTE_KEYS},
            "required": TITLE_ATTRIBUTE_KEYS,
            "additionalProperties": False,
        },
        "key_tokens": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 10,
            "description": 'The compact confusion tokens, e.g. ["Boss", "Caressoft", "Mahogany", "Burgundy"].',
        },
        "confusion_points": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_POINTS,
            "items": {
                "type": "object",
                "properties": {
                    "point": {"type": "string", "description": 'Short label, e.g. "Burgundy".'},
                    "attribute_type": {"type": "string", "enum": ATTRIBUTE_TYPES},
                    "title_evidence": {
                        "type": "string",
                        "description": "Exact title phrase that supports the point.",
                    },
                    "edit_instruction": {
                        "type": "string",
                        "description": "One self-contained image-to-image editing instruction for this point only.",
                    },
                },
                "required": ["point", "attribute_type", "title_evidence", "edit_instruction"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["product", "title_attributes", "key_tokens", "confusion_points"],
    "additionalProperties": False,
}

SAMPLE_FIELDS = [
    "item_id",
    "product_type",
    "category_l2",
    "category_leaf",
    "title",
    "image_path",
    "image_exists",
]

INSTRUCTION_FIELDS = [
    "item_id",
    "product_type",
    "title",
    "rank",
    "point",
    "attribute_type",
    "title_evidence",
    "edit_instruction",
    "image_path",
]


@dataclass
class RunSettings:
    api_url: str
    api_key: str
    model: str
    temperature: float
    max_tokens: int
    timeout: float
    retries: int
    workers: int


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_rng(seed, group):
    """Deterministic RNG per group, so adding a group does not reshuffle others."""
    digest = hashlib.sha256(f"{seed}:{group}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def load_items(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sample_items(rows, group_by, per_group, seed, groups=None):
    """Deterministically sample per group; per_group=0 keeps every candidate."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[group_by]].append(row)
    selected = []
    for group in sorted(grouped):
        if groups and group not in groups:
            continue
        candidates = sorted(grouped[group], key=lambda row: row["item_id"])
        if per_group <= 0 or per_group >= len(candidates):
            chosen = candidates
        else:
            chosen = stable_rng(seed, group).sample(candidates, per_group)
        selected.extend(chosen)
    selected.sort(key=lambda row: (row["product_type"], row["item_id"]))
    return selected


def build_request_body(title, settings):
    return {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Title: {title}"},
        ],
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "confusion_edit_plan",
                "schema": OUTPUT_SCHEMA,
                "strict": True,
            },
        },
    }


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def normalize_payload(payload):
    """Validate the model payload, drop malformed points, enforce the 5-point cap."""
    if not isinstance(payload, dict):
        raise ValueError("response is not a JSON object")

    points = payload.get("confusion_points")
    if not isinstance(points, list) or not points:
        raise ValueError("response has no confusion_points")

    clean_points = []
    seen = set()
    for point in points:
        if not isinstance(point, dict):
            continue
        if not all(
            _nonempty(point.get(key))
            for key in ("point", "attribute_type", "title_evidence", "edit_instruction")
        ):
            continue
        if point["attribute_type"] not in ATTRIBUTE_TYPES:
            continue
        key = point["point"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        clean_points.append(
            {
                "point": point["point"].strip(),
                "attribute_type": point["attribute_type"],
                "title_evidence": point["title_evidence"].strip(),
                "edit_instruction": point["edit_instruction"].strip(),
            }
        )
        if len(clean_points) >= MAX_POINTS:
            break

    if not clean_points:
        raise ValueError("response has no valid confusion points")

    attributes = payload.get("title_attributes")
    if not isinstance(attributes, dict):
        attributes = {}
    attributes = {key: str(attributes.get(key, "") or "").strip() for key in TITLE_ATTRIBUTE_KEYS}

    key_tokens = payload.get("key_tokens")
    if not isinstance(key_tokens, list):
        key_tokens = []
    key_tokens = [str(token).strip() for token in key_tokens if str(token).strip()][:10]

    return {
        "product": str(payload.get("product", "") or "").strip(),
        "title_attributes": attributes,
        "key_tokens": key_tokens,
        "confusion_points": clean_points,
    }


def call_model(title, settings):
    """Call DeepSeek with retries. Returns (payload, usage, latency_seconds, attempts)."""
    body = build_request_body(title, settings)
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json",
    }
    last_error = None
    for attempt in range(1, settings.retries + 1):
        started = time.monotonic()
        try:
            response = requests.post(settings.api_url, headers=headers, json=body, timeout=settings.timeout)
        except requests.RequestException as error:
            last_error = f"request error: {error}"
        else:
            latency = time.monotonic() - started
            if response.status_code == 200:
                data = response.json()
                try:
                    content = data["choices"][0]["message"]["content"]
                    payload = json.loads(content)
                except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
                    last_error = f"bad response body: {error}"
                else:
                    return normalize_payload(payload), data.get("usage", {}), latency, attempt
            elif response.status_code in (408, 409, 429) or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            else:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
        if attempt < settings.retries:
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"DeepSeek call failed after {settings.retries} attempts: {last_error}")


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract title-only confusion points and generate one image-edit instruction per point."
    )
    parser.add_argument("--items-csv", default="data/processed/amr-home-v1/items.csv")
    parser.add_argument("--image-root", default="data/processed/amr-home-v1/images")
    parser.add_argument("--out-dir", default="data/processed/amr-home-v1/ConfusingAmazon/pilot")
    parser.add_argument(
        "--per-type",
        type=int,
        default=1,
        help="Items sampled per group (default 1 for a pilot; 0 keeps all).",
    )
    parser.add_argument(
        "--group-by",
        default="product_type",
        choices=["product_type", "category_l2"],
        help='Sampling group / "sub category" column (default product_type).',
    )
    parser.add_argument("--types", default="", help="Optional comma-separated group filter, e.g. CHAIR,RUG.")
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--limit", type=int, default=0, help="Cap the sampled items after grouping (0 = no cap)."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--dry-run", action="store_true", help="Sample and write sample.csv only; no API calls."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Skip item ids already present in edit_plans.jsonl."
    )
    return parser.parse_args(argv)


def read_existing_plans(path):
    if not path.is_file():
        return []
    plans = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            plan = json.loads(line)
            # Legacy plans (prompt <= v7) carried a why_confusable field.
            for point in plan.get("confusion_points", []):
                point.pop("why_confusable", None)
            plans.append(plan)
    return plans


def main(argv=None):
    args = parse_args(argv)
    started_at = now_utc()
    out_dir = Path(args.out_dir)
    image_root = Path(args.image_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_items(args.items_csv)
    groups = {value.strip() for value in args.types.split(",") if value.strip()} or None
    sample_rows = sample_items(rows, args.group_by, args.per_type, args.seed, groups)
    if args.limit > 0:
        sample_rows = sample_rows[: args.limit]

    sample_path = out_dir / "sample.csv"
    if args.resume and sample_path.is_file():
        previous = [(row["item_id"], row["title"]) for row in load_items(sample_path)]
        current = [(row["item_id"], row["title"]) for row in sample_rows]
        if previous != current:
            raise SystemExit(
                "sampled items changed since the previous run; use the original sampling "
                "arguments or a new --out-dir when resuming."
            )

    for row in sample_rows:
        row["image_exists"] = "1" if (image_root / row["image_path"]).is_file() else "0"
    write_csv(sample_path, SAMPLE_FIELDS, sample_rows)

    if args.dry_run:
        print(json.dumps({"sampled": len(sample_rows), "out_dir": str(out_dir)}, indent=2))
        return 0

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set.")
    settings = RunSettings(
        api_url=args.api_url,
        api_key=api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
        workers=max(1, args.workers),
    )

    plans_path = out_dir / "edit_plans.jsonl"
    existing = read_existing_plans(plans_path) if args.resume else []
    results = {plan["item_id"]: plan for plan in existing}
    pending = [row for row in sample_rows if row["item_id"] not in results]

    run_started = time.monotonic()
    failures = []
    # Append each plan as it finishes so an interrupted full run can resume.
    plans_handle = open(plans_path, "a" if args.resume else "w", encoding="utf-8", newline="")
    try:
        if pending:
            with ThreadPoolExecutor(max_workers=settings.workers) as executor:
                futures = {executor.submit(call_model, row["title"], settings): row for row in pending}
                for future in as_completed(futures):
                    row = futures[future]
                    try:
                        payload, usage, latency, attempts = future.result()
                    except Exception as error:  # keep the pilot going; record the failure
                        failures.append(
                            {"item_id": row["item_id"], "title": row["title"], "error": str(error)}
                        )
                        print(f"FAIL {row['item_id']}: {error}", flush=True)
                        continue
                    plan = {
                        "item_id": row["item_id"],
                        "product_type": row["product_type"],
                        "category_l2": row["category_l2"],
                        "title": row["title"],
                        "image_path": row["image_path"],
                        "prompt_version": PROMPT_VERSION,
                        "model": settings.model,
                        "generated_at": now_utc(),
                        "latency_seconds": round(latency, 3),
                        "attempts": attempts,
                        "usage": usage,
                        "product": payload["product"],
                        "title_attributes": payload["title_attributes"],
                        "key_tokens": payload["key_tokens"],
                        "confusion_points": payload["confusion_points"],
                    }
                    results[row["item_id"]] = plan
                    plans_handle.write(json.dumps(plan, ensure_ascii=False) + "\n")
                    plans_handle.flush()
                    print(
                        f"OK   {row['item_id']} ({len(payload['confusion_points'])} points, {latency:.1f}s)",
                        flush=True,
                    )
    finally:
        plans_handle.close()

    ordered_results = [results[row["item_id"]] for row in sample_rows if row["item_id"] in results]
    with open(plans_path, "w", encoding="utf-8", newline="") as handle:
        for plan in ordered_results:
            handle.write(json.dumps(plan, ensure_ascii=False) + "\n")

    instruction_rows = []
    for plan in ordered_results:
        for rank, point in enumerate(plan["confusion_points"], 1):
            instruction_rows.append(
                {
                    "item_id": plan["item_id"],
                    "product_type": plan["product_type"],
                    "title": plan["title"],
                    "rank": rank,
                    "point": point["point"],
                    "attribute_type": point["attribute_type"],
                    "title_evidence": point["title_evidence"],
                    "edit_instruction": point["edit_instruction"],
                    "image_path": plan["image_path"],
                }
            )
    write_csv(out_dir / "edit_instructions.csv", INSTRUCTION_FIELDS, instruction_rows)
    with open(out_dir / "edit_instructions.jsonl", "w", encoding="utf-8", newline="") as handle:
        for row in instruction_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_usage = defaultdict(int)
    for plan in ordered_results:
        for key, value in (plan.get("usage") or {}).items():
            if isinstance(value, int):
                total_usage[key] += value
    meta_path = out_dir / "run_meta.json"
    previous_meta = {}
    if args.resume and meta_path.is_file():
        try:
            previous_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_meta = {}
    wall_seconds = round(time.monotonic() - run_started, 3)
    previous_wall = previous_meta.get("cumulative_wall_seconds", previous_meta.get("wall_seconds", 0))
    meta = {
        "prompt_version": PROMPT_VERSION,
        "started_at": previous_meta.get("started_at", started_at),
        "finished_at": now_utc(),
        "wall_seconds": wall_seconds,
        "cumulative_wall_seconds": round(previous_wall + wall_seconds, 3),
        "runs": int(previous_meta.get("runs", 0)) + 1,
        "settings": {
            "model": args.model,
            "api_url": args.api_url,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "workers": args.workers,
            "group_by": args.group_by,
            "per_type": args.per_type,
            "seed": args.seed,
            "limit": args.limit,
        },
        "sampled": len(sample_rows),
        "succeeded": len(ordered_results),
        "failed": len(failures),
        "points_total": sum(len(plan["confusion_points"]) for plan in ordered_results),
        "total_usage": dict(total_usage),
        "failures": failures,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
