"""Batch-run pilot confusion-point edits through FLUX 3 Klein / ComfyUI.

Reads `pilot/edit_plans.jsonl`, applies every `edit_instruction` with the
run05_core_matchinput_alpha32 settings (core i2i, no upsampler, match input at
1 MP, 16 steps, CFG 1, alpha 32), and writes one folder per item:

    pilot_batch/
      <PRODUCT_TYPE>/
        <item_id>/
          source.jpg
          item_meta.json
          01_<confusion-point-slug>.png
          01_<confusion-point-slug>.json
          ...
      batch_manifest.csv
      batch_meta.json

This script never inspects generated pixels; it only submits prompts and records
file paths / byte sizes for manual review.

Example:
    python src/data/Amazon2023/ConfusingAmazon/run_flux3_batch.py \
      --plans data/processed/amr-home-v1/ConfusingAmazon/pilot/edit_plans.jsonl \
      --image-root data/processed/amr-home-v1/images \
      --out-dir data/processed/amr-home-v1/ConfusingAmazon/flux3_edit/pilot_batch
"""
import argparse
import csv
import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import requests

import run_flux3_edit as runner

MANIFEST_FIELDS = [
    'product_type', 'item_id', 'title', 'rank', 'point', 'attribute_type',
    'title_evidence', 'prompt', 'image_file', 'output_size', 'duration_seconds',
    'vram_peak_mib', 'vram_baseline_mib', 'status', 'prompt_id', 'error',
]


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def slugify(text, max_len=48):
    text = re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')
    return (text[:max_len].strip('-') or 'point')


def load_tasks(plans_path, image_root, types=None, item_ids=None, limit=0):
    plans = [json.loads(line) for line in Path(plans_path).read_text(encoding='utf-8').splitlines() if line.strip()]
    tasks = []
    for plan in plans:
        if types and plan['product_type'] not in types:
            continue
        if item_ids and plan['item_id'] not in item_ids:
            continue
        source = image_root / plan['image_path']
        for rank, point in enumerate(plan['confusion_points'], 1):
            tasks.append({
                'product_type': plan['product_type'],
                'item_id': plan['item_id'],
                'title': plan['title'],
                'key_tokens': plan.get('key_tokens', []),
                'source_image': source,
                'image_path': plan['image_path'],
                'rank': rank,
                'point': point['point'],
                'attribute_type': point['attribute_type'],
                'title_evidence': point['title_evidence'],
                'prompt': point['edit_instruction'],
                'stem': f'{rank:02d}_{slugify(point["point"])}',
            })
    if limit > 0:
        tasks = tasks[:limit]
    return tasks


def load_image_sizes(manifest_path):
    sizes = {}
    path = Path(manifest_path)
    if not path.is_file():
        return sizes
    with open(path, encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            try:
                sizes[row['item_id']] = (int(row['width']), int(row['height']))
            except (KeyError, ValueError):
                continue
    return sizes


def source_size(task, image_sizes):
    size = image_sizes.get(task['item_id'])
    if size:
        return size
    from PIL import Image
    with Image.open(task['source_image']) as image:
        return image.size


def free_server(url):
    try:
        response = requests.post(url + '/free', json={'unload_models': True, 'free_memory': True}, timeout=30)
        return response.status_code == 200
    except requests.RequestException:
        return False


def task_args(args, image_name, filename_prefix):
    return SimpleNamespace(
        image_name=image_name,
        unet=args.unet,
        clip=args.clip,
        vae=args.vae,
        batch_size=1,
        seed=args.seed,
        steps=args.steps,
        cfg=args.cfg,
        sampler=args.sampler,
        scheduler=args.scheduler,
        filename_prefix=filename_prefix,
        upsampler='off',
        upsampler_model=runner.DEFAULT_UPSAMPLER,
        alpha=args.alpha,
        reference_megapixels=args.reference_megapixels,
        upsampler_max_length=3584,
        upsampler_temperature=1.0,
        upsampler_top_k=1,
        upsampler_top_p=0.95,
        upsampler_min_p=0.0,
        upsampler_repetition_penalty=1.0,
        upsampler_seed=args.seed,
    )


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_manifest(out_dir, rows):
    with open(out_dir / 'batch_manifest.csv', 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, '') for field in MANIFEST_FIELDS})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Batch FLUX 3 Klein edits for the ConfusingAmazon pilot.')
    parser.add_argument('--plans', default='data/processed/amr-home-v1/ConfusingAmazon/pilot/edit_plans.jsonl')
    parser.add_argument('--image-root', default='data/processed/amr-home-v1/images')
    parser.add_argument('--image-manifest', default='data/processed/amr-home-v1/image_manifest.csv')
    parser.add_argument('--out-dir', default='data/processed/amr-home-v1/ConfusingAmazon/flux3_edit/pilot_batch')
    parser.add_argument('--comfy-url', default='http://127.0.0.1:8188')
    parser.add_argument('--comfy-input-dir', default=str(runner.DEFAULT_COMFY_INPUT))
    parser.add_argument('--workflow', default=str(runner.DEFAULT_WORKFLOW))
    parser.add_argument('--types', default='', help='Optional comma-separated product_type filter.')
    parser.add_argument('--item-ids', default='', help='Optional comma-separated item_id filter.')
    parser.add_argument('--limit', type=int, default=0, help='Cap the number of tasks (0 = all).')
    parser.add_argument('--seed', type=int, default=758781618552631)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--cfg', type=float, default=1.0)
    parser.add_argument('--alpha', type=float, default=32.0)
    parser.add_argument('--sampler', default='euler')
    parser.add_argument('--scheduler', default='simple')
    parser.add_argument('--megapixels', type=float, default=1.0)
    parser.add_argument('--reference-megapixels', type=float, default=1.0)
    parser.add_argument('--unet', default=runner.DEFAULT_UNET)
    parser.add_argument('--clip', default=runner.DEFAULT_CLIP)
    parser.add_argument('--vae', default=runner.DEFAULT_VAE)
    parser.add_argument('--free-every', type=int, default=0,
                        help='Call ComfyUI /free before every N tasks (0 = only once at start).')
    parser.add_argument('--resume', action='store_true', help='Skip tasks whose PNG and JSON already exist.')
    parser.add_argument('--timeout', type=float, default=900.0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started_at = now_utc()
    wall_started = time.monotonic()

    types = {value.strip() for value in args.types.split(',') if value.strip()} or None
    item_ids = {value.strip() for value in args.item_ids.split(',') if value.strip()} or None
    tasks = load_tasks(args.plans, Path(args.image_root), types, item_ids, args.limit)
    if not tasks:
        raise SystemExit('no tasks selected')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_sizes = load_image_sizes(args.image_manifest)
    constants = runner.load_workflow_constants(args.workflow)
    comfy_input = Path(args.comfy_input_dir)
    comfy_input.mkdir(parents=True, exist_ok=True)

    print(f'tasks: {len(tasks)} | items: {len({t["item_id"] for t in tasks})} | out: {out_dir}', flush=True)
    if free_server(args.comfy_url):
        print('ComfyUI model cache cleared before batch', flush=True)
    else:
        print('WARN: could not call ComfyUI /free; continuing', flush=True)

    manifest_rows = []
    failures = []
    copied_images = {}
    item_meta_written = set()

    for index, task in enumerate(tasks, 1):
        item_dir = out_dir / task['product_type'] / task['item_id']
        item_dir.mkdir(parents=True, exist_ok=True)
        for name in ('source_image', 'image_file', 'output_size', 'duration_seconds',
                     'vram_peak_mib', 'vram_baseline_mib', 'status', 'prompt_id', 'error'):
            task.setdefault(name, '')

        # Copy the source image into ComfyUI/input once per item.
        if task['item_id'] not in copied_images:
            suffix = task['source_image'].suffix.lower()
            image_name = f"{task['item_id']}{suffix}"
            target = comfy_input / image_name
            if not target.is_file() or target.stat().st_size != task['source_image'].stat().st_size:
                shutil.copy2(task['source_image'], target)
            copied_images[task['item_id']] = image_name
            if task['item_id'] not in item_meta_written:
                width, height = source_size(task, image_sizes)
                write_json(item_dir / 'item_meta.json', {
                    'item_id': task['item_id'],
                    'product_type': task['product_type'],
                    'title': task['title'],
                    'key_tokens': task['key_tokens'],
                    'image_path': task['image_path'],
                    'source_image': task['source_image'].name,
                    'source_size': [width, height],
                    'comfy_input_name': image_name,
                })
                source_target = item_dir / f"source{task['source_image'].suffix.lower()}"
                if not source_target.is_file():
                    shutil.copy2(task['source_image'], source_target)
                item_meta_written.add(task['item_id'])
        image_name = copied_images[task['item_id']]

        png_path = item_dir / f"{task['stem']}.png"
        json_path = item_dir / f"{task['stem']}.json"
        if args.resume and png_path.is_file() and json_path.is_file():
            task['status'] = 'skipped'
            task['image_file'] = png_path.name
            task['output_size'] = json.loads(json_path.read_text(encoding='utf-8')).get('output_size', '')
            manifest_rows.append(task)
            write_manifest(out_dir, manifest_rows)
            print(f"[{index}/{len(tasks)}] SKIP {task['product_type']}/{task['item_id']}/{task['stem']}", flush=True)
            continue

        if args.free_every > 0 and (index - 1) % args.free_every == 0:
            free_server(args.comfy_url)

        width, height = source_size(task, image_sizes)
        dims = runner.match_input_dims(width, height, args.megapixels)
        file_prefix = f"confusing_pilot/{task['product_type']}/{task['item_id']}/{task['stem']}"
        ns = task_args(args, image_name, file_prefix)
        api_prompt = runner.build_api_prompt(ns, dims, task['prompt'], constants)
        task['output_size'] = [dims[0], dims[1]]

        sampler = runner.VramSampler()
        sampler.start()
        try:
            prompt_id, entry, elapsed = runner.submit_and_wait(args.comfy_url, api_prompt, args.timeout)
            outputs = runner.download_outputs(args.comfy_url, entry, item_dir)
        except Exception as error:
            task['status'] = 'failed'
            task['error'] = str(error)[:1000]
            task['vram_peak_mib'] = sampler.peak
            task['vram_baseline_mib'] = sampler.baseline
            failures.append(task)
            print(f"[{index}/{len(tasks)}] FAIL {task['product_type']}/{task['item_id']}/{task['stem']}: {error}", flush=True)
            manifest_rows.append(task)
            write_manifest(out_dir, manifest_rows)
            continue
        finally:
            sampler.stop()

        if not outputs:
            task['status'] = 'failed'
            task['error'] = 'no output image returned'
            failures.append(task)
            manifest_rows.append(task)
            write_manifest(out_dir, manifest_rows)
            print(f"[{index}/{len(tasks)}] FAIL {task['stem']}: no output", flush=True)
            continue

        downloaded = Path(outputs[0]['path'])
        if downloaded != png_path:
            if png_path.is_file():
                png_path.unlink()
            downloaded.replace(png_path)
        task['image_file'] = png_path.name
        task['status'] = 'ok'
        task['prompt_id'] = prompt_id
        task['duration_seconds'] = round(elapsed, 3)
        task['vram_peak_mib'] = sampler.peak
        task['vram_baseline_mib'] = sampler.baseline

        sidecar = {
            'item_id': task['item_id'],
            'product_type': task['product_type'],
            'title': task['title'],
            'rank': task['rank'],
            'point': task['point'],
            'attribute_type': task['attribute_type'],
            'title_evidence': task['title_evidence'],
            'prompt': task['prompt'],
            'source_image': task['source_image'].name,
            'source_size': [width, height],
            'output_size': task['output_size'],
            'image_file': png_path.name,
            'bytes': png_path.stat().st_size,
            'duration_seconds': task['duration_seconds'],
            'vram_baseline_mib': task['vram_baseline_mib'],
            'vram_peak_mib': task['vram_peak_mib'],
            'vram_peak_delta_mib': (
                task['vram_peak_mib'] - task['vram_baseline_mib']
                if task['vram_peak_mib'] and task['vram_baseline_mib'] else None
            ),
            'steps': args.steps,
            'cfg': args.cfg,
            'alpha': args.alpha,
            'seed': args.seed,
            'batch_size': 1,
            'upsampler': 'off',
            'reference_megapixels': args.reference_megapixels,
            'prompt_id': prompt_id,
        }
        write_json(json_path, sidecar)
        manifest_rows.append(task)
        write_manifest(out_dir, manifest_rows)
        print(
            f"[{index}/{len(tasks)}] OK {task['product_type']}/{task['item_id']}/{task['stem']} "
            f"{dims[0]}x{dims[1]} {elapsed:.1f}s peak={sampler.peak}MiB",
            flush=True,
        )

    write_manifest(out_dir, manifest_rows)

    total_duration = sum(row.get('duration_seconds', 0) or 0 for row in manifest_rows if row.get('status') == 'ok')
    meta = {
        'started_at': started_at,
        'finished_at': now_utc(),
        'wall_seconds': round(time.monotonic() - wall_started, 3),
        'comfy_url': args.comfy_url,
        'workflow': args.workflow,
        'models': {'unet': args.unet, 'clip': args.clip, 'vae': args.vae},
        'hyperparameters': {
            'upsampler': 'off',
            'match_input': True,
            'megapixels': args.megapixels,
            'reference_megapixels': args.reference_megapixels,
            'steps': args.steps,
            'cfg': args.cfg,
            'alpha': args.alpha,
            'sampler': args.sampler,
            'scheduler': args.scheduler,
            'seed': args.seed,
            'batch_size': 1,
        },
        'tasks_total': len(tasks),
        'succeeded': sum(1 for row in manifest_rows if row.get('status') == 'ok'),
        'failed': len(failures),
        'skipped': sum(1 for row in manifest_rows if row.get('status') == 'skipped'),
        'generation_seconds': round(total_duration, 3),
        'failures': [
            {'item_id': row['item_id'], 'stem': row['stem'], 'error': row.get('error', '')}
            for row in failures
        ],
    }
    write_json(out_dir / 'batch_meta.json', meta)
    free_server(args.comfy_url)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
