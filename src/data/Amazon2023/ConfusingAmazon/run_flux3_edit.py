"""Run one FLUX 3 Image Klein image-to-image edit through a local ComfyUI server.

Builds an API-format prompt equivalent to the official
`flux3_klein_int8_i2i.json` workflow, submits it to /prompt, samples GPU memory
while it runs, and copies the resulting image plus a run_meta.json into an
output directory.

Examples:
    # core i2i only, full caption, no 9B prompt upsampler
    python src/data/Amazon2023/ConfusingAmazon/run_flux3_edit.py \
      --image data/processed/amr-home-v1/images/chair/4b/B0932LY4YS.jpg \
      --out-dir data/processed/amr-home-v1/ConfusingAmazon/flux3_edit/run01_no_upsampler \
      --width 1024 --height 1024 --upsampler off \
      --prompt "Lower the top of the backrest by roughly one fifth ..."

    # with the prompt upsampler (9B) enabled
    ... --upsampler on --prompt "make it a mid-back chair"

Requires a running ComfyUI server (`run_nvidia_gpu.bat`) and `requests`.
"""
import argparse
import json
import math
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import requests

DEFAULT_WORKFLOW = Path(r'C:/Users/Aaron/Downloads/ComfyUI/flux3_klein_int8_i2i.json')
DEFAULT_COMFY_INPUT = Path(r'C:/Users/Aaron/Downloads/ComfyUI/ComfyUI/input')
DEFAULT_UNET = 'flux3-image-klein-int8-convrot.safetensors'
DEFAULT_CLIP = 'qwen3vl_4b_int8_convrot.safetensors'
DEFAULT_VAE = 'flux2-vae.safetensors'
DEFAULT_UPSAMPLER = 'qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors'
UP_SUBGRAPH = '294d97c2-5179-4d93-a7ae-87b9745df54a'


def load_workflow_constants(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    subs = {sub['id']: sub for sub in data['definitions']['subgraphs']}
    up = subs[UP_SUBGRAPH]
    nodes = {node['id']: node for node in up['nodes']}
    return {
        'system_prompt': nodes[114]['widgets_values'][0],
        'plain_request_template': nodes[134]['widgets_values'][0],
        'default_upsampler': nodes[112]['widgets_values'][0],
    }


def gpu_used_mib():
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            text=True, timeout=10,
        )
        return int(output.strip().splitlines()[0])
    except Exception:
        return None


class VramSampler(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.baseline = gpu_used_mib()
        self.peak = self.baseline
        self.samples = 0

    def run(self):
        while not self.stop_event.is_set():
            used = gpu_used_mib()
            if used is not None:
                self.peak = used if self.peak is None else max(self.peak, used)
                self.samples += 1
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)


def match_input_dims(width, height, megapixels, multiple=16):
    scale = math.sqrt(megapixels * 1024 * 1024 / (width * height))
    new_w = max(multiple, round(width * scale / multiple) * multiple)
    new_h = max(multiple, round(height * scale / multiple) * multiple)
    return new_w, new_h


def build_api_prompt(args, dims, prompt_text, constants):
    width, height = dims
    alpha = float(args.alpha)
    shift = math.log(alpha)
    use_upsampler = args.upsampler == 'on'
    upsampler_model = args.upsampler_model or DEFAULT_UPSAMPLER

    prompt = {
        '1': {
            'class_type': 'LoadImage',
            'inputs': {'image': args.image_name},
            '_meta': {'title': 'Image'},
        },
        '2': {
            'class_type': 'UNETLoader',
            'inputs': {'unet_name': args.unet, 'weight_dtype': 'default'},
            '_meta': {'title': 'Diffusion model'},
        },
        '3': {
            'class_type': 'CLIPLoader',
            'inputs': {'clip_name': args.clip, 'type': 'flux3', 'device': 'default'},
            '_meta': {'title': 'Text encoder'},
        },
        '4': {
            'class_type': 'VAELoader',
            'inputs': {'vae_name': args.vae},
            '_meta': {'title': 'VAE'},
        },
        '5': {
            'class_type': 'CLIPTextEncode',
            'inputs': {
                'text': ['21', 0] if use_upsampler else prompt_text,
                'clip': ['3', 0],
            },
            '_meta': {'title': 'Positive prompt'},
        },
        '6': {
            'class_type': 'CLIPTextEncode',
            'inputs': {'text': '', 'clip': ['3', 0]},
            '_meta': {'title': 'Negative prompt'},
        },
        '7': {
            'class_type': 'ModelSamplingFlux',
            'inputs': {
                'model': ['2', 0],
                'max_shift': shift,
                'base_shift': shift,
                'width': width,
                'height': height,
            },
            '_meta': {'title': 'Timestep shift'},
        },
        '8': {
            'class_type': 'ReferenceMultiLatent',
            'inputs': {
                'positive': ['5', 0],
                'negative': ['6', 0],
                'vae': ['4', 0],
                'resolution': 'resize',
                'resolution.megapixels': float(args.reference_megapixels),
                'images.image0': ['1', 0],
            },
            '_meta': {'title': 'Reference image'},
        },
        '9': {
            'class_type': 'EmptyFlux2LatentImage',
            'inputs': {'width': width, 'height': height, 'batch_size': args.batch_size},
            '_meta': {'title': 'Output size'},
        },
        '10': {
            'class_type': 'RepeatLatentBatch',
            'inputs': {'samples': ['9', 0], 'amount': args.batch_size},
            '_meta': {'title': 'Batch'},
        },
        '11': {
            'class_type': 'KSampler',
            'inputs': {
                'model': ['7', 0],
                'seed': args.seed,
                'steps': args.steps,
                'cfg': args.cfg,
                'sampler_name': args.sampler,
                'scheduler': args.scheduler,
                'positive': ['8', 0],
                'negative': ['8', 1],
                'latent_image': ['10', 0],
                'denoise': 1.0,
            },
            '_meta': {'title': 'KSampler'},
        },
        '12': {
            'class_type': 'VAEDecode',
            'inputs': {'samples': ['11', 0], 'vae': ['4', 0]},
            '_meta': {'title': 'VAE decode'},
        },
        '13': {
            'class_type': 'SaveImage',
            'inputs': {'images': ['12', 0], 'filename_prefix': args.filename_prefix},
            '_meta': {'title': 'Save image'},
        },
    }

    if use_upsampler:
        request_text = constants['plain_request_template'].replace('{a}', prompt_text)
        prompt['20'] = {
            'class_type': 'CLIPLoader',
            'inputs': {'clip_name': upsampler_model, 'type': 'flux3', 'device': 'default'},
            '_meta': {'title': 'Prompt upsampler model'},
        }
        prompt['21'] = {
            'class_type': 'TextGenerate',
            'inputs': {
                'clip': ['20', 0],
                'prompt': request_text,
                'max_length': args.upsampler_max_length,
                'sampling_mode': 'on',
                'sampling_mode.temperature': args.upsampler_temperature,
                'sampling_mode.top_k': args.upsampler_top_k,
                'sampling_mode.top_p': args.upsampler_top_p,
                'sampling_mode.min_p': args.upsampler_min_p,
                'sampling_mode.repetition_penalty': args.upsampler_repetition_penalty,
                'sampling_mode.seed': args.upsampler_seed,
                'sampling_mode.presence_penalty': 0.0,
                'thinking': False,
                'use_default_template': True,
                'mtp': 'off',
                'system_prompt': constants['system_prompt'],
                'image': ['1', 0],
            },
            '_meta': {'title': 'Prompt upsampler'},
        }
        prompt['22'] = {
            'class_type': 'PreviewAny',
            'inputs': {'source': ['21', 0]},
            '_meta': {'title': 'Upsampled prompt'},
        }
    return prompt


def submit_and_wait(url, prompt, timeout):
    client_id = str(uuid.uuid4())
    response = requests.post(url + '/prompt', json={'prompt': prompt, 'client_id': client_id}, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f'submit failed HTTP {response.status_code}: {response.text[:4000]}')
    prompt_id = response.json()['prompt_id']
    print(f'queued prompt_id={prompt_id}', flush=True)

    started = time.monotonic()
    while time.monotonic() - started < timeout:
        history = requests.get(url + f'/history/{prompt_id}', timeout=30).json()
        if prompt_id in history:
            entry = history[prompt_id]
            status = entry.get('status', {})
            if status.get('status_str') == 'error' or status.get('completed') is False:
                messages = status.get('messages', [])
                raise RuntimeError(f'execution failed: {json.dumps(messages, ensure_ascii=False)[:4000]}')
            return prompt_id, entry, time.monotonic() - started
        time.sleep(1)
    raise RuntimeError(f'prompt {prompt_id} did not finish within {timeout}s')


def download_outputs(url, entry, out_dir):
    saved = []
    for node_id, output in entry.get('outputs', {}).items():
        for image in output.get('images', []):
            params = {
                'filename': image['filename'],
                'subfolder': image.get('subfolder', ''),
                'type': image.get('type', 'output'),
            }
            response = requests.get(url + '/view', params=params, timeout=120)
            response.raise_for_status()
            target = out_dir / Path(image['filename']).name
            target.write_bytes(response.content)
            saved.append({
                'node_id': node_id,
                'filename': image['filename'],
                'subfolder': params['subfolder'],
                'path': str(target),
                'bytes': len(response.content),
            })
    return saved


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Run one FLUX 3 Klein image edit via ComfyUI.')
    parser.add_argument('--comfy-url', default='http://127.0.0.1:8188')
    parser.add_argument('--workflow', default=str(DEFAULT_WORKFLOW))
    parser.add_argument('--image', required=True, help='Source image to edit.')
    parser.add_argument('--image-name', default='', help='Filename inside ComfyUI/input (default: basename).')
    parser.add_argument('--comfy-input-dir', default=str(DEFAULT_COMFY_INPUT))
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--prompt', default='', help='Short request or full target caption.')
    parser.add_argument('--prompt-file', default='', help='Read the prompt from a UTF-8 text file.')
    parser.add_argument('--upsampler', choices=['on', 'off'], default='off')
    parser.add_argument('--upsampler-model', default=DEFAULT_UPSAMPLER)
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--height', type=int, default=1024)
    parser.add_argument('--match-input', action='store_true',
                        help='Ignore --width/--height and scale the source to --megapixels, keeping its ratio.')
    parser.add_argument('--megapixels', type=float, default=1.0)
    parser.add_argument('--reference-megapixels', type=float, default=1.0)
    parser.add_argument('--unet', default=DEFAULT_UNET)
    parser.add_argument('--clip', default=DEFAULT_CLIP)
    parser.add_argument('--vae', default=DEFAULT_VAE)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--cfg', type=float, default=1.0)
    parser.add_argument('--alpha', type=float, default=16.0)
    parser.add_argument('--sampler', default='euler')
    parser.add_argument('--scheduler', default='simple')
    parser.add_argument('--seed', type=int, default=758781618552631)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--filename-prefix', default='')
    parser.add_argument('--timeout', type=float, default=900.0)
    parser.add_argument('--tag', default='run')
    parser.add_argument('--upsampler-max-length', type=int, default=3584)
    parser.add_argument('--upsampler-temperature', type=float, default=1.0)
    parser.add_argument('--upsampler-top-k', type=int, default=1)
    parser.add_argument('--upsampler-top-p', type=float, default=0.95)
    parser.add_argument('--upsampler-min-p', type=float, default=0.0)
    parser.add_argument('--upsampler-repetition-penalty', type=float, default=1.0)
    parser.add_argument('--upsampler-seed', type=int, default=758781618552631)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_text = args.prompt
    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding='utf-8').strip()
    if not prompt_text:
        raise SystemExit('--prompt or --prompt-file is required')
    if args.upsampler == 'on':
        prompt_text = args.prompt or prompt_text

    source = Path(args.image)
    if not source.is_file():
        raise SystemExit(f'source image not found: {source}')
    image_name = args.image_name or source.name
    comfy_input = Path(args.comfy_input_dir)
    comfy_input.mkdir(parents=True, exist_ok=True)
    if (comfy_input / image_name).resolve() != source.resolve():
        shutil.copy2(source, comfy_input / image_name)
    args.image_name = image_name

    constants = load_workflow_constants(args.workflow)
    if args.upsampler == 'on' and not args.upsampler_model:
        args.upsampler_model = DEFAULT_UPSAMPLER

    from PIL import Image
    with Image.open(source) as image:
        src_w, src_h = image.size
    if args.match_input:
        dims = match_input_dims(src_w, src_h, args.megapixels)
    else:
        dims = (args.width, args.height)

    api_prompt = build_api_prompt(args, dims, prompt_text, constants)
    prompt_path = out_dir / 'api_prompt.json'
    prompt_path.write_text(json.dumps(api_prompt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    sampler = VramSampler()
    sampler.start()
    try:
        prompt_id, entry, elapsed = submit_and_wait(args.comfy_url, api_prompt, args.timeout)
    finally:
        sampler.stop()

    outputs = download_outputs(args.comfy_url, entry, out_dir)
    upsampled_prompt = None
    if args.upsampler == 'on':
        text = entry.get('outputs', {}).get('22', {}).get('text')
        if isinstance(text, (list, tuple)) and text:
            upsampled_prompt = text[0]
        elif isinstance(text, str):
            upsampled_prompt = text
    meta = {
        'tag': args.tag,
        'prompt_id': prompt_id,
        'source_image': str(source),
        'source_size': [src_w, src_h],
        'output_size': list(dims),
        'size_mode': 'match_input' if args.match_input else 'fixed',
        'reference_megapixels': args.reference_megapixels,
        'prompt': prompt_text,
        'upsampled_prompt': upsampled_prompt,
        'upsampler': args.upsampler,
        'upsampler_model': args.upsampler_model if args.upsampler == 'on' else None,
        'models': {'unet': args.unet, 'clip': args.clip, 'vae': args.vae},
        'steps': args.steps,
        'cfg': args.cfg,
        'alpha': args.alpha,
        'sampler': args.sampler,
        'scheduler': args.scheduler,
        'seed': args.seed,
        'batch_size': args.batch_size,
        'duration_seconds': round(elapsed, 3),
        'vram_baseline_mib': sampler.baseline,
        'vram_peak_mib': sampler.peak,
        'vram_peak_delta_mib': (sampler.peak - sampler.baseline) if sampler.peak and sampler.baseline else None,
        'vram_samples': sampler.samples,
        'outputs': outputs,
    }
    (out_dir / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
