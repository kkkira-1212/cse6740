"""Safeguards for the title-only ConfusingAmazon edit-instruction generator."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'data' / 'Amazon2023' / 'ConfusingAmazon'))

import generate_confusion_edits as generator
import run_flux3_edit as flux_runner
import run_flux3_batch as batch_runner
from types import SimpleNamespace


def make_rows():
    rows = []
    for product_type in ('CHAIR', 'RUG', 'HOME'):
        for index in range(12):
            rows.append({
                'item_id': f'B{product_type[:1]}{index:03d}',
                'product_type': product_type,
                'category_l2': 'Furniture' if product_type == 'CHAIR' else 'Home Décor Products',
                'category_leaf': 'Chairs' if product_type == 'CHAIR' else 'Other',
                'title': f'{product_type} test product {index}',
                'image_path': f'{product_type.lower()}/aa/B{product_type[:1]}{index:03d}.jpg',
            })
    return rows


def point(index):
    return {
        'point': f'point {index}',
        'attribute_type': 'color',
        'title_evidence': f'evidence {index}',
        'edit_instruction': f'edit instruction {index}',
    }


class SamplingTests(unittest.TestCase):
    def test_one_per_group_is_deterministic(self):
        rows = make_rows()
        first = generator.sample_items(rows, 'product_type', 1, 20261118)
        second = generator.sample_items(rows, 'product_type', 1, 20261118)
        self.assertEqual([row['item_id'] for row in first], [row['item_id'] for row in second])
        self.assertEqual(len(first), 3)
        self.assertEqual({row['product_type'] for row in first}, {'CHAIR', 'RUG', 'HOME'})

    def test_per_group_zero_keeps_everything(self):
        rows = make_rows()
        self.assertEqual(len(generator.sample_items(rows, 'product_type', 0, 1)), len(rows))

    def test_types_filter(self):
        rows = make_rows()
        selected = generator.sample_items(rows, 'product_type', 2, 7, {'CHAIR'})
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(row['product_type'] == 'CHAIR' for row in selected))


class NormalizeTests(unittest.TestCase):
    def test_caps_at_five_and_deduplicates(self):
        payload = {
            'product': 'chair',
            'title_attributes': {},
            'key_tokens': ['a'],
            'confusion_points': [point(i) for i in range(8)] + [point(0)],
        }
        clean = generator.normalize_payload(payload)
        self.assertEqual(len(clean['confusion_points']), 5)

    def test_drops_malformed_points(self):
        bad = point(1)
        bad['edit_instruction'] = '   '
        payload = {
            'product': 'chair',
            'title_attributes': {},
            'key_tokens': [],
            'confusion_points': [bad, point(2)],
        }
        clean = generator.normalize_payload(payload)
        self.assertEqual([item['point'] for item in clean['confusion_points']], ['point 2'])

    def test_omits_rationale_field(self):
        legacy = point(1)
        legacy['why_confusable'] = 'legacy rationale'
        payload = {
            'product': 'chair',
            'title_attributes': {},
            'key_tokens': [],
            'confusion_points': [legacy],
        }
        clean = generator.normalize_payload(payload)
        self.assertNotIn('why_confusable', clean['confusion_points'][0])

    def test_rejects_quantity_and_size_points(self):
        self.assertNotIn('quantity', generator.ATTRIBUTE_TYPES)
        self.assertNotIn('size_proportion', generator.ATTRIBUTE_TYPES)
        quantity = dict(point(1), attribute_type='quantity')
        size = dict(point(2), attribute_type='size_proportion')
        valid = point(3)
        payload = {
            'product': 'chair',
            'title_attributes': {},
            'key_tokens': [],
            'confusion_points': [quantity, size, valid],
        }
        clean = generator.normalize_payload(payload)
        self.assertEqual([item['point'] for item in clean['confusion_points']], ['point 3'])
        with self.assertRaises(ValueError):
            generator.normalize_payload({
                'product': 'chair',
                'title_attributes': {},
                'key_tokens': [],
                'confusion_points': [quantity, size],
            })

    def test_rejects_empty_points(self):
        with self.assertRaises(ValueError):
            generator.normalize_payload({'confusion_points': []})


class RequestTests(unittest.TestCase):
    def settings(self):
        return generator.RunSettings(
            api_url='https://example.invalid', api_key='k', model='deepseek-flash',
            temperature=0.2, max_tokens=100, timeout=10, retries=1, workers=1,
        )

    def test_only_title_is_sent(self):
        body = generator.build_request_body('A burgundy high-back chair', self.settings())
        self.assertEqual(body['messages'][1]['content'], 'Title: A burgundy high-back chair')
        serialized = json.dumps(body)
        self.assertNotIn('image_url', serialized)
        self.assertNotIn('base64', serialized)
        self.assertEqual(
            body['response_format']['json_schema']['schema']['properties']
            ['confusion_points']['maxItems'],
            generator.MAX_POINTS,
        )


class OutputTests(unittest.TestCase):
    def test_instruction_fields_have_no_rationale(self):
        self.assertNotIn('why_confusable', generator.INSTRUCTION_FIELDS)

    def test_resume_strips_legacy_rationale(self):
        plan = {
            'item_id': 'B000000001',
            'confusion_points': [dict(point(1), why_confusable='legacy')],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'edit_plans.jsonl'
            path.write_text(json.dumps(plan) + '\n', encoding='utf-8')
            loaded = generator.read_existing_plans(path)
            self.assertNotIn('why_confusable', loaded[0]['confusion_points'][0])

    def test_write_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x.csv'
            generator.write_csv(path, ['a', 'b'], [{'a': '1', 'b': '2'}])
            with open(path, encoding='utf-8', newline='') as handle:
                self.assertEqual(list(csv.DictReader(handle)), [{'a': '1', 'b': '2'}])


class FluxRunnerTests(unittest.TestCase):
    def args(self, upsampler='off'):
        return SimpleNamespace(
            image_name='test.jpg', unet='unet.safetensors', clip='clip.safetensors',
            vae='vae.safetensors', batch_size=1, seed=1, steps=16, cfg=1.0,
            sampler='euler', scheduler='simple', filename_prefix='test',
            upsampler=upsampler, upsampler_model='up.safetensors', alpha=16.0,
            reference_megapixels=1.0, upsampler_max_length=3584,
            upsampler_temperature=1.0, upsampler_top_k=1, upsampler_top_p=0.95,
            upsampler_min_p=0.0, upsampler_repetition_penalty=1.0, upsampler_seed=2,
        )

    def constants(self):
        return {'system_prompt': 'sys', 'plain_request_template': 'Request: {a}'}

    def test_match_input_dims(self):
        self.assertEqual(flux_runner.match_input_dims(480, 498, 1.0), (1008, 1040))

    def test_core_graph(self):
        prompt = flux_runner.build_api_prompt(self.args(), (1024, 1024), 'edit it', self.constants())
        self.assertNotIn('21', prompt)
        self.assertEqual(prompt['5']['inputs']['text'], 'edit it')
        self.assertEqual(prompt['8']['inputs']['resolution.megapixels'], 1.0)
        self.assertEqual(prompt['8']['inputs']['images.image0'], ['1', 0])
        self.assertEqual(prompt['11']['inputs']['steps'], 16)
        self.assertEqual(prompt['11']['inputs']['cfg'], 1.0)

    def test_upsampler_graph(self):
        prompt = flux_runner.build_api_prompt(self.args('on'), (1024, 1024), 'edit it', self.constants())
        self.assertEqual(prompt['5']['inputs']['text'], ['21', 0])
        self.assertEqual(prompt['21']['inputs']['prompt'], 'Request: edit it')
        self.assertEqual(prompt['21']['inputs']['sampling_mode.temperature'], 1.0)
        self.assertEqual(prompt['21']['inputs']['system_prompt'], 'sys')
        self.assertIn('22', prompt)


class BatchRunnerTests(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(batch_runner.slugify('19"x30" size/proportion'), '19-x30-size-proportion')
        self.assertEqual(batch_runner.slugify('HOMES: Inside + Out branding'), 'homes-inside-out-branding')

    def test_load_tasks_flattens_and_names(self):
        plan = {
            'item_id': 'B000000001', 'product_type': 'CHAIR', 'title': 'A chair',
            'key_tokens': ['Grey'], 'image_path': 'chair/aa/B000000001.jpg',
            'confusion_points': [point(1), point(2)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            plans = Path(tmp) / 'edit_plans.jsonl'
            plans.write_text(json.dumps(plan) + '\n', encoding='utf-8')
            tasks = batch_runner.load_tasks(plans, Path(tmp) / 'images')
            self.assertEqual(len(tasks), 2)
            self.assertEqual([task['stem'] for task in tasks], ['01_point-1', '02_point-2'])
            self.assertEqual(tasks[0]['prompt'], 'edit instruction 1')

    def test_manifest_includes_prompt(self):
        self.assertIn('prompt', batch_runner.MANIFEST_FIELDS)


if __name__ == '__main__':
    unittest.main()
