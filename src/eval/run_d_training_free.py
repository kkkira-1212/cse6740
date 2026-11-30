
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

MAIN = 'f99c4769e4683d79ee815bb2e8ddc9a8152121cd'
JANE = '84ef73372c124097a58a604b9447b6e63a4e8b9d'
HOME = 'data/releases/abo-home-reciprocal-v3-candidate/'
OOD = 'data/releases/abo-ood-v3-20261115-candidate/'
FINAL = 'scores/v3_final/'
SPLITS = ('test', 'ood_near', 'ood_far')
TYPES = ('N1', 'N2', 'N3')
ZS = ('CLIP ZS', 'BLIP ZS', 'SigLIP ZS', 'ALIGN ZS')
TARGETS = (0.90, 0.95)
METRICS = ('rank', 'both_correct', 'pos_recall', 'neg_recall', 'accuracy', 'auc')


class Repo:
    def __init__(self, path):
        self.path = path

    def blob(self, name, ref=MAIN):
        return subprocess.check_output(['git', '-C', str(self.path), 'show', f'{ref}:{name}'])

    def table(self, name, ref=MAIN):
        return csv_rows(self.blob(name, ref))

    def json(self, name, ref=MAIN):
        return json.loads(self.blob(name, ref))


def csv_rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


@dataclass
class Benchmark:
    rows: dict
    pairs: dict
    hashes: dict

    @classmethod
    def load(cls, repo):
        home_blob = repo.blob(HOME + 'pairs.csv')
        ood_blob = repo.blob(OOD + 'eval_pairs.csv')
        home, ood = csv_rows(home_blob), csv_rows(ood_blob)
        h_ex = {r['pair_id']: r['exchange_id'] for r in repo.table(HOME + 'n3_provenance.csv')}
        o_ex = {r['anchor_item_id']: r['exchange_id'] for r in repo.table(OOD + 'eval_n3_provenance.csv')}
        records = {}
        pairs = {}
        for split in ('val', *SPLITS):
            rows = [r for r in home + ood if r['split'] == split]
            positives = {r['anchor_item_id']: r for r in rows if r['label'] == '1'}
            negatives = [r for r in rows if r['label'] == '0']
            assert len(positives) == len(negatives)
            assert {r['anchor_item_id'] for r in negatives} == positives.keys()
            assert len({r['pair_id'] for r in rows}) == len(rows)
            records[split] = {r['pair_id'] for r in rows}
            pairs[split] = []
            for neg in negatives:
                anchor = neg['anchor_item_id']
                pos = positives[anchor]
                assert pos['image_path'] == neg['image_path']
                if neg['neg_type'] == 'N3':
                    group = (h_ex[neg['pair_id']] if split in ('val', 'test') else o_ex[anchor])
                else:
                    group = neg['anchor_group_id'] or anchor
                pairs[split].append({
                    'anchor': anchor, 'p': pos['pair_id'], 'n': neg['pair_id'],
                    'kind': neg['neg_type'], 'group': group, 'category': neg['category'],
                    'negative_label_status': neg['label_status'],
                })
        assert [len(pairs[s]) for s in ('val', *SPLITS)] == [328, 343, 138, 146]
        return cls(records, pairs, {
            'val': digest(home_blob), 'test': digest(home_blob),
            'ood_near': digest(ood_blob), 'ood_far': digest(ood_blob),
        })

    def subset(self, split, kind):
        return [p for p in self.pairs[split] if kind == 'all' or p['kind'] == kind]


@dataclass
class Model:
    name: str
    scores: dict
    threshold: float
    published: dict

    def values(self, split, pairs):
        table = self.scores[split]
        return np.array([(table[p['p']], table[p['n']]) for p in pairs], dtype=float)


def read_scores(blob, expected):
    rows = csv_rows(blob)
    scores = {r['pair_id']: float(r['score']) for r in rows}
    assert len(scores) == len(rows) and set(scores) == expected
    assert np.isfinite(list(scores.values())).all()
    return scores


def load_models(repo, benchmark):
    models = {}
    refs = repo.json('configs/wp8_v3_reference_freeze.json', JANE)['models']
    clip_stems = [('CLIP ZS', 'clip_zero_shot_v3')]
    clip_stems.extend((f'LoRA {i}', f'clip_lora_v3_r16_both_seed{i}') for i in range(3))
    clip_stems.extend((f'Full {i}', f'clip_full_v3_both_seed{i}') for i in range(3))
    specifications = [(MAIN, name, stem, None) for name, stem in clip_stems]
    specifications.extend((JANE, name, stem, refs[key]) for name, stem, key in [
        ('BLIP ZS', 'blip_itm_b', 'blip-itm-b'), ('SigLIP ZS', 'siglip_b16', 'siglip-b16'),
        ('ALIGN ZS', 'align_b', 'align-b')
    ])
    for ref, name, stem, jane_config in specifications:
        path = FINAL + stem
        scores, published = {}, {}
        if jane_config:
            val_blob = repo.blob(jane_config['val_scores'], ref)
            assert digest(val_blob) == jane_config['val_scores_sha256']
            threshold = float(jane_config['id_val_threshold'])
        else:
            val_blob = repo.blob(path + '_val.csv', ref)
            val_meta = repo.json(path + '_val.meta.json', ref)
            assert val_meta['pairs_sha256'] == benchmark.hashes['val']
            assert digest(val_blob) == val_meta['scores_sha256']
            threshold = float(val_meta['threshold'])
        scores['val'] = read_scores(val_blob, benchmark.rows['val'])
        for tag, domain_ids in [(('_id_test' if jane_config else '_id'), ('test',)),
                                ('_ood', ('ood_near', 'ood_far'))]:
            tag_path = path + tag
            raw = repo.blob(tag_path + '.csv', ref)
            meta = repo.json(tag_path + ('_meta.json' if jane_config else '.meta.json'), ref)
            assert meta['pairs_sha256'] == benchmark.hashes[domain_ids[0]]
            if jane_config:
                assert meta['resolved_commit'] == jane_config['revision']
            else:
                assert digest(raw) == meta['scores_sha256']
                assert float(meta['threshold']) == threshold
            combined = read_scores(raw, set.union(*(benchmark.rows[d] for d in domain_ids)))
            for domain in domain_ids:
                scores[domain] = {k: combined[k] for k in benchmark.rows[domain]}
            for row in repo.table(tag_path + '_eval_matched.csv', ref):
                assert np.isclose(float(row['threshold']), threshold, atol=1e-10, rtol=0)
                published[row['split'], row['neg_type']] = row
        model = Model(name, scores, threshold, published)
        val = model.values('val', benchmark.pairs['val'])
        assert accuracy(val, threshold) >= accuracy(val, oracle_threshold(val)) - 1e-12
        models[name] = model
    return models


def labels_and_scores(values):
    y = np.tile([1, 0], len(values))
    return y, values.ravel()


def accuracy(values, t):
    return ((values[:, 0] >= t).mean() + (values[:, 1] < t).mean()) / 2


def oracle_threshold(values):
    y, scores = labels_and_scores(values)
    fpr, tpr, ts = roc_curve(y, scores, drop_intermediate=False)
    objective = (1 + tpr - fpr) / 2
    return ts[np.flatnonzero(np.isclose(objective, objective.max(), atol=1e-12, rtol=0))[-1]]


def accept_threshold(values, target):
    positives = np.sort(values[:, 0])
    keep = int(np.ceil(len(positives) * target - 1e-12))
    return positives[len(positives) - keep]


def point(values, t):
    p, n = values.T
    rank = p > n
    pp, nn = p >= t, n < t
    return {
        'rank': float(rank.mean()), 'both_correct': float((pp & nn).mean()),
        'pos_recall': float(pp.mean()), 'neg_recall': float(nn.mean()),
        'accuracy': float((pp.mean() + nn.mean()) / 2),
        'rank_win_n': int(rank.sum()), 'rank_ties_n': int((p == n).sum()),
        'both_correct_n': int((pp & nn).sum()),
        'rank_win_both_pass_n': int((rank & pp & ~nn).sum()),
        'rank_win_both_reject_n': int((rank & ~pp & nn).sum()),
        'rank_fail_n': int((~rank).sum()),
    }


def percentile_fusion(benchmark, sources, name):
    normalized = {}
    for source in sources:
        x, counts = np.unique(list(source.scores['val'].values()), return_counts=True)
        mid_cdf = (np.cumsum(counts) - counts / 2) / counts.sum()
        normalized[source.name] = (x, mid_cdf)
    scores = {}
    for split, IDs in benchmark.rows.items():
        ids = sorted(IDs)
        transformed = [
            np.interp([model.scores[split][pid] for pid in ids], *normalized[model.name], left=0, right=1)
            for model in sources
        ]
        scores[split] = dict(zip(ids, np.mean(transformed, axis=0)))
    val_values = np.array([(scores['val'][p['p']], scores['val'][p['n']]) for p in benchmark.pairs['val']])
    return Model(name, scores, float(oracle_threshold(val_values)), {})


def slice_results(model, benchmark):
    records = []
    val = model.values('val', benchmark.pairs['val'])
    val_T = {f'{target:.0%}': accept_threshold(val, target) for target in TARGETS}
    for split in SPLITS:
        domain = model.values(split, benchmark.pairs[split])
        t_oracle = oracle_threshold(domain)
        for kind in ('all', *TYPES):
            pairs = benchmark.subset(split, kind)
            values = model.values(split, pairs)
            result = point(values, model.threshold)
            auc = roc_auc_score(*labels_and_scores(values))
            for metric, field in [('auc', 'auc'), ('rank', 'paired_ranking_accuracy'),
                                  ('pos_recall', 'positive_recall'), ('neg_recall', 'negative_recall')]:
                if (split, kind) in model.published:
                    observed = auc if metric == 'auc' else result[metric]
                    assert np.isclose(observed, float(model.published[split, kind][field])), (
                        model.name, split, kind, metric, observed, model.published[split, kind][field]
                    )
            assert result['rank_win_n'] == sum(result[k] for k in (
                'both_correct_n', 'rank_win_both_pass_n', 'rank_win_both_reject_n'))
            row = {
                'model': model.name, 'split': split, 'type': kind,
                'n': len(pairs), 'frozen_threshold': model.threshold, 'auc': auc, **result,
                'rank_correct_audit_fail_fraction': (
                    (result['rank_win_n'] - result['both_correct_n']) / result['rank_win_n']
                    if result['rank_win_n'] else None
                ),
                'oracle_domain_accuracy': accuracy(values, t_oracle),
                'oracle_slice_accuracy': accuracy(values, oracle_threshold(values)),
            }
            for target in TARGETS:
                key = f'{target:.0%}'
                available = point(values, val_T[key])
                diagnostic = point(values, accept_threshold(values, target))
                for method, scores in [('idval', available), ('testroc', diagnostic)]:
                    row[f'{method}_{key}_pos'] = scores['pos_recall']
                    row[f'{method}_{key}_neg'] = scores['neg_recall']
            if kind == 'N3':
                groups = group_ids(pairs)
                p, n = values.T
                assert all(len(idx) == 2 for idx in groups)
                row['n_exchanges'] = len(groups)
                row['all_directions_rank_correct'] = sum(bool((p[idx] > n[idx]).all()) for idx in groups)
                row['all_directions_both_correct'] = sum(bool(((p[idx] >= model.threshold) &
                                                               (n[idx] < model.threshold)).all()) for idx in groups)
            records.append(row)
        result = [r for r in records if r['split'] == split and r['type'] != 'all']
        for field in ('rank', 'both_correct', 'auc', 'pos_recall', 'neg_recall', 'accuracy'):
            records[-4][f'type_macro_{field}'] = sum(r[field] for r in result) / len(TYPES)
    return records


def group_ids(pairs):
    groups = {}
    for i, pair in enumerate(pairs):
        groups.setdefault((pair['kind'], pair['group']), []).append(i)
    return list(groups.values())


def weights_for(pairs, draws=1000):
    rng = np.random.default_rng(0)
    weights = np.zeros((draws, len(pairs)), dtype=np.int16)
    for kind in TYPES:
        ii = [i for i, row in enumerate(pairs) if row['kind'] == kind]
        if not ii:
            continue
        blocks = [[ii[j] for j in block] for block in group_ids([pairs[i] for i in ii])]
        if kind == 'N3':
            assert all(len(block) == 2 for block in blocks)
        sampled = rng.integers(len(blocks), size=(draws, len(blocks)))
        for block_id, block in enumerate(blocks):
            weights[:, block] = (sampled == block_id).sum(axis=1)[:, None]
    return weights


def weighted_auc(values, weights):
    y, scores = labels_and_scores(values)
    order = np.argsort(scores, kind='stable')
    first = np.r_[0, np.flatnonzero(np.diff(scores[order]) != 0) + 1]
    pair_w = weights[:, order // 2]
    pos = np.add.reduceat(pair_w * y[order], first, axis=1)
    neg = np.add.reduceat(pair_w * (1 - y[order]), first, axis=1)
    denominator = pos.sum(axis=1) * neg.sum(axis=1)
    lower_neg = np.cumsum(neg, axis=1) - neg
    return (pos * (lower_neg + neg / 2)).sum(axis=1) / denominator


def sample_metrics(values, threshold, weights):
    p, n = values.T
    pp, nn = p >= threshold, n < threshold
    binary = np.column_stack((p > n, pp & nn, pp, nn, (pp.astype(float) + nn) / 2))
    draws = (weights @ binary) / weights.sum(axis=1)[:, None]
    scores = np.column_stack((draws, weighted_auc(values, weights)))
    assert np.allclose(weighted_auc(values, np.ones((1, len(values)))),
                       roc_auc_score(*labels_and_scores(values)))
    return scores


def paired_results(benchmark, models):
    output = []
    for split in SPLITS:
        for kind in ('all', *TYPES):
            pairs = benchmark.subset(split, kind)
            weights = weights_for(pairs)
            original = np.ones((1, len(pairs)), dtype=np.int16)
            draw, stat = {}, {}
            loop = ['CLIP ZS', *(f'{family} {seed}' for family in ('LoRA', 'Full') for seed in range(3))]
            for name in loop:
                m = models[name]
                values = m.values(split, pairs)
                draw[name] = sample_metrics(values, m.threshold, weights)
                stat[name] = sample_metrics(values, m.threshold, original)[0]
            comparisons = [(m, 'CLIP ZS') for m in loop[1:]]
            comparisons += [(f'LoRA {seed}', f'Full {seed}') for seed in range(3)]
            if kind == 'all':
                fusion_comparisons = [
                    ('Fusion BLIP + SigLIP', 'BLIP ZS'),
                    ('Fusion BLIP + SigLIP', 'SigLIP ZS'),
                    *(('Fusion 4 ZS', model) for model in ZS),
                ]
                for name in dict.fromkeys(key for comparison in fusion_comparisons for key in comparison):
                    if name in draw:
                        continue
                    model = models[name]
                    values = model.values(split, pairs)
                    draw[name] = sample_metrics(values, model.threshold, weights)
                    stat[name] = sample_metrics(values, model.threshold, original)[0]
                comparisons.extend(fusion_comparisons)
            for a, b in comparisons:
                quantiles = np.quantile(draw[a] - draw[b], [0.025, 0.975], axis=0)
                for i, metric in enumerate(METRICS):
                    output.append({
                        'split': split, 'type': kind, 'n': len(pairs), 'groups': len(group_ids(pairs)),
                        'model': a, 'baseline': b, 'metric': metric,
                        'delta': stat[a][i] - stat[b][i],
                        'lo95': quantiles[0, i], 'hi95': quantiles[1, i],
                    })
    return output



def weighted_operating_point(values, weights, target):
    positives, negatives = values.T
    order = np.argsort(-positives, kind='stable')
    n = weights.sum(axis=1)
    keep = np.ceil(n * target - 1e-12)
    slot = (np.cumsum(weights[:, order], axis=1) >= keep[:, None]).argmax(axis=1)
    thresholds = positives[order[slot]]
    reject = ((negatives[None, :] < thresholds[:, None]) * weights).sum(axis=1) / n
    accept = ((positives[None, :] >= thresholds[:, None]) * weights).sum(axis=1) / n
    assert np.all(accept >= target - 1e-12)
    return accept, reject


def operating_curve(benchmark, models):
    output = []
    machine = ['CLIP ZS', *(f'{family} {seed}' for family in ('LoRA', 'Full') for seed in range(3))]
    for split in SPLITS:
        for kind in ('all', *TYPES):
            pairs = benchmark.subset(split, kind)
            weights = weights_for(pairs)
            unit = np.ones((1, len(pairs)), dtype=np.int16)
            for target in (0.80, 0.85, 0.90, 0.95, 0.98):
                baseline = models['CLIP ZS'].values(split, pairs)
                _, baseline_draw = weighted_operating_point(baseline, weights, target)
                _, baseline_point = weighted_operating_point(baseline, unit, target)
                for name in machine:
                    values = models[name].values(split, pairs)
                    accept, reject = weighted_operating_point(values, unit, target)
                    _, draws = weighted_operating_point(values, weights, target)
                    lo, hi = np.quantile(draws - baseline_draw, [0.025, 0.975])
                    output.append({
                        'split': split, 'type': kind, 'n': len(pairs), 'model': name,
                        'test_pos_recall_floor': target, 'actual_pos_recall': accept[0],
                        'neg_recall': reject[0], 'delta_vs_clip_zs': reject[0]-baseline_point[0],
                        'lo95_exploratory': lo, 'hi95_exploratory': hi,
                    })
    return output


def error_audit(benchmark, models):
    output = []
    references = ('CLIP ZS', 'BLIP ZS', 'SigLIP ZS', 'ALIGN ZS')
    for split in SPLITS:
        for kind in ('all', *TYPES):
            pairs = benchmark.subset(split, kind)
            values = {name: models[name].values(split, pairs) for name in references}
            both = np.stack([
                (values[name][:, 0] >= models[name].threshold) & (values[name][:, 1] < models[name].threshold)
                for name in references
            ])
            rank = np.stack([values[name][:, 0] > values[name][:, 1] for name in references])
            missed_all = rank.all(axis=0) & ~both.any(axis=0)
            output.append({
                'split': split, 'type': kind, 'n': len(pairs),
                'rank_all_four': int(rank.all(axis=0).sum()),
                'both_all_four': int(both.all(axis=0).sum()),
                'both_any_one': int(both.any(axis=0).sum()),
                'all_rank_correct_none_audit_correct': int(missed_all.sum()),
                'common_missed_anchor_ids': ' '.join(p['anchor'] for p, hit in zip(pairs, missed_all) if hit),
            })
    return output


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description='Training-free V3 ranking and single-title diagnostics')
    parser.add_argument('repo', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    repo = Repo(args.repo)
    benchmark = Benchmark.load(repo)
    models = load_models(repo, benchmark)
    combinations = {
        'Fusion 4 ZS': ZS, 'Fusion BLIP + SigLIP': ('BLIP ZS', 'SigLIP ZS'),
        'Fusion 3 LoRA seeds': tuple(f'LoRA {i}' for i in range(3))
    }
    for name, members in combinations.items():
        models[name] = percentile_fusion(benchmark, [models[m] for m in members], name)
    metrics = [record for model in models.values() for record in slice_results(model, benchmark)]
    paired = paired_results(benchmark, models)
    audit = error_audit(benchmark, models)
    curves = operating_curve(benchmark, models)
    write_csv(args.destination / 'slice_metrics.csv', metrics)
    write_csv(args.destination / 'paired_deltas.csv', paired)
    write_csv(args.destination / 'model_agreement.csv', audit)
    write_csv(args.destination / 'matched_operating_curve.csv', curves)
    metadata = {
        'sources': {'CLIP': MAIN, 'references': JANE}, 'pair_hashes': benchmark.hashes,
        'models': {name: model.threshold for name, model in models.items()},
        'fusion_members': combinations, 'bootstrap_resamples': 1000, 'bootstrap_seed': 0,
        'rows': {'slice_metrics': len(metrics), 'paired_deltas': len(paired), 'model_agreement': len(audit), 'operating_curve': len(curves)}
    }
    (args.destination / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
