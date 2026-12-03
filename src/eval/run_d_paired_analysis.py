
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np

COMMIT = 'f99c4769e4683d79ee815bb2e8ddc9a8152121cd'
FINAL = 'scores/v3_final/'
HOME = 'data/releases/abo-home-reciprocal-v3-candidate/'
OOD = 'data/releases/abo-ood-v3-20261115-candidate/'
METRICS = ('排序正确', '错标题检出', '正确标题通过', '两条都判对', '平衡准确率')


class Repository:
    def __init__(self, path):
        self.path = path

    def blob(self, name):
        return subprocess.check_output(
            ['git', '-C', str(self.path), 'show', f'{COMMIT}:{name}']
        )

    @staticmethod
    def rows(blob):
        return list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))

    def csv(self, name):
        return self.rows(self.blob(name))

    def json(self, name):
        return json.loads(self.blob(name))


@dataclass
class Slice:
    split: str
    kind: str
    pairs: list
    blocks: list

    @classmethod
    def build(cls, pairs, provenance, split, kind):
        split_rows = [row for row in pairs if row['split'] == split]
        positives = {row['anchor_item_id']: row['pair_id'] for row in split_rows if row['label'] == '1'}
        block_members = defaultdict(list)
        selected = []
        for row in split_rows:
            if row['neg_type'] != kind:
                continue
            anchor = row['anchor_item_id']
            key = provenance[row['pair_id']] if kind == 'N3' else row['anchor_group_id'] or anchor
            block_members[key].append(len(selected))
            selected.append((positives[anchor], row['pair_id']))
        blocks = list(block_members.values())
        if kind == 'N3':
            assert all(len(block) == 2 for block in blocks)
        return cls(split, kind, selected, blocks)


@dataclass
class Model:
    scores: dict
    threshold: float
    metrics: dict

    @classmethod
    def load(cls, repo, stem, pair_blob, expected_ids):
        stem = FINAL + stem
        raw_scores = repo.blob(stem + '.csv')
        meta = repo.json(stem + '.meta.json')
        assert hashlib.sha256(pair_blob).hexdigest() == meta['pairs_sha256']
        assert hashlib.sha256(raw_scores).hexdigest() == meta['scores_sha256']
        rows = repo.rows(raw_scores)
        scores = {r['pair_id']: float(r['score']) for r in rows}
        assert len(scores) == len(rows) and scores.keys() == expected_ids
        assert np.isfinite(list(scores.values())).all()
        threshold = float(meta['threshold'])
        metrics = {(r['split'], r['neg_type']): r for r in repo.csv(stem + '_eval_matched.csv')}
        return cls(scores, threshold, metrics)

    def score_slice(self, sample):
        positive, negative = np.array([(self.scores[p], self.scores[n]) for p, n in sample.pairs]).T
        ranks = np.sign(positive - negative).astype(int)
        pos_accept = positive >= self.threshold
        neg_reject = negative < self.threshold
        values = np.column_stack((
            ranks == 1, neg_reject, pos_accept, pos_accept & neg_reject,
            (pos_accept.astype(float) + neg_reject) / 2,
        ))
        published = self.metrics[sample.split, sample.kind]
        for i, key in [(0, 'paired_ranking_accuracy'), (1, 'negative_recall'),
                       (2, 'positive_recall'), (4, 'balanced_accuracy')]:
            assert np.isclose(values[:, i].mean(), float(published[key]))
        return values, ranks, pos_accept, neg_reject


def bootstrap(differences, blocks):
    counts = np.array([len(block) for block in blocks])
    totals = np.array([differences[block].sum(axis=0) for block in blocks])
    indices = np.random.default_rng(0).integers(len(blocks), size=(1000, len(blocks)))
    draws = totals[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None]
    return np.quantile(draws, [0.025, 0.975], axis=0)


def pct(value):
    return f'{100 * value:.1f}%'


def signed(value):
    return f'{100 * value:+.1f}' if abs(value) > 1e-12 else '0.0'


def markdown_table(lines, headers):
    lines.extend(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'])


def append_row(lines, items):
    lines.append('| ' + ' | '.join(map(str, items)) + ' |')


def section(lines, sample, baseline, adapted, label, metric_indices, show_decisions=False):
    base, base_rank, base_pos, base_neg = baseline.score_slice(sample)
    lines.extend(['', f'## {label}', '',
                  f'{len(sample.pairs)} 张图 / {len(sample.blocks)} 个重采样组。下表是百分点差和逐 seed 的配对 95% 区间。', ''])
    markdown_table(lines, ['对比'] + [METRICS[i] for i in metric_indices])
    for name, model in adapted:
        changed, *_ = model.score_slice(sample)
        delta = changed - base
        lo, hi = bootstrap(delta, sample.blocks)
        append_row(lines, [name] + [
            f'{signed(delta[:, i].mean())} [{signed(lo[i])}, {signed(hi[i])}]' for i in metric_indices
        ])
    if show_decisions:
        lines.extend(['', '所有模型在这 30 道题上都是 30/30 同图排序正确。下表是固定阈值下的题数。', ''])
        markdown_table(lines, ['模型', '两条都判对', '两条都放行', '两条都拦下'])
        for name, model in [('Zero-shot', baseline), *adapted]:
            _, rank, pos, neg = model.score_slice(sample)
            assert np.all(rank == 1)
            counts = [(pos & neg).sum(), (pos & ~neg).sum(), (~pos & neg).sum()]
            assert sum(counts) == len(sample.pairs)
            append_row(lines, [name, *counts])
    else:
        lines.extend(['', '同图排序转移计数。**错**包括平局，平局数另列。', ''])
        markdown_table(lines, ['模型', 'Zero-shot 正确', '适配后正确', '对→错', '错→对', '平局数 ZS→适配'])
        for name, model in adapted:
            _, rank, _, _ = model.score_slice(sample)
            counts = Counter(zip(base_rank == 1, rank == 1))
            assert (rank == 1).sum() - (base_rank == 1).sum() == counts[False, True] - counts[True, False]
            append_row(lines, [name, (base_rank == 1).sum(), (rank == 1).sum(),
                               counts[True, False], counts[False, True],
                               f'{(base_rank == 0).sum()}→{(rank == 0).sum()}'])


def main():
    parser = argparse.ArgumentParser(description='Recompute paired comparisons for the V3 presentation.')
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    repo = Repository(args.repo)
    home_blob = repo.blob(HOME + 'pairs.csv')
    ood_blob = repo.blob(OOD + 'eval_pairs.csv')
    home, ood = repo.rows(home_blob), repo.rows(ood_blob)
    home_ids = {r['pair_id'] for r in home if r['split'] == 'test'}
    ood_ids = {r['pair_id'] for r in ood}
    assert (len(home_ids), len(ood_ids)) == (686, 568)
    provenance = {r['pair_id']: r['exchange_id'] for r in repo.csv(HOME + 'n3_provenance.csv')}

    def models(suffix, blob, ids, include_full):
        baseline = Model.load(repo, 'clip_zero_shot_v3_' + suffix, blob, ids)
        adapted = [
            (f'LoRA seed {seed}', Model.load(repo, f'clip_lora_v3_r16_both_seed{seed}_{suffix}', blob, ids))
            for seed in range(3)
        ]
        if include_full:
            adapted.extend(
                (f'全量 seed {seed}', Model.load(repo, f'clip_full_v3_both_seed{seed}_{suffix}', blob, ids))
                for seed in range(3)
            )
        return baseline, adapted

    baseline_id, adapted_id = models('id', home_blob, home_ids, False)
    baseline_ood, adapted_ood = models('ood', ood_blob, ood_ids, True)
    lines = [
        '# V3 方案 D 配对分析', '',
        '## 可以直接用在 PPT 的发现', '',
        '- **家居 N3。** Zero-shot 与三个 LoRA seed 均为 30/30 同图排序正确。两条都判对从 14/30 到 28、28、29/30。LoRA 主要减少两条都放行的情况。一个 seed 新误拒了 1 条正确标题。',
        '- **家居 N2。** 三个 LoRA seed 的同图排序都提高约 6 个百分点。错标题检出增加约 24–26 个百分点，对应的正确标题通过也上升。两个问题可以同时改善。',
        '- **灯具和鞋类 N1。** 全量微调的同图排序下降约 13–24 个百分点，逐 seed 配对区间均低于零。LoRA 的点估计也下降，但幅度更小。灯具的三个 LoRA 区间都跨零。鞋类 LoRA 三个区间中一个低于零，另外两个上界为零。',
        '', '## 口径', '',
        f'- 输入来自远端 main 的固定提交 [{COMMIT[:7]}](https://github.com/kkkira-1212/cse6740/commit/{COMMIT})。逐题分数、阈值采用原报告，使用各模型各 seed 的 ID 验证冻结阈值。判断匹配采用 score ≥ threshold。',
        '- 每个 seed 与同一个 deterministic zero-shot 对比。每次对两模型抽同一批组。N1/N2 按图片锚点组重采样，N3 按完整双向交换组重采样。1,000 次有放回抽样，随机种子 0，报告百分位区间。各区间针对当前模型与测试题的差值。',
        '- 这是已看过测试结果后的配对分析。未对多重比较作校正。家居 N3 只覆盖 15 组。两模型在这里都排满分，重采样无法提供对其他商品颜色题的保证。',
        '- 运行时核对分数与题表的 SHA-256、测试 ID 覆盖，以及与仓库 matched 指标的一致性。',
    ]
    section(lines, Slice.build(home, provenance, 'test', 'N3'), baseline_id, adapted_id,
            '家居 N3 · 颜色错配', (0, 1, 2, 3), show_decisions=True)
    section(lines, Slice.build(home, provenance, 'test', 'N2'), baseline_id, adapted_id,
            '家居 N2 · 同类换商品', (0, 1, 2, 4))
    for split, label in [('ood_near', '灯具 N1 · 跨品类'), ('ood_far', '鞋类 N1 · 跨品类')]:
        section(lines, Slice.build(ood, {}, split, 'N1'), baseline_ood, adapted_ood, label, (0, 1, 2))
    args.output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
