"""Summarize frozen-threshold scores; cluster bootstrap by the existing 96 product groups."""
import argparse,csv,json,hashlib,sys,subprocess
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from sklearn.metrics import roc_auc_score,precision_score
REPO=Path(__file__).resolve().parents[2]
DATA=REPO/'data/reviews/challenge-b-20261203'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results-dir',type=Path,default=REPO/'scores/challenge_b_20261203')
ROOT=parser.parse_args().results_dir
sys.path.insert(0,str(Path(__file__).resolve().parent))
import eval as ev

def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def metrics(rs,t):
 y=np.array([int(r['label']) for r in rs]);s=np.array([float(r['score']) for r in rs]);pred=s>=t;pos=s[y==1];neg=s[y==0]
 by=defaultdict(dict)
 for r in rs:by[r['anchor_item_id']][int(r['label'])]=float(r['score'])
 return dict(accuracy=float(np.mean(pred==y)),auc=float(roc_auc_score(y,s)),precision=float(precision_score(y,pred,zero_division=0)),positive_recall=float(np.mean(pos>=t)),negative_recall=float(np.mean(neg<t)),paired_ranking_accuracy=float(np.mean([z[1]>z[0] for z in by.values()])),paired_ranking_ties=sum(z[1]==z[0] for z in by.values()))
def bootstrap(rs,t):
 groups=defaultdict(list)
 for r in rs:groups[r['anchor_group_id']].append(r)
 keys=sorted(groups);rng=np.random.default_rng(0);samples=defaultdict(list)
 for _ in range(1000):
  sample=[r for i in rng.choice(len(keys),size=len(keys),replace=True) for r in groups[keys[int(i)]]]
  # Ranking must preserve bootstrap multiplicity. Compute each repeated cluster separately.
  m=metrics(sample,t)
  posmap={r['anchor_item_id']:float(r['score']) for r in sample if int(r['label'])==1}
  m['paired_ranking_accuracy']=float(np.mean([posmap[r['anchor_item_id']]>float(r['score']) for r in sample if int(r['label'])==0]))
  for k,v in m.items():
   if k!='paired_ranking_ties':samples[k].append(v)
 return {k:dict(low=float(np.percentile(v,2.5)),high=float(np.percentile(v,97.5))) for k,v in samples.items()}
def main():
 freeze=json.loads((ROOT/'run_freeze.json').read_text());pairs=read(DATA/'pairs.csv');assert hashlib.sha256((DATA/'pairs.csv').read_bytes()).hexdigest()==freeze['evaluation_pairs_sha256'];allresults=[];errors=[]
 for model in freeze['models']:
  name=model['name'];meta_path=ROOT/f'{name}_run.json'
  if not meta_path.exists():continue
  meta=json.loads(meta_path.read_text())
  if meta['status']!='COMPLETE':continue
  scores={r['pair_id']:float(r['score']) for r in read(ROOT/f'{name}.csv')};assert set(scores)=={r['pair_id'] for r in pairs}
  rs=[dict(r,score=scores[r['pair_id']]) for r in pairs]
  subprocess.run([sys.executable,str(REPO/'src/eval/eval.py'),'--pairs-csv',str(DATA/'pairs.csv'),'--scores-csv',str(ROOT/f'{name}.csv'),'--test-splits','challenge_B','--fixed-threshold',str(model['threshold']),'--matched-type-metrics','--bootstrap','1000','--seed','0'],check=True,stdout=subprocess.DEVNULL)
  for scope in ['overall','B_binding_swap','B_same_type_real_title']:
   anchors={r['anchor_item_id'] for r in rs if r['neg_type']==scope}
   subset=rs if scope=='overall' else [r for r in rs if r['anchor_item_id'] in anchors]
   m=metrics(subset,model['threshold']);ci=bootstrap(subset,model['threshold']);allresults.append(dict(model=name,scope=scope,n_pairs=len(subset),n_anchors=len({r['anchor_item_id'] for r in subset}),n_groups=len({r['anchor_group_id'] for r in subset}),threshold=model['threshold'],validation_replay_passed=meta['validation_replay_passed'],metrics=m,ci=ci))
  for r in rs:
   pred=int(r['score']>=model['threshold'])
   if pred!=int(r['label']):errors.append(dict(model=name,pair_id=r['pair_id'],candidate_id=r['candidate_id'],anchor_item_id=r['anchor_item_id'],error_type='false_accept' if pred else 'false_reject',true_label=r['label'],score=r['score'],threshold=model['threshold'],text=r['text'],image_path=r['image_path']))
 with (ROOT/'metrics_summary.csv').open('w',newline='') as f:
  flat=[dict(model=r['model'],scope=r['scope'],n_pairs=r['n_pairs'],n_anchors=r['n_anchors'],n_groups=r['n_groups'],threshold=r['threshold'],validation_replay_passed=r['validation_replay_passed'],**r['metrics'],**{k+'_ci_'+s:v[s] for k,v in r['ci'].items() for s in ['low','high']}) for r in allresults];w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 if errors:
  with (ROOT/'error_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(errors[0]));w.writeheader();w.writerows(errors)
 (ROOT/'results.json').write_text(json.dumps(allresults,indent=2))
 def fmt(v):return f'{v*100:.1f}%'
 lines=['# 数据 B：四个零样本模型初步评估','','固定审核后的194条图文对：97个anchor、96个启发式商品组。组合归属31个，同类真实标题错配66个。未在挑战集选择阈值或改动样本。','', '| 模型 | Accuracy | ROC-AUC | Precision | 正例 recall | 负例 recall | 同图 ranking |','|---|---:|---:|---:|---:|---:|---:|']
 for r in allresults:
  if r['scope']=='overall':
   m=r['metrics'];lines.append(f'| {r["model"]} | {fmt(m["accuracy"])} | {m["auc"]:.4f} | {fmt(m["precision"])} | {fmt(m["positive_recall"])} | {fmt(m["negative_recall"])} | {fmt(m["paired_ranking_accuracy"])} |')
 lines+=['','## 分错误类型','','| 模型 | 类型 | 商品/组 | Accuracy | AUC | 正例 recall | 负例 recall | Ranking |','|---|---|---:|---:|---:|---:|---:|---:|']
 for r in allresults:
  if r['scope']!='overall':
   m=r['metrics'];lines.append(f'| {r["model"]} | {r["scope"]} | {r["n_anchors"]}/{r["n_groups"]} | {fmt(m["accuracy"])} | {m["auc"]:.4f} | {fmt(m["positive_recall"])} | {fmt(m["negative_recall"])} | {fmt(m["paired_ranking_accuracy"])} |')
 lines+=['','## 原 ID-val 回放','','| 模型 | 固定阈值 | 与原分数最大绝对差 | 通过5e-5容差 |','|---|---:|---:|---|']
 for x in freeze['models']:
  mp=ROOT/f'{x["name"]}_run.json'
  if mp.exists():
   m=json.loads(mp.read_text())
   if m['status']=='COMPLETE':lines.append(f'| {x["name"]} | {x["threshold"]:.8f} | {m["validation_replay_max_abs_error"]:.8g} | {m["validation_replay_passed"]} |')
 lines+=['','## 解释与范围','','- 置信区间见metrics_summary.csv/results.json，固定seed=0，按商品组整组抽样1000次，正负对一起保留。同图ranking为严格大于，平局算失败。','- Precision以匹配为正类，基于本挑战集1:1正负比例，不代表真实业务precision。','- 三个非CLIP模型原metadata未锁revision。本轮在看挑战结果前锁定公开revision并回放原ID-val；通过容差支持分数行为复现，不是旧权重字节完全一致的证明。','- 若回放未通过，该模型固定阈值结果只能视为探索性、不能称原模型严格复现；AUC/ranking仍属于本轮明确版本的结果。','- 本轮环境版本与原环境有差异，详见各模型run.json及requirements.txt。','- 数据由Sean一人审核并本人复核；独立交叉审核未完成。额外子类引入类别变化，不能将与旧benchmark的分数差全部归因于难度。','- 用户将本轮范围明确限定为四个zero-shot模型；未运行微调模型，不能据本轮判断微调收益。','- 所有错误案例均保留在error_cases.csv。本轮不根据模型错误改标签或删样本。']
 (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print('\n'.join(lines[:12]),flush=True)
if __name__=='__main__':main()
