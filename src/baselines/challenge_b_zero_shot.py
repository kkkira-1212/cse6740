"""Replay frozen V3 validation and score the reviewed 2026-12-03 B subset."""
import argparse,csv,gc,hashlib,json,os,sys,time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/baselines'))
from zero_shot_baselines import score_dual,score_itm

def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,rows,scores):
 if set(scores)!={r['pair_id'] for r in rows}:raise ValueError('Incomplete score IDs')
 with path.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['pair_id','score']);w.writerows((r['pair_id'],f'{scores[r["pair_id"]]:.8f}') for r in rows)
def save_run_freeze(output_dir, freeze_bytes):
    destination = output_dir / "run_freeze.json"
    # Publish complete bytes without replacing a freeze from another model run.
    with TemporaryDirectory(dir=output_dir) as directory:
        staged = Path(directory) / destination.name
        staged.write_bytes(freeze_bytes)
        try:
            os.link(staged, destination)
        except FileExistsError:
            if destination.read_bytes() != freeze_bytes:
                raise ValueError(f"Run freeze differs from {destination}") from None


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['all','clip_b32','siglip_b16','blip_itm_b','align_b'],default='all');p.add_argument('--image-root',type=Path,default=ROOT/'data/challenge-b-20261203/images');p.add_argument('--val-image-root',type=Path,default=ROOT/'data/releases/abo-home-v2-20261103/images');p.add_argument('--output-dir',type=Path,default=ROOT/'scores/challenge_b_20261203_rerun');p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto');p.add_argument('--cache-dir',default=None);a=p.parse_args()
 import torch
 from transformers import AutoModel,AutoProcessor,BlipForImageTextRetrieval
 os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
 freeze_bytes=(ROOT/'scores/challenge_b_20261203/run_freeze.json').read_bytes()
 freeze=json.loads(freeze_bytes);pairs_path=ROOT/'data/reviews/challenge-b-20261203/pairs.csv'
 if hashlib.sha256(pairs_path.read_bytes()).hexdigest()!=freeze['evaluation_pairs_sha256']:raise ValueError('Challenge pairs changed after freeze')
 challenge=read(pairs_path);val=[r for r in read(ROOT/'data/releases/abo-home-reciprocal-v3-candidate/pairs.csv') if r['split']=='val']
 if any(not (a.image_root/r['image_path']).is_file() for r in challenge) or any(not (a.val_image_root/r['image_path']).is_file() for r in val):raise FileNotFoundError('Missing challenge or original ID-val images')
 device=('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device
 a.output_dir.mkdir(parents=True,exist_ok=True)
 save_run_freeze(a.output_dir,freeze_bytes)
 torch.set_num_threads(4)
 for entry in freeze['models']:
  name=entry['name']
  if a.model not in ['all',name]:continue
  if (a.output_dir/(name+'.csv')).exists():raise FileExistsError('Use a fresh output directory')
  start=time.monotonic();ref_path=ROOT/'data/reviews/challenge-b-20261203/reference_val_scores'/Path(entry['reference_scores_path']).name
  if hashlib.sha256(ref_path.read_bytes()).hexdigest()!=entry['reference_scores_sha256']:raise ValueError('Original validation scores changed')
  cls=BlipForImageTextRetrieval if entry['family']=='itm' else AutoModel
  model=cls.from_pretrained(entry['hf_id'],revision=entry['revision'],cache_dir=a.cache_dir).to(device).eval();processor=AutoProcessor.from_pretrained(entry['hf_id'],revision=entry['revision'],cache_dir=a.cache_dir)
  spec=dict(family=entry['family'],loader='blip',text_kwargs={'padding':'max_length','max_length':64} if name in ['siglip_b16','align_b'] else {'max_length':77});scorer=score_itm if entry['family']=='itm' else score_dual
  vr=scorer(val,model,processor,spec,SimpleNamespace(image_root=a.val_image_root,batch_size=16),device);save(a.output_dir/(name+'_val_replay.csv'),val,vr)
  reference={r['pair_id']:float(r['score']) for r in read(ref_path)}
  if set(reference)!=set(vr):raise ValueError('Validation IDs differ')
  err=[abs(vr[k]-reference[k]) for k in reference];passed=max(err)<=entry['val_replay_tolerance']
  if not passed:raise ValueError(f'{name}: validation replay drift {max(err)}; do not present as original-threshold reproduction')
  scores=scorer(challenge,model,processor,spec,SimpleNamespace(image_root=a.image_root,batch_size=16),device);dest=a.output_dir/(name+'.csv');save(dest,challenge,scores)
  meta=dict(status='COMPLETE',model=name,hf_id=entry['hf_id'],revision=entry['revision'],threshold=entry['threshold'],validation_replay_max_abs_error=max(err),validation_replay_mean_abs_error=sum(err)/len(err),validation_replay_passed=passed,tolerance=entry['val_replay_tolerance'],torch=torch.__version__,transformers=__import__('transformers').__version__,device=device,pairs_sha256=freeze['evaluation_pairs_sha256'],scores_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),n_pairs=len(scores),elapsed_seconds=time.monotonic()-start)
  (a.output_dir/(name+'_run.json')).write_text(json.dumps(meta,indent=2));del model,processor;gc.collect()
  if device=='mps':torch.mps.empty_cache()
  print('Completed',name,flush=True)
if __name__=='__main__':main()
