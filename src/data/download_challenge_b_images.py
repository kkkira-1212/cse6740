"""Fetch only manifest-listed public ABO images and verify their frozen hashes."""
import argparse,csv,hashlib,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,default=ROOT/'data/reviews/challenge-b-20261203/image_manifest.csv');p.add_argument('--image-root',type=Path,default=ROOT/'data/challenge-b-20261203/images');p.add_argument('--workers',type=int,default=8);a=p.parse_args()
 with a.manifest.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 def one(r):
  rel=Path(r['image_path'])
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe image path')
  expected='https://amazon-berkeley-objects.s3.amazonaws.com/images/'+r['image_path']
  if r['url']!=expected:raise ValueError('Unexpected image URL')
  dest=a.image_root/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():data=dest.read_bytes()
  else:
   with urllib.request.urlopen(expected,timeout=45) as response:data=response.read()
  if hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError('Image hash mismatch: '+r['image_path'])
  if not dest.exists():dest.write_bytes(data)
  return r['image_path']
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  count=sum(1 for _ in pool.map(one,rows))
 print('Verified',count,'images')
if __name__=='__main__':main()
