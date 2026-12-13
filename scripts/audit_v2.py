"""Reconcile the overlay against v1 and screen all held-out frames for re-encoded or cropped copies."""
import cv2,numpy as np
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,os
cv2.setNumThreads(1)
root=Path(__file__).resolve().parents[1]
out=root/'outputs/upgrade_v2'
v=root/'data/full_v2'
old=root/'data/full_v1'
summary=json.load(open(v/'summary.json'))
patch=json.load(open(v/'patch.json'))
manifest=list(map(json.loads,open(old/'split_manifest.jsonl')))
train={Path(r['source_image']).name for r in manifest if r['split']=='train'}
assert all(f in train for g in json.load(open(v/'tile_parents.json')) for f in g)
counts=Counter(a['file'] for a in patch['edits'])
current=set(Path(p) for p in (v/'train.txt').read_text().splitlines())
assert len(current)==summary['train_images']
files={p.resolve() for p in current}
reserved=[p for split in ('val','test') for p in (old/'images'/split).iterdir() if p.is_file()]
assert len(reserved)==4875 and all(p.resolve() not in files for p in reserved)
gt=json.load(open(v/'annotations/instances_train.json'))
lab={r['id']:[] for r in gt['images']}
for a in gt['annotations']:lab[a['image_id']].append(a)
n=0
for r in gt['images']:
 f=r['file_name']
 p=v/'images/train'/f
 assert p in current
 W,H=r['width'],r['height']
 txt=(v/'labels/train'/Path(f).with_suffix('.txt')).read_text().splitlines()
 if p.is_symlink():
  assert f in train and p.resolve()==(old/'images/train'/f).resolve()
  orig=(old/'labels/train'/Path(f).with_suffix('.txt')).read_text().splitlines()
  assert len(orig)+counts[f]==len(txt)
  def values(lines):
   return sorted(tuple(map(float,s.split())) for s in lines)
  for row in values(orig):
   assert any(max(abs(x-y) for x,y in zip(row,t))<0.00001 for t in values(txt)),f
 assert len(txt)==len(lab[r['id']])
 for line,a in zip(txt,lab[r['id']]):
  k,x,y,w,h=map(float,line.split())
  assert a['category_id']==k and max(abs(i-j) for i,j in zip(a['bbox'],[(x-w/2)*W,(y-h/2)*H,w*W,h*H]))<.01
  n+=1
print('validated',n,len(current),flush=True)
Ext=sorted((v/'images/train').glob('ext_v2_*'))
def features(f):
 im=cv2.imread(str(f),cv2.IMREAD_REDUCED_GRAYSCALE_2 if f.stat().st_size>150000 else cv2.IMREAD_GRAYSCALE)
 assert im is not None
 h,w=im.shape[:2]
 s=448/max(h,w)
 g=cv2.resize(im,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
 key,d=cv2.SIFT_create(nfeatures=240).detectAndCompute(g,None)
 if d is None:return np.zeros((0,2)),np.zeros((0,128),dtype=np.float32)
 return np.float32([k.pt for k in key]),d
ref=[features(f) for f in Ext]
all_desc=np.vstack([x[1] for x in ref])
idx=np.array([(i,j) for i,(_,d) in enumerate(ref) for j in range(len(d))])
def batch(paths):
 matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=40))
 matcher.add([all_desc])
 matcher.train()
 hits=[]
 for f in paths:
  xy,d=features(f)
  if len(d)<10:continue
  good={}
  for a,b in matcher.knnMatch(d,k=2):
   if a.distance<.75*b.distance:
    i,j=idx[a.trainIdx]
    good.setdefault(i,[]).append((a.queryIdx,j))
  for i,m in good.items():
   if len(m)<9:continue
   a,b=np.array(m).T
   H,inlier=cv2.findHomography(xy[a],ref[i][0][b],cv2.RANSAC,4)
   if H is not None and inlier.sum()>=9 and len(set(b[inlier[:,0].astype(bool)]))>=9:
    hits.append(dict(external=Ext[i].name,match_hash=hashlib.sha256(f.read_bytes()).hexdigest(),n=int(inlier.sum())))
 return hits
with ThreadPoolExecutor(3) as ex: hits=sum(ex.map(batch,[reserved[i::3] for i in range(3)]),[])
report=dict(checked_boxes=n,images=len(current),reserved=len(reserved),external=len(Ext),sift_candidates=hits)
(out/'audit.json').write_text(json.dumps(report,indent=2))
print(report,flush=True)

