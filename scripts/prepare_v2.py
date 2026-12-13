"""Prepare a separate train-only overlay for the existing full_v1 split."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json,zipfile,hashlib,os,random,cv2,numpy as np
R=Path(__file__).resolve().parents[1]
old=R/'data/full_v1'
out=R/'outputs/upgrade_v2'
new=R/'data/full_v2'
archive=out/'patch_v2.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='bc2ffa5181625e9e5c86b25a5e37071ee92e66a04a448108d8a5a7a65ffd7b5c'
z=zipfile.ZipFile(archive)
patch=json.loads(z.read('patch.json'))
for k in ['cross_split_group_conflicts','cross_split_known_keys_conflicts']:
 assert not json.load(open(old/'summary.json'))[k]
c=json.load(open(old/'annotations/instances_train.json'))
orig={Path(x['source_image']).name for x in map(json.loads,open(old/'split_manifest.jsonl')) if x['split']=='train' and (x['kind']=='original' or x['source_key']=='d40')}
rng=random.Random(42)
imgs={x['file_name']:x for x in c['images']}
ids={x['id']:x['file_name'] for x in c['images']}
assert set(patch['hold'])<=orig
labs=defaultdict(list)
def put(f,k,b):
 x,y,w,h=b
 W,H=imgs[f]['width'],imgs[f]['height']
 assert k in range(7) and min(w,h)>0 and min(x,y,W-x-w,H-y-h)>-.1,(f,k,b)
 labs[f].append((k,(x+w/2)/W,(y+h/2)/H,w/W,h/H))
for a in c['annotations']:put(ids[a['image_id']],a['category_id'],a['bbox'])
for f in patch['hold']:
 del imgs[f],labs[f]
for a in patch['edits']:
 assert a['file'] in orig
 put(a['file'],a['cls'],a['bbox'])
assert set(imgs)==set(labs)
new.mkdir()
images=new/'images/train'
labels=new/'labels/train'
for p in (images,labels,new/'annotations'):p.mkdir(parents=True)
for f in imgs:
 src=old/'images/train'/f
 assert src.is_file() and Path(f).name==f
 (images/f).symlink_to(src)
def extra(f,w,h,lines):
 assert f not in imgs and Path(f).name==f and lines
 imgs[f]=dict(id=max(ids)+len(imgs)-23154+1,file_name=f,width=w,height=h)
 labs[f].extend(lines)
for a in patch['add']:
 f=a['file']
 raw=z.read(f)
 assert hashlib.sha256(raw).hexdigest()==a['sha256']
 h,w=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),1).shape[:2]
 assert (w,h)==(a['width'],a['height'])
 x,y,b,t=a['bbox']
 extra(f,w,h,[(a['cls'],x+b/2,y+t/2,b,t)])
 (images/f).write_bytes(raw)
(new/'SOURCES.txt').write_bytes(z.read('SOURCES.txt'))
(new/'patch.json').write_bytes(z.read('patch.json'))
# Additional training views with full images fitted in each quadrant.
# No pasted objects, no cut labels, all four parents already in train.
pools=defaultdict(list)
for f in sorted(orig-set(patch['hold'])):
 w,h=imgs[f]['width'],imgs[f]['height']
 for k,x,y,b,t in labs[f]:
  if k in (1,2) and min(b*w,t*h)*480/max(w,h)>=7:
   pools[k].append(f)
for k in (1,2):
 pools[k]=sorted(set(pools[k]))
 rng.shuffle(pools[k])
print('eligible',[(k,len(v)) for k,v in pools.items()])
parents=pools[1][:1000]+pools[2][:420]
parents=sorted(set(parents))
rng.shuffle(parents)
groups=[parents[i:i+4] for i in range(0,len(parents)-3,4)]
cv2.setNumThreads(1)
def tile(pair):
 i,files=pair
 im=np.full((960,960,3),114,np.uint8)
 lines=[]
 for j,f in enumerate(files):
  a=cv2.imread(str(images/f))
  h,w=a.shape[:2]
  assert (w,h)==(imgs[f]['width'],imgs[f]['height'])
  s=480/max(w,h)
  b,t=round(w*s),round(h*s)
  l=(j%2)*480+(480-b)//2
  u=(j//2)*480+(480-t)//2
  im[u:u+t,l:l+b]=cv2.resize(a,(b,t),interpolation=cv2.INTER_AREA)
  for k,x,y,bw,bh in labs[f]:
   lines.append((k,(x*b+l)/960,(y*t+u)/960,bw*b/960,bh*t/960))
 f=f'v2_grid_{i:04d}.jpg'
 assert cv2.imwrite(str(images/f),im,[cv2.IMWRITE_JPEG_QUALITY,95])
 return f,lines
with ThreadPoolExecutor(8) as ex:
 for f,rows in ex.map(tile,enumerate(groups)):extra(f,960,960,rows)
(new/'tile_parents.json').write_text(json.dumps(groups,ensure_ascii=False))
rows=[]
files=[]
cnt=Counter()
for f,d in imgs.items():
 line=''
 for k,x,y,w,h in labs[f]:
  assert min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)>=-1e-5 and w>0 and h>0
  line+=f'{k} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n'
  W,H=d['width'],d['height']
  rows.append(dict(id=len(rows)+1,image_id=d['id'],category_id=k,bbox=[(x-w/2)*W,(y-h/2)*H,w*W,h*H],iscrowd=0,area=w*h*W*H))
 p=labels/Path(f).with_suffix('.txt')
 with p.open('x') as target:target.write(line)
 classes=set(o[0] for o in labs[f])
 rep=1
 if f in orig or f.startswith('ext_v2_'):
  if 2 in classes:rep=4
  elif 0 in classes:rep=3
  elif 1 in classes or 4 in classes:rep=2
 files.extend([str(images/f)]*rep)
 for k,*_ in labs[f]:cnt[k]+=rep
assert len(set(i['id'] for i in imgs.values()))==len(imgs)
(new/'train.txt').write_text(''.join(f+'\n' for f in files))
summary=dict(train_images=len(imgs),external=len(patch['add']),extra_boxes=len(patch['edits']),held=len(patch['hold']),tiles=len(groups),boxes=len(rows),unique_counts=dict(Counter(a['category_id'] for a in rows)),per_epoch=len(files),weighted_counts=dict(cnt))
(new/'summary.json').write_text(json.dumps(summary,indent=2))
(new/'annotations/instances_train.json').write_text(json.dumps(dict(images=list(imgs.values()),annotations=rows,categories=c['categories']),ensure_ascii=False))
cfg=dict(path=str(new),train='train.txt',val=str(old/'images/val'),names=[t['name'] for t in c['categories']])
(new/'data.yaml').write_text(json.dumps(cfg,ensure_ascii=False))
print(summary,flush=True)

