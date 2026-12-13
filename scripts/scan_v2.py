import os,json,cv2,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
os.environ.update(YOLO_CONFIG_DIR=str(Path('outputs/yolo11m_960_b8/yolo').resolve()),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
from ultralytics import YOLO
from evaluate_pilot import iou
cv2.setNumThreads(1)
data=Path('data/full_v1')
dest=Path('outputs/upgrade_v2')
models=[YOLO('outputs/'+d+'/best_map50.pt') for d in ('yolo11m_960_b8','balanced_4090_b8')]
c=json.load(open(data/'annotations/instances_train.json'))
gt=defaultdict(list)
for a in c['annotations']:gt[a['image_id']].append(a['bbox'])
orig={Path(x['source_image']).name for x in map(json.loads,open(data/'split_manifest.jsonl')) if x['split']=='train' and (x['kind']=='original' or x['source_key']=='d40')}
ims=[x for x in c['images'] if x['file_name'] in orig]
def load(x):
 a=cv2.imread(str(data/'images/train'/x['file_name']))
 h,w=a.shape[:2]
 assert (w,h)==(x['width'],x['height'])
 s=960/max(w,h)
 b=cv2.resize(a,(round(w*s),round(h*s)))
 return cv2.copyMakeBorder(b,0,960-b.shape[0],0,960-b.shape[1],cv2.BORDER_CONSTANT,value=(114,114,114))
def convert(r,x):
 rows=[]
 for x1,y1,x2,y2,p,k in r.boxes.data.cpu().tolist():
  s=max(x['width'],x['height'])/960
  box=[x1*s,y1*s,min(x2*s,x['width'])-x1*s,min(y2*s,x['height'])-y1*s]
  if min(box[2:])>6 and all(iou(box,b)<.12 for b in gt[x['id']]):rows.append((box,p,int(k)))
 return rows
with ThreadPoolExecutor(8) as ex,open(dest/'candidates.jsonl','w') as f:
 for offset in range(0,len(ims),192):
  sub=ims[offset:offset+192]
  it=ex.map(load,sub)
  for j in range(0,len(sub),16):
   part=sub[j:j+16]
   batch=[next(it) for _ in part]
   a,b=[m.predict(batch,device=0,imgsz=size,half=True,verbose=False,conf=.22,max_det=20) for m,size in zip(models,[960,640])]
   for x,r1,r2 in zip(part,a,b):
    for box,p,k in convert(r1,x):
     for box2,q,l in convert(r2,x):
      ov=iou(box,box2)
      if ov>.65 and k==l:
       print(json.dumps(dict(file=x['file_name'],bbox=[round((u+v)/2,2) for u,v in zip(box,box2)],score=round(min(p,q),4),cls=k,iou=round(ov,4)),ensure_ascii=False),file=f)
       break
  f.flush()
  print(offset+len(sub),len(ims),flush=True)

