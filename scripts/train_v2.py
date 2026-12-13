"""Paired 3-epoch check, longer 11m fine-tune, group-held-out COCO evaluation."""
from pathlib import Path
import os,json,time,shutil,traceback,sys
from collections import Counter
from train_balanced_pilot import DATA,ROOT,NAMES,save_json
from evaluate_pilot import operating_point
from evaluate_smoke import evaluate
O=ROOT/'outputs/upgrade_v2'
V=ROOT/'data/full_v2'
P=ROOT/'runs/upgrade_v2'
BASE=ROOT/'outputs/yolo11m_960_b8'
os.environ.update(YOLO_CONFIG_DIR=str(BASE/'yolo'),MPLCONFIGDIR=str(O/'mpl'),WANDB_MODE='disabled',YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
import torch
from ultralytics import YOLO,settings
settings.update({'sync':False,'wandb':False})
read=lambda p:json.loads(p.read_text())
data=read(V/'summary.json')
def phase(name):
 save_json(O/'phase.json',dict(phase=name,time=time.time(),pid=os.getpid()))
 print('PHASE',name,flush=True)
def training(stage,start,epochs,batch,lr,pilot):
 status=O/(stage+'.json')
 if status.exists() and read(status).get('complete'):return read(status)['rows']
 phase(stage)
 resume=status.exists()
 s=read(status) if resume else dict(start=str(start),batch=batch,epochs=epochs,rows=[])
 assert not (P/stage).exists() or resume
 checkpoint=P/stage/'weights/last.pt'
 model=YOLO(str(checkpoint if resume else start))
 def check(t):
  ds=t.train_loader.dataset
  counts=Counter(int(k) for lb in ds.labels for k in lb['cls'].reshape(-1))
  assert len(ds)==data['per_epoch'] and len(set(ds.im_files))==data['train_images']
  assert {str(k):v for k,v in counts.items()}==data['weighted_counts'],counts
  assert len(t.test_loader.dataset)==2433 and all('/full_v2/labels/train/' in f for f in ds.label_files)
  assert t.batch_size==batch
  print('INPUT_OK',len(ds),counts,flush=True)
 def record(t):
  m=t.validator.metrics.box
  assert list(map(int,m.ap_class_index))==list(range(7))
  e=t.epoch+1
  dest=O/f'{stage}_{e:02d}.pt'
  tmp=dest.with_suffix('.part')
  shutil.copyfile(t.last,tmp)
  tmp.replace(dest)
  row=dict(epoch=e,map50=float(m.map50),ap50=list(map(float,m.ap50)),map50_95=float(m.map),weight=str(dest),time=time.time(),peak_gib=torch.cuda.max_memory_allocated()/2**30)
  s['rows']=[r for r in s['rows'] if r['epoch']<e]+[row]
  best=max(s['rows'],key=lambda r:(r['map50'],min(r['ap50'])))
  if not pilot and e>=12 and e-best['epoch']>=7:t.stop=True
  save_json(status,s)
  print('EPOCH_DONE',stage,json.dumps(row),flush=True)
 model.add_callback('on_train_start',check)
 model.add_callback('on_model_save',record)
 if resume:model.train(resume=True)
 else:
  model.train(data=str(V/'data.yaml'),device=0,project=str(P),name=stage,imgsz=960,epochs=epochs,
    batch=batch,workers=8,amp=True,seed=42,optimizer='AdamW',lr0=lr,lrf=.2 if pilot else .06,
    warmup_epochs=.5 if pilot else 1.,warmup_bias_lr=0.,mosaic=.20 if pilot else .3,
    close_mosaic=1 if pilot else 4,scale=.25 if pilot else .35,cos_lr=not pilot,
    cache=False,patience=0,plots=False,save=True,verbose=False)
 assert len(s['rows'])>=(3 if pilot else 12)
 s.update(complete=True)
 save_json(status,s)
 return s['rows']
def assess(file,key,split='val'):
 dest=O/key
 if (dest/'report.json').exists():
  saved=read(dest/'report.json')
  assert Path(saved['weights']).resolve()==file.resolve()
  return saved
 phase('COCO_'+key)
 ann=DATA/f'annotations/instances_{split}.json'
 c=read(ann)
 assert len(c['images'])==dict(val=2433,test=2442)[split]
 r=evaluate(file,c,'0',960,8,images_dir=DATA/'images'/split,annotations_path=ann,output_dir=dest,prefix=split,caution='Grouped '+split+' split.')
 operating_point(c,read(dest/f'{split}_predictions.json'),r)
 save_json(dest/'report.json',r)
 print('COCO_DONE',key,r['map50'],r['floor'],flush=True)
 return r
def run():
 assert torch.cuda.is_available()
 pilot=training('matched',ROOT/'weights/yolo11m.pt',3,8,.001,True)
 import gc
 gc.collect()
 torch.cuda.empty_cache()
 scores={f'matched_{r["epoch"]:02d}':assess(Path(r['weight']),f'matched_{r["epoch"]:02d}') for r in pilot}
 v1=max(read(BASE/'comparison.json'),key=lambda a:(a['map50'],a['floor']))
 scores['v1']=v1
 best=lambda:max(scores,key=lambda k:(scores[k]['map50'],scores[k]['floor']))
 save_json(O/'matched_eval.json',scores)
 first=best()
 start=BASE/'best_map50.pt' if first=='v1' else Path(scores[first]['weights'])
 rows=training('formal',start,21,16,.00035,False)
 gc.collect()
 torch.cuda.empty_cache()
 top=sorted(rows,key=lambda r:(r['map50'],min(r['ap50'])),reverse=True)[:4]
 for r in top:
  key=f'formal_{r["epoch"]:02d}'
  scores[key]=assess(Path(r['weight']),key)
 chosen=best()
 save_json(O/'comparison.json',dict(selected=chosen,scores=scores))
 src=BASE/'best_map50.pt' if chosen=='v1' else Path(scores[chosen]['weights'])
 dst=O/'best_map50.pt'
 shutil.copyfile(src,O/'chosen.tmp')
 (O/'chosen.tmp').replace(dst)
 phase('selected_'+chosen)
 test=assess(dst,'final_test','test')
 save_json(O/'result.json',dict(selected=chosen,val=scores[chosen],test=test))
 phase('completed')
if __name__=='__main__':
 try:run()
 except BaseException:
  traceback.print_exc()
  phase('failed')
  raise

