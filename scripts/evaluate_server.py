"""Evaluate a trained checkpoint on the immutable grouped val or final test split."""
import argparse
import json
from pathlib import Path
from smoke_train import ROOT
from evaluate_smoke import evaluate

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--weights",required=True,type=Path)
p.add_argument("--split",choices=("val","test"),default="val")
p.add_argument("--device",default="0")
p.add_argument("--imgsz",default=640,type=int)
p.add_argument("--batch",default=8,type=int)
p.add_argument("--output",type=Path,default=ROOT/"outputs"/"standalone_eval")
a=p.parse_args()
data=ROOT/"data"/"full_v1"
ann=data/"annotations"/f"instances_{a.split}.json"
if not a.weights.is_file(): p.error("Weights not found.")
evaluate(a.weights, json.loads(ann.read_text(encoding="utf-8")), a.device, a.imgsz,a.batch,
         images_dir=data/"images"/a.split,annotations_path=ann,output_dir=a.output,prefix=a.split,
         caution="Grouped held-out split; test must only be used for final model evaluation.")
