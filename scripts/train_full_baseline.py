"""Train the complete grouped dataset, select by validation mAP50 and report COCO metrics."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from smoke_train import ROOT, NAMES, SEED
from evaluate_smoke import evaluate

DATA = ROOT / "data" / "full_v1"
OUT = ROOT / "outputs" / "full_baseline"
STATUS = OUT / "training_status.json"


def write_status(status):
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATUS)


def report_baseline(status, summary, metrics):
    lines = [
        "# 全量数据 YOLO11 baseline 实测简报",
        "",
        f"- 模型：{Path(status['model']).name}；输入 {status['imgsz']}×{status['imgsz']}；batch={status['batch']}；设备 {status['device']}。",
        f"- 数据划分：训练 {summary['split_counts']['train']['images']:,} 张、验证 {summary['split_counts']['val']['images']:,} 张、保留测试 {summary['split_counts']['test']['images']:,} 张。",
        f"- 实际完成 {status['completed_epochs']} 轮；最佳验证 mAP50 模型所在轮次：{status['best_epoch']}。",
        f"- 训练总耗时（含验证）：{status['train_elapsed_seconds']/3600:.2f} 小时。",
        f"- 验证集 COCO **mAP50：{metrics['map50']:.2%}**；mAP50:95：{metrics['map50_95']:.2%}。",
        "",
        "| 类别 | 验证框 | AP50 | AP50:95 | 达到 80% |",
        "|---|---:|---:|---:|---|",
    ]
    for c in metrics["classes"]:
        a50, a95 = c["ap50"], c["ap50_95"]
        lines.append(f"| {c['class_name']} | {c['test_boxes']} | {a50:.2%} | {a95:.2%} | {'是' if a50>=.8 else '否'} |")
    lines += [
        "",
        f"- 逐类 AP50 达标数：{sum(c['ap50']>=.8 for c in metrics['classes'])}/7。",
        f"- 权重：`{status['best_weights']}`。",
        "- 评测采用固定分组验证集、COCO 101 点 AP；测试集保留给最终模型，不用于选择结构。",
        "- 所有已知哈希、血缘及近重复组均无跨分区冲突；未知物理井盖关联仍可能存在。",
        "- 未达到 80% 的类别应优先进行误检、漏检、尺度和类别混淆分析，再决定是否调整模型结构。",
    ]
    (OUT / "baseline_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    global OUT, STATUS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="0",help="CUDA index (e.g. 0), mps or cpu")
    p.add_argument("--model",type=Path,default=ROOT/"weights"/"yolo11n.pt")
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--patience",type=int,default=20)
    p.add_argument("--resume",type=Path)
    p.add_argument("--run-name",default=None,help="Unique run name for result isolation")
    p.add_argument("--previous-status",type=Path,help="Optional status from a migrated interrupted run")
    p.add_argument("--previous-best",type=Path,help="Optional best checkpoint from the previous run")
    p.add_argument("--check-only",action="store_true")
    args=p.parse_args()
    if min(args.epochs,args.imgsz,args.batch) <= 0:
        p.error("epochs, imgsz, batch must be positive")
    run_name=args.run_name or f"{args.model.stem}_{args.imgsz}_{args.device}".replace(":","_")
    if not run_name or Path(run_name).name != run_name or run_name in (".",".."):
        p.error("--run-name must be a single directory name")
    OUT=OUT/run_name
    STATUS=OUT/"training_status.json"
    OUT.mkdir(parents=True,exist_ok=True)
    summary=json.loads((DATA/"summary.json").read_text(encoding="utf-8"))
    config=DATA/"data.yaml"
    if any(summary[k] for k in ("cross_split_group_conflicts","cross_split_known_keys_conflicts")):
        raise RuntimeError("Refusing to train using a split with known leakage.")
    model_path=(args.resume or args.model).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
    os.environ.setdefault("YOLO_CONFIG_DIR",str(OUT/"ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR",str(OUT/"matplotlib"))
    os.environ.setdefault("WANDB_MODE","disabled")
    import torch
    from ultralytics import YOLO,settings
    settings.update({"sync":False})
    print("Torch",torch.__version__,"MPS",torch.backends.mps.is_available(),"CUDA",torch.cuda.is_available(),flush=True)
    if args.device=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process; run from the normal Mac Terminal.")
    if args.device not in {"cpu","mps"} and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select a CUDA-enabled PyTorch server environment.")
    print("Data",json.dumps(summary["split_counts"],ensure_ascii=False),flush=True)
    if args.check_only:
        print("Full data and local pretrained weight preflight passed.",flush=True)
        return

    previous={}
    if STATUS.is_file():
        previous=json.loads(STATUS.read_text(encoding="utf-8"))
        if previous.get("state")=="running" and previous.get("pid"):
            try:
                os.kill(int(previous["pid"]),0)
            except ProcessLookupError:
                pass
            except PermissionError:
                raise RuntimeError("Another training process may still be running.")
            else:
                raise RuntimeError("Another full baseline process is already running.")
        if not args.resume:
            raise RuntimeError("Run name already used. Choose a new RUN_NAME to preserve prior results.")
    resume_status=previous if args.resume else {}
    if args.resume and args.previous_status:
        resume_status=json.loads(args.previous_status.read_text(encoding="utf-8"))
    status={
        "state":"running","pid":os.getpid(),"model":str(args.model.resolve()),"device":args.device,
        "imgsz":args.imgsz,"batch":args.batch,"requested_epochs":args.epochs,
        "started_at":time.strftime("%Y-%m-%d %H:%M:%S"),
        "completed_epochs":int(resume_status.get("completed_epochs",0)),
        "best_epoch":int(resume_status.get("best_epoch",0)),
        "best_val_map50":float(resume_status.get("best_val_map50",-1)),
        "train_images":summary["split_counts"]["train"]["images"],
        "validation_images":summary["split_counts"]["val"]["images"],
        "test_images_held_out":summary["split_counts"]["test"]["images"],
        "elapsed_previous_seconds":float(resume_status.get("train_elapsed_seconds",0)),
    }
    start=time.monotonic()
    epoch_start=[None]; batches=[0]; train_durations=[]; memory_peak=[0]
    write_status(status)
    model=YOLO(str(model_path))

    def on_start(trainer):
        status["run_dir"]=str(Path(trainer.save_dir).resolve())
        status["last_weights"]=str(Path(trainer.last).resolve())
        status["batch"]=int(trainer.batch_size)
        status["imgsz"]=int(trainer.args.imgsz)
        status["requested_epochs"]=int(trainer.epochs)
        if args.resume and status.get("best_weights"):
            old=Path(status["best_weights"])
            target=Path(trainer.wdir)/"best_map50.pt"
            if old.is_file() and old.resolve()!=target.resolve():
                shutil.copyfile(old,target)
                status["best_weights"]=str(target.resolve())
        write_status(status)

    def on_epoch_start(trainer):
        if args.device=="mps": torch.mps.synchronize()
        epoch_start[0]=time.monotonic(); batches[0]=0
        status["current_epoch"]=int(trainer.epoch+1)
        status["batch"]=int(trainer.batch_size)
        status["batches_done"]=0
        status["batches_total"]=len(trainer.train_loader)
        write_status(status)

    def on_batch_end(trainer):
        batches[0]+=1
        if batches[0]%100!=0:
            return
        if args.device=="mps":
            memory_peak[0]=max(memory_peak[0],torch.mps.driver_allocated_memory())
            status["sampled_mps_peak_bytes"]=memory_peak[0]
        elif args.device!="cpu":
            status["sampled_cuda_peak_bytes"]=torch.cuda.max_memory_allocated(trainer.device)
        dt=time.monotonic()-epoch_start[0]
        status["batches_done"]=batches[0]
        status["epoch_elapsed_seconds"]=round(dt,2)
        status["observed_train_images_per_second"]=round(batches[0]*trainer.batch_size/max(dt,.001),2)
        status["estimated_current_epoch_seconds"]=round(dt*len(trainer.train_loader)/batches[0],2)
        write_status(status)

    def on_epoch_end(trainer):
        if args.device=="mps": torch.mps.synchronize()
        if epoch_start[0] is not None:
            d=time.monotonic()-epoch_start[0]
            train_durations.append(d)
            status["latest_train_epoch_seconds"]=d
            status["observed_train_images_per_second"]=status["train_images"]/d
            status["batches_done"]=len(trainer.train_loader)
            write_status(status)

    def on_save(trainer):
        metric=float(trainer.metrics.get("metrics/mAP50(B)",-1))
        status["last_val_map50_ultralytics"]=metric
        status["completed_epochs"]=int(trainer.epoch+1)
        status["train_elapsed_seconds"]=status["elapsed_previous_seconds"]+time.monotonic()-start
        if metric>status["best_val_map50"]:
            dest=Path(trainer.wdir)/"best_map50.pt"
            shutil.copyfile(trainer.last,dest)
            status["best_weights"]=str(dest.resolve())
            status["best_val_map50"]=metric
            status["best_epoch"]=int(trainer.epoch+1)
        write_status(status)

    for event,callback in [
        ("on_train_start",on_start),("on_train_epoch_start",on_epoch_start),
        ("on_train_batch_end",on_batch_end),("on_train_epoch_end",on_epoch_end),
        ("on_model_save",on_save),
    ]:
        model.add_callback(event,callback)
    try:
        if args.resume:
            prior_best=args.previous_best or resume_status.get("best_weights")
            if prior_best and Path(prior_best).is_file():
                status["best_weights"]=str(Path(prior_best).resolve())
            else:
                status["best_val_map50"]=-1
                status["best_epoch"]=0
            # Override the Mac dataset and save paths explicitly when resuming.
            model.train(resume=True,data=str(config),device=args.device,batch=args.batch,
                        workers=args.workers,save_dir=str(ROOT/"runs"/"full_baseline"/run_name))
        else:
            model.train(data=str(config),epochs=args.epochs,imgsz=args.imgsz,batch=args.batch,
                        device=args.device,workers=args.workers,cache=False,amp=args.device not in {"mps","cpu"},
                        seed=SEED,patience=args.patience,plots=True,save_period=5,
                        project=str(ROOT/"runs"/"full_baseline"),
                        name=run_name)
        status["train_elapsed_seconds"]=status["elapsed_previous_seconds"]+time.monotonic()-start
        status["state"]="evaluating"
        if train_durations:
            status["mean_train_epoch_seconds"]=sum(train_durations)/len(train_durations)
        best=Path(status.get("best_weights",str(model.trainer.best)))
        if not best.is_file():
            raise RuntimeError("No trained checkpoint available")
        status["best_weights"]=str(best.resolve())
        write_status(status)
        ann_path=DATA/"annotations"/"instances_val.json"
        coco=json.loads(ann_path.read_text(encoding="utf-8"))
        metrics=evaluate(best,coco,args.device,status["imgsz"],status["batch"],images_dir=DATA/"images"/"val",
                         annotations_path=ann_path,output_dir=OUT,prefix="val",
                         caution="Full-data grouped validation set; independent test set is reserved.")
        status["state"]="completed"
        status["coco_val_map50"]=metrics["map50"]
        status["coco_val_map50_95"]=metrics["map50_95"]
        status["finished_at"]=time.strftime("%Y-%m-%d %H:%M:%S")
        report_baseline(status,summary,metrics)
        write_status(status)
        print("Full baseline report:",OUT/"baseline_report.md",flush=True)
    except BaseException as exc:
        status["state"]="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed"
        status["error"]=f"{type(exc).__name__}: {exc}"
        write_status(status)
        raise


if __name__=="__main__":
    main()
