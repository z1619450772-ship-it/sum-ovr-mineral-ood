#!/usr/bin/env python
"""Development-only Last-1/3/6/9/12 layer-count ablation.

The pinned dense layer cache is available for Teacher/LoRA seed3407. This
experiment therefore reports a single-backbone representation sensitivity,
with two independent head sample streams, and never opens final roles.
"""
from __future__ import annotations
import argparse, fcntl, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / "results/layer_ablation_v1"
sys.path.insert(0, str(PROJECT / "supplements/equal_confirm_v1"))
sys.path.insert(0, str(PROJECT / "supplements/equal_closure_v1"))
from run_confirmation import (  # noqa: E402
    PattInputs, parent_audit, load_banks, prepare, third_holdout,
    train_head, LinearTeacher,
)
from confirmation import operating_metrics  # noqa: E402
from closure_method import known_scores  # noqa: E402
from run_xmix import Progress, digest, logits, safe_child, write_csv  # noqa: E402
from common import freeze_json, load_torch, read_json, sha, write_json  # noqa: E402
from mineral_ftof.models import LinearHead  # noqa: E402

LAYERS = (1, 3, 6, 9, 12)
HEAD_SEEDS = (2027, 3407)
FOLDS = ("fold1", "fold2", "fold3")
ROLES = ("dev_threshold", "dev_id", "dev_ood")
METRICS = ("macro_far", "macro_auroc", "fpr_id_at_ood95", "macro_f1_k1", "oscr_v2", "id_acceptance")

def layer_view(array, banks, n):
    paths = [str(p) for p in array["paths"]]
    for bank in banks.values():
        if all(p in bank["lookup"] for p in paths):
            ix = np.array([bank["lookup"][p] for p in paths])
            unit, norm = bank["unit"][ix], bank["norm"][ix]
            weights = np.zeros(12, dtype=np.float64); weights[-n:] = 1.0 / n
            feature = np.einsum("nld,l->nd", unit.astype(np.float64), weights) * norm[:, None]
            feature = feature.astype(np.float32)
            if not np.isfinite(feature).all(): raise RuntimeError("Nonfinite layer view")
            return {**array, "features": feature}
    raise RuntimeError("Layer request outside pinned dense cache")

def result_row(layer, head_seed, fold, metrics):
    return dict(layer_count=layer, head_seed=head_seed, teacher_seed=3407, fold=fold,
        feature_definition=f"mean of last {layer} normalized CLS layers, restored last-layer norm",
        **{k: float(metrics[k]) for k in METRICS},
        tail_acceptance=float(metrics["id_groups_macro"]["tail"]["acceptance"]))

def aggregate(rows):
    out=[]
    for layer in LAYERS:
        cell=[r for r in rows if r["layer_count"]==layer]
        if len(cell)!=len(HEAD_SEEDS)*len(FOLDS): raise RuntimeError(f"Incomplete layer {layer}")
        x=dict(layer_count=layer,n_head_fold=len(cell),teacher_seed=3407)
        for k in METRICS+("tail_acceptance",):
            v=np.asarray([r[k] for r in cell],float); x[k+"_mean"]=float(v.mean()); x[k+"_sample_sd"]=float(v.std(ddof=1))
        out.append(x)
    return out

def render(out, rows, smoke):
    write_csv(out/"summary.csv",rows)
    if not smoke: write_csv(out/"summary_aggregate.csv",aggregate(rows))
    decision=dict(stage="single_teacher_layer_count_ablation",smoke=smoke,teacher_seed=3407,head_seeds=list(HEAD_SEEDS),
        layers=list(LAYERS),final_test_read=False,v24_read=False,backbone_trained=False,
        selection_allowed=False,next_step="REPORT_AS_SENSITIVITY_ONLY_BEFORE_FINAL_EVALUATION")
    write_json(out/"decision.json",decision)
    lines=["# Last-1/3/6/9/12层消融（开发集、单一Teacher seed）","",
        "Teacher/LoRA seed固定为3407；两个head sample seed和三折用于表示敏感性，不能等同两个独立骨干种子。每个层数使用同一sum_uniform损失、相同50轮预算。",
        "层数定义为最后N个block的等权平均，并恢复每张图的末层特征范数；所有阈值只在各方法dev_threshold-ID上拟合。","",
        "|层数|head seed|fold|FAR↓|AUROC↑|FPR95↓|K+1 F1↑|OSCR↑|ID接受率|尾类接受率|",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"|{r['layer_count']}|{r['head_seed']}|{r['fold']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['fpr_id_at_ood95']:.4f}|{r['macro_f1_k1']:.4f}|{r['oscr_v2']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in rows]
    lines += ["","该实验只回答层数敏感性，不改变已冻结的12层主方法，也不构成双骨干独立确认。"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def status():
    found=False
    for p in (ROOT/"LATEST_RUN.json",ROOT/"LATEST_SMOKE.json"):
        if not p.exists(): continue
        found=True; info=read_json(p); out=safe_child(ROOT,Path(info["output"]).name); print(p.name,info,flush=True)
        for rel in ("progress.json","decision.json","FAILED.json","COMPLETE.json"):
            q=out/rel
            if q.exists(): print(rel,q.read_text(encoding="utf-8"),flush=True)
    if not found: print("No layer ablation run yet.",flush=True)

def verify_latest():
    p=ROOT/"LATEST_RUN.json" if (ROOT/"LATEST_RUN.json").exists() else ROOT/"LATEST_SMOKE.json"
    if not p.exists(): raise RuntimeError("No layer ablation pointer")
    out=safe_child(ROOT,Path(read_json(p)["output"]).name); proto=read_json(out/"protocol.json"); done=read_json(out/"COMPLETE.json")
    if done.get("final_test_read") or done.get("v24_read"): raise RuntimeError("Unexpected final/v24 flag")
    for rel,expected in proto["source_hashes"].items():
        if sha(safe_child(PROJECT,rel))!=expected: raise RuntimeError("Source changed: "+rel)
    print("VERIFIED",out,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__); mode=ap.add_mutually_exclusive_group()
    for x in ("status","verify","smoke","check-only"): mode.add_argument("--"+x,action="store_true")
    ap.add_argument("--device",choices=("cuda","cpu"),default="cuda"); args=ap.parse_args()
    if args.status: status(); return
    if args.verify: verify_latest(); return
    if args.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if not args.smoke and args.device=="cpu": raise RuntimeError("CPU is smoke/check-only")
    args.epochs=2 if args.smoke else 50; args.batch_size=32 if args.smoke else 256
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); torch.backends.cuda.matmul.allow_tf32=False
    inputs=PattInputs(); origin=parent_audit(inputs); train,cal=inputs.arrays(); parents={**train,"calibration_id":cal}
    pairs=inputs.base.heldout+[third_holdout(Counter(parents["train_aux"]["names"]),inputs.base.heldout)]
    if args.check_only: parent_audit(inputs); print("CHECK OK: dense seed3407 layer cache and development protocol",flush=True); return
    source_files=[*sorted(HERE.glob("*.py")),PROJECT/"scripts/run_layer_ablation.sh",PROJECT/"supplements/equal_confirm_v1/run_confirmation.py",PROJECT/"supplements/equal_confirm_v1/confirmation.py",PROJECT/"supplements/xmix_v1/xmix_method.py",PROJECT/"src/mineral_ftof/ovr.py",PROJECT/"src/mineral_ftof/models.py"]
    proto=dict(version="layer-ablation-v1",smoke=args.smoke,teacher_seed=3407,head_seeds=list(HEAD_SEEDS),folds=list(FOLDS),layers=list(LAYERS),epochs=args.epochs,batch_size=args.batch_size,loss="sum_uniform",feature_definition="last-N layers equal weight + last norm",final_test_read=False,v24_read=False,backbone_trained=False,parent=origin,source_hashes={str(p.relative_to(PROJECT)):sha(p) for p in source_files})
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/".run.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); token=digest(proto); out=ROOT/(("smoke_" if args.smoke else "")+token[:16]); out.mkdir(parents=True,exist_ok=True)
        freeze_json(out/"protocol.json",proto); pointer=ROOT/("LATEST_SMOKE.json" if args.smoke else "LATEST_RUN.json"); write_json(pointer,dict(output=str(out),pid=os.getpid()))
        if (out/"COMPLETE.json").exists(): print("ALREADY COMPLETE",out,flush=True); return
        progress=Progress(out); rows=[]
        try:
            with progress.heartbeat("load_dense_multilayer_cache",teacher_seed=3407): banks=load_banks(parents,args.smoke,inputs,progress)
            initial=inputs.base.ck["teacher_head"]; teacher=LinearTeacher(initial,args.device)
            job=0
            for fold_index,fold in enumerate(FOLDS):
                data,arrays,_,audit=prepare(inputs,parents,banks,pairs[fold_index],args.smoke); folder=out/fold; folder.mkdir(parents=True,exist_ok=True); write_json(folder/"data_audit.json",audit)
                pred={r:logits(teacher,arrays[r]["features"],args.device).argmax(1) for r in ROLES}
                for layer in LAYERS:
                    d={r:layer_view(a,banks,layer) for r,a in data.items()}; ev={r:layer_view(a,banks,layer) for r,a in arrays.items()}
                    for head_seed in HEAD_SEEDS:
                        dest=folder/f"last{layer}"/f"headseed{head_seed}"; args.teacher_seed=3407
                        model,_=train_head("equal_uniform",d,initial,dest,token,fold,head_seed,args,progress,job); job+=1
                        z={r:logits(model,ev[r]["features"],args.device) for r in ROLES}; scores={r:known_scores(z[r],"ovr") for r in ROLES}; m=operating_metrics(scores,pred,arrays,inputs,.95)
                        write_json(dest/"metrics.json",m); rows.append(result_row(layer,head_seed,fold,m)); write_csv(out/"summary.csv",rows); del model
                    del d,ev
                progress.update("fold_complete",fold=fold,completed_folds=fold_index+1,total_folds=3)
            if len(rows)!=len(LAYERS)*len(HEAD_SEEDS)*len(FOLDS): raise RuntimeError("Incomplete layer matrix")
            render(out,rows,args.smoke)
            if parent_audit(inputs) != origin: raise RuntimeError("Pinned parent changed during run")
            for rel,expected in proto["source_hashes"].items():
                if sha(PROJECT/rel)!=expected: raise RuntimeError("Source changed: "+rel)
            write_json(out/"COMPLETE.json",dict(status="layer_ablation_complete",smoke=args.smoke,final_test_read=False,v24_read=False,rows=len(rows))); print("COMPLETE",out,flush=True)
        except Exception as exc: write_json(out/"FAILED.json",dict(error=repr(exc),final_test_read=False,v24_read=False)); raise

if __name__=="__main__": main()
