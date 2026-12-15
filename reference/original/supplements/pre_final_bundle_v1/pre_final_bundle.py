#!/usr/bin/env python
"""Development-only equal-feature distance baselines and aligned diagnostics."""
from __future__ import annotations
import argparse, fcntl, os, sys
from pathlib import Path
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / "results/pre_final_bundle_v1"
sys.path.insert(0, str(PROJECT / "supplements/submission_baselines_v1"))
from p2_inputs import BaselineInputs, FOLDS, SEEDS, load_development, prepare_fold  # noqa: E402
from loss_method import equal_view  # noqa: E402
from posthoc import fit_mahalanobis, mahalanobis_scores, knn_scores  # noqa: E402
from confirmation import operating_metrics  # noqa: E402
from closure_method import known_scores  # noqa: E402
from run_confirmation import LinearTeacher  # noqa: E402
from run_xmix import Progress, digest, logits, safe_child, write_csv  # noqa: E402
from common import freeze_json, load_torch, read_json, sha, write_json  # noqa: E402
from mineral_ftof.models import LinearHead  # noqa: E402
from mineral_ftof.ovr import teacher_aligned_ovr_score  # noqa: E402

ROLES = ("dev_threshold", "dev_id", "dev_ood")
METHODS = ("equal_knn50", "equal_mahalanobis_lw", "equal_uniform_50", "equal_uniform_50_aligned")
METRICS = ("macro_far", "macro_auroc", "fpr_id_at_ood95", "macro_f1_k1", "oscr_v2", "id_acceptance")

def get_parent():
    p = PROJECT / "results/budget_validation_v1/LATEST_RUN.json"
    if not p.exists(): raise RuntimeError("Completed 25/50 budget parent is required")
    root = safe_child(PROJECT / "results/budget_validation_v1", Path(read_json(p)["output"]).name)
    c = root / "COMPLETE.json"
    if not c.exists() or read_json(c).get("final_test_read"):
        raise RuntimeError("Budget parent is incomplete or opened final roles")
    return root

def row(seed, fold, method, metrics, origin):
    return dict(teacher_seed=seed, fold=fold, method=method,
        representation="12-layer equal-weight normalized CLS", origin=origin,
        **{k: float(metrics[k]) for k in METRICS},
        tail_acceptance=float(metrics["id_groups_macro"]["tail"]["acceptance"]))

def aggregate(rows):
    out=[]
    for method in METHODS:
        cell=[r for r in rows if r["method"]==method]
        if len(cell)!=len(SEEDS)*len(FOLDS): raise RuntimeError("Incomplete "+method)
        x=dict(method=method,n_seed_folds=len(cell))
        for k in METRICS+("tail_acceptance",):
            v=np.asarray([r[k] for r in cell],float); x[k+"_mean"]=float(v.mean()); x[k+"_sample_sd"]=float(v.std(ddof=1))
        out.append(x)
    return out

def render(out, rows, smoke):
    write_csv(out/"summary.csv", rows)
    if not smoke: write_csv(out/"summary_aggregate.csv", aggregate(rows))
    decision=dict(stage="pre_final_development_bundle", smoke=smoke,
        final_test_read=False, v24_read=False, backbone_trained=False,
        completed_tasks=["equal-feature kNN-50", "equal-feature Mahalanobis-LW", "Teacher-aligned OVR diagnostic"],
        next_step="TECHNICAL_SMOKE_ONLY" if smoke else "REVIEW_BUNDLE_BEFORE_LAYER_SWEEP_OR_FINAL_EVALUATION")
    write_json(out/"decision.json", decision)
    lines=["# 预最终开发补充：等权距离基线与Teacher-aligned诊断","",
        "只读取dev_threshold/dev_id/dev_ood；不读取正式Threshold-ID、Test-ID、Test-OOD或v24。",
        "kNN-50和Mahalanobis-LW只用等权12层Train-ID拟合/检索；主方法回放已完成的equal_uniform-50。",
        "Teacher-aligned分数只作诊断，不替换主方法。","",
        "|seed|fold|方法|FAR↓|AUROC↑|FPR95↓|K+1 F1↑|OSCR↑|ID接受率|尾类接受率|",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"|{r['teacher_seed']}|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['fpr_id_at_ood95']:.4f}|{r['macro_f1_k1']:.4f}|{r['oscr_v2']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in rows]
    lines += ["","层数扫描未在此入口执行：当前两个Teacher seed的逐层缓存密度不一致，不能混合成双seed层数结论。"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def status():
    found=False
    for p in (ROOT/"LATEST_RUN.json",ROOT/"LATEST_SMOKE.json"):
        if not p.exists(): continue
        found=True; info=read_json(p); out=safe_child(ROOT,Path(info["output"]).name); print(p.name,info,flush=True)
        for rel in ("progress.json","decision.json","FAILED.json","COMPLETE.json"):
            q=out/rel
            if q.exists(): print(rel,q.read_text(encoding="utf-8"),flush=True)
    if not found: print("No pre-final bundle run yet.",flush=True)

def verify_latest():
    p=ROOT/"LATEST_RUN.json" if (ROOT/"LATEST_RUN.json").exists() else ROOT/"LATEST_SMOKE.json"
    if not p.exists(): raise RuntimeError("No pre-final bundle pointer")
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
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); torch.backends.cuda.matmul.allow_tf32=False
    inputs=BaselineInputs(); parent=get_parent()
    if args.check_only: inputs.verify_unchanged(); print("CHECK OK",flush=True); return
    source_files=[*sorted(HERE.glob("*.py")),PROJECT/"scripts/run_pre_final_bundle.sh",
        PROJECT/"supplements/submission_baselines_v1/p2_inputs.py",PROJECT/"supplements/submission_baselines_v1/posthoc.py",
        PROJECT/"supplements/equal_confirm_v1/confirmation.py",PROJECT/"supplements/equal_closure_v1/closure_method.py",
        PROJECT/"src/mineral_ftof/ovr.py",PROJECT/"src/mineral_ftof/models.py"]
    proto=dict(version="pre-final-bundle-v1",smoke=args.smoke,seeds=list(SEEDS),folds=list(FOLDS),methods=list(METHODS),k=50,
        fit_role="Train-ID only",threshold="dev_threshold ID empirical 95% per method",final_test_read=False,v24_read=False,backbone_trained=False,
        parent=str(parent),parent_protocol_sha256=sha(parent/"protocol.json"),parent_complete_sha256=sha(parent/"COMPLETE.json"),
        source_hashes={str(p.relative_to(PROJECT)):sha(p) for p in source_files},torch_version=str(torch.__version__),numpy_version=np.__version__)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/".run.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); token=digest(proto); out=ROOT/(("smoke_" if args.smoke else "")+token[:16]); out.mkdir(parents=True,exist_ok=True)
        freeze_json(out/"protocol.json",proto); pointer=ROOT/("LATEST_SMOKE.json" if args.smoke else "LATEST_RUN.json"); write_json(pointer,dict(output=str(out),pid=os.getpid()))
        if (out/"COMPLETE.json").exists(): print("ALREADY COMPLETE",out,flush=True); return
        progress=Progress(out); rows=[]
        try:
            for seed in SEEDS:
                with progress.heartbeat("load_immutable_development_features",teacher_seed=seed): parents,views,banks,audit=load_development(inputs,seed,args.smoke,progress)
                write_json(out/f"seed{seed}_cache_audit.json",audit); teacher=LinearTeacher(inputs.by_seed[seed].base.ck["teacher_head"],args.device)
                for fold in FOLDS:
                    data,arrays,_,audit=prepare_fold(inputs,seed,parents,banks,fold,args.smoke); folder=out/f"seed{seed}"/fold; folder.mkdir(parents=True,exist_ok=True); write_json(folder/"data_audit.json",audit)
                    equal_data={r:equal_view(a,banks,views) for r,a in data.items()}; equal_eval={r:equal_view(a,banks,views) for r,a in arrays.items()}
                    pred={r:logits(teacher,arrays[r]["features"],args.device).argmax(1) for r in ROLES}; train=equal_data["train_id"]
                    with progress.heartbeat("fit_equal_feature_mahalanobis",teacher_seed=seed,fold=fold): maha,maha_info=fit_mahalanobis(train["features"],train["labels"],36)
                    write_json(folder/"equal_mahalanobis_fit.json",maha_info); dist={"knn":{},"maha":{}}
                    for role in ROLES:
                        with progress.heartbeat("score_equal_feature_knn",teacher_seed=seed,fold=fold,role=role): dist["knn"][role],_=knn_scores(equal_eval[role]["features"],train["features"],50,256,args.device,progress,teacher_seed=seed,fold=fold,role=role)
                        dist["maha"][role]=mahalanobis_scores(equal_eval[role]["features"],maha)
                    for name,scores in (("equal_knn50",dist["knn"]),("equal_mahalanobis_lw",dist["maha"])):
                        m=operating_metrics(scores,pred,arrays,inputs,.95); write_json(folder/(name+".metrics.json"),m); rows.append(row(seed,fold,name,m,"new_equal_feature_posthoc"))
                    ck=load_torch(parent/f"seed{seed}"/fold/"equal_uniform"/"epoch_50.pt"); head=LinearHead(768,36).to(args.device); head.load_state_dict(ck["state"]); head.eval(); z={r:logits(head,equal_eval[r]["features"],args.device) for r in ROLES}
                    maxs={r:known_scores(z[r],"ovr") for r in ROLES}; aligns={r:teacher_aligned_ovr_score(z[r],pred[r]) for r in ROLES}
                    for name,scores,origin in (("equal_uniform_50",maxs,"replayed_parent_50_max_expert"),("equal_uniform_50_aligned",aligns,"new_teacher_aligned_diagnostic")):
                        m=operating_metrics(scores,pred,arrays,inputs,.95); write_json(folder/(name+".metrics.json"),m); rows.append(row(seed,fold,name,m,origin))
                    write_json(folder/"aligned_diagnostic.json",dict(max_expert_mean=float(maxs["dev_id"].mean()),aligned_mean=float(aligns["dev_id"].mean()),definition="sigmoid of expert selected by frozen Teacher")); write_csv(out/"summary.csv",rows); del head
                del teacher,parents,views,banks; inputs.verify_unchanged()
            if len(rows)!=len(SEEDS)*len(FOLDS)*len(METHODS): raise RuntimeError("Incomplete bundle matrix")
            render(out,rows,args.smoke)
            if sha(parent/"protocol.json")!=proto["parent_protocol_sha256"] or sha(parent/"COMPLETE.json")!=proto["parent_complete_sha256"]: raise RuntimeError("Parent changed")
            write_json(out/"COMPLETE.json",dict(status="pre_final_bundle_complete",smoke=args.smoke,final_test_read=False,v24_read=False,rows=len(rows))); print("COMPLETE",out,flush=True)
        except Exception as exc: write_json(out/"FAILED.json",dict(error=repr(exc),final_test_read=False,v24_read=False)); raise

if __name__=="__main__": main()
