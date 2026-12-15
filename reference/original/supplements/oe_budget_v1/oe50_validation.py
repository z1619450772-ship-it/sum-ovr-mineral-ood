#!/usr/bin/env python
"""Development-only 50-epoch matched softmax-OE validation."""
from __future__ import annotations

import argparse
import fcntl
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / "results/oe_budget_validation_v1"
sys.path.insert(0, str(PROJECT / "supplements/submission_baselines_v1"))

from p2_inputs import BaselineInputs, FOLDS, HEAD_SEED, SEEDS, load_development, prepare_fold  # noqa: E402
from p2_oe import train_head  # noqa: E402
from loss_method import equal_view  # noqa: E402
from confirmation import operating_metrics  # noqa: E402
from closure_method import known_scores  # noqa: E402
from run_confirmation import LinearTeacher  # noqa: E402
from run_xmix import Progress, digest, logits, safe_child, write_csv  # noqa: E402
from common import freeze_json, read_json, sha, write_json  # noqa: E402

ARMS = ("last_oe050", "equal_oe050")
SCORES = ("msp", "energy")
ROLES = ("dev_threshold", "dev_id", "dev_ood")
METRICS = ("macro_far", "macro_auroc", "fpr_id_at_ood95", "macro_f1_k1", "oscr_v2", "id_acceptance")


def result_row(seed, fold, method, score, representation, epochs, metrics, origin):
    return dict(
        teacher_seed=seed, head_seed=HEAD_SEED, fold=fold, method=method, score=score,
        representation=representation, epochs=epochs, origin=origin,
        **{key: float(metrics[key]) for key in METRICS},
        tail_acceptance=float(metrics["id_groups_macro"]["tail"]["acceptance"]),
    )


def main_replay(inputs, seed, fold, out, protocol):
    pointer = PROJECT / "results/budget_validation_v1/LATEST_RUN.json"
    if not pointer.exists():
        raise RuntimeError("Run the completed 25/50 budget validation first")
    parent = safe_child(PROJECT / "results/budget_validation_v1", Path(read_json(pointer)["output"]).name)
    complete = parent / "COMPLETE.json"
    if not complete.exists() or read_json(complete).get("final_test_read"):
        raise RuntimeError("The budget parent is incomplete or opened final data")
    if str(parent) != protocol["budget_parent"]:
        raise RuntimeError("Budget parent pointer changed after protocol lock")
    if sha(parent / "protocol.json") != protocol["budget_parent_protocol_sha256"]:
        raise RuntimeError("Budget parent protocol changed")
    if sha(complete) != protocol["budget_parent_complete_sha256"]:
        raise RuntimeError("Budget parent COMPLETE changed")
    source = parent / f"seed{seed}" / fold / "equal_uniform" / "epoch_50" / "metrics.json"
    if not source.exists():
        raise RuntimeError("Missing equal_uniform-50 replay: " + str(source))
    metrics = read_json(source)
    write_json(out / "provenance.json", dict(source=str(source), scores_reused=True))
    return metrics


def aggregate(rows):
    result = []
    for method in sorted(set(r["method"] for r in rows)):
        for score in sorted(set(r["score"] for r in rows if r["method"] == method)):
            cell = [r for r in rows if r["method"] == method and r["score"] == score]
            if len(cell) != len(SEEDS) * len(FOLDS):
                raise RuntimeError(f"Incomplete cell {method}/{score}")
            out = dict(method=method, score=score, n_seed_folds=len(cell))
            for key in METRICS + ("tail_acceptance",):
                values = np.asarray([r[key] for r in cell], dtype=np.float64)
                out[key + "_mean"] = float(values.mean())
                out[key + "_sample_sd"] = float(values.std(ddof=1))
            result.append(out)
    return result


def render(out, rows, smoke):
    write_csv(out / "summary.csv", rows)
    if not smoke:
        write_csv(out / "matched_summary.csv", aggregate(rows))
    decision = dict(
        stage="development_oe_50_budget_validation", smoke=smoke,
        methods=list(ARMS) + ["equal_uniform"], scores=list(SCORES) + ["ovr"],
        final_test_read=False, v24_read=False, backbone_trained=False,
        next_step=("TECHNICAL_SMOKE_ONLY" if smoke else
                   "REVIEW_EQUAL_OE50_BEFORE_ONE_TIME_FINAL_EVALUATION"),
    )
    write_json(out / "decision.json", decision)
    lines = [
        "# 50轮公平OE对照验证（开发集）", "",
        "本轮仅使用dev_threshold/dev_id/dev_ood。末层OE与等权多层OE均采用50轮、相同Teacher初始化、ID顺序、辅助抽样流和AdamW设置；equal_uniform-50来自已完成预算验证的只读回放。",
        "OE同时报告MSP和Energy；主方法使用OvR最大sigmoid分数。", "",
        "|seed|fold|方法|分数|表示|FAR↓|AUROC↑|FPR95↓|K+1 F1↑|OSCR↑|ID接受率|尾类接受率|",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"|{r['teacher_seed']}|{r['fold']}|{r['method']}|{r['score']}|{r['representation']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['fpr_id_at_ood95']:.4f}|{r['macro_f1_k1']:.4f}|{r['oscr_v2']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|"
        for r in rows
    ]
    lines += ["", "该结果用于确认最终公平比较预算，不是正式测试集主表。",
              "只有完成本轮并检查ID/尾类代价后，才进入一次性Test-OOD/v24评估。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def status():
    found = False
    for pointer in (ROOT / "LATEST_RUN.json", ROOT / "LATEST_SMOKE.json"):
        if not pointer.exists():
            continue
        found = True
        info = read_json(pointer)
        out = safe_child(ROOT, Path(info["output"]).name)
        print(pointer.name, info, flush=True)
        for rel in ("progress.json", "decision.json", "FAILED.json", "COMPLETE.json"):
            path = out / rel
            if path.exists():
                print(rel, path.read_text(encoding="utf-8"), flush=True)
    if not found:
        print("No OE-50 validation run yet.", flush=True)


def verify_latest():
    pointer = ROOT / "LATEST_RUN.json"
    if not pointer.exists():
        pointer = ROOT / "LATEST_SMOKE.json"
    if not pointer.exists():
        raise RuntimeError("No OE-50 validation pointer found")
    info = read_json(pointer)
    out = safe_child(ROOT, Path(info["output"]).name)
    protocol, complete = read_json(out / "protocol.json"), read_json(out / "COMPLETE.json")
    if complete.get("final_test_read") or complete.get("v24_read"):
        raise RuntimeError("Unexpected final/v24 read flag")
    for rel, expected in protocol["source_hashes"].items():
        if sha(safe_child(PROJECT, rel)) != expected:
            raise RuntimeError("Source changed: " + rel)
    print("VERIFIED", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.status:
        status(); return
    if args.verify:
        verify_latest(); return
    args.epochs = 2 if args.smoke else 50
    args.batch_size = 32 if args.smoke else 256
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if not args.smoke and args.device == "cpu":
        raise RuntimeError("CPU is supported only for smoke/check-only")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = BaselineInputs()
    parent_pointer = PROJECT / "results/budget_validation_v1/LATEST_RUN.json"
    if not parent_pointer.exists():
        raise RuntimeError("Completed 25/50 budget validation is required first")
    parent_root = safe_child(PROJECT / "results/budget_validation_v1", Path(read_json(parent_pointer)["output"]).name)
    if not (parent_root / "protocol.json").exists() or not (parent_root / "COMPLETE.json").exists():
        raise RuntimeError("The 25/50 budget parent is incomplete")
    if args.check_only:
        inputs.verify_unchanged()
        print("CHECK OK: pinned development inputs and OE interfaces", flush=True)
        return
    source_files = [
        *sorted(HERE.glob("*.py")), PROJECT / "scripts/run_oe_budget_validation.sh",
        PROJECT / "supplements/submission_baselines_v1/p2_inputs.py",
        PROJECT / "supplements/submission_baselines_v1/p2_oe.py",
        PROJECT / "supplements/equal_closure_v1/closure_method.py",
        PROJECT / "supplements/equal_confirm_v1/confirmation.py",
        PROJECT / "src/mineral_ftof/models.py",
    ]
    protocol = dict(
        version="oe-budget-validation-v1", smoke=args.smoke, seeds=list(SEEDS), folds=list(FOLDS),
        arms=list(ARMS), scores=list(SCORES), epochs=args.epochs, batch_size=args.batch_size,
        lr=.001, weight_decay=.01, feature_routes={"last_oe050": "last CLS", "equal_oe050": "12-layer equal-weight normalized CLS"},
        auxiliary_loss="weighted ID softmax CE + 0.5 softmax OE",
        threshold="per method/score dev_threshold ID empirical 95%", final_test_read=False,
        v24_read=False, backbone_trained=False,
        budget_parent=str(parent_root),
        budget_parent_protocol_sha256=sha(parent_root / "protocol.json"),
        budget_parent_complete_sha256=sha(parent_root / "COMPLETE.json"),
        source_hashes={str(p.relative_to(PROJECT)): sha(p) for p in source_files},
        torch_version=str(torch.__version__), numpy_version=np.__version__,
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        token = digest(protocol)
        out = ROOT / (("smoke_" if args.smoke else "") + token[:16])
        out.mkdir(parents=True, exist_ok=True)
        freeze_json(out / "protocol.json", protocol)
        pointer = ROOT / ("LATEST_SMOKE.json" if args.smoke else "LATEST_RUN.json")
        write_json(pointer, dict(output=str(out), pid=os.getpid()))
        if (out / "COMPLETE.json").exists():
            print("ALREADY COMPLETE", out, flush=True); return
        progress, rows = Progress(out), []
        try:
            for seed in SEEDS:
                with progress.heartbeat("load_immutable_development_features", teacher_seed=seed):
                    parents, views, banks, audit = load_development(inputs, seed, args.smoke, progress)
                write_json(out / f"seed{seed}_cache_audit.json", audit)
                initial = inputs.by_seed[seed].base.ck["teacher_head"]
                teacher = LinearTeacher(initial, args.device)
                for fold in FOLDS:
                    data, arrays, _, audit = prepare_fold(inputs, seed, parents, banks, fold, args.smoke)
                    folder = out / f"seed{seed}" / fold
                    folder.mkdir(parents=True, exist_ok=True)
                    write_json(folder / "data_audit.json", audit)
                    teacher_predictions = {role: logits(teacher, arrays[role]["features"], args.device).argmax(1) for role in ROLES}
                    histories = {}
                    for arm in ARMS:
                        use_equal = arm == "equal_oe050"
                        train_data = {role: equal_view(value, banks, views) for role, value in data.items()} if use_equal else data
                        eval_data = {role: equal_view(value, banks, views) for role, value in arrays.items()} if use_equal else arrays
                        args.teacher_seed = seed
                        model, history = train_head(arm, train_data, initial, folder / arm, token, fold, args, progress, len(histories))
                        histories[arm] = history
                        values = {role: logits(model, eval_data[role]["features"], args.device) for role in ROLES}
                        for score in SCORES:
                            scores = {role: known_scores(values[role], score) for role in ROLES}
                            metrics = operating_metrics(scores, teacher_predictions, arrays, inputs, .95)
                            dest = folder / arm / score
                            dest.mkdir(parents=True, exist_ok=True)
                            write_json(dest / "metrics.json", metrics)
                            rows.append(result_row(seed, fold, arm, score, "last CLS" if not use_equal else "12-layer equal-weight", args.epochs, metrics, "new_50_epoch_OE"))
                            write_csv(out / "summary.csv", rows)
                        del model
                    for key in ("optimizer_steps", "id_order_sha256", "aux_order_sha256"):
                        if histories["last_oe050"][-1][key] != histories["equal_oe050"][-1][key]:
                            raise RuntimeError("Unpaired OE training stream: " + key)
                    ref = main_replay(inputs, seed, fold, folder / "equal_uniform", protocol)
                    rows.append(result_row(seed, fold, "equal_uniform", "ovr", "12-layer equal-weight", 50, ref, "replayed_budget_equal_uniform_50"))
                    write_csv(out / "summary.csv", rows)
                del teacher, parents, views, banks
                inputs.verify_unchanged()
            expected = len(SEEDS) * len(FOLDS) * (len(ARMS) * len(SCORES) + 1)
            if len(rows) != expected:
                raise RuntimeError(f"Incomplete OE matrix: {len(rows)} != {expected}")
            render(out, rows, args.smoke)
            write_json(out / "COMPLETE.json", dict(status="oe_budget_validation_complete", smoke=args.smoke, final_test_read=False, v24_read=False, rows=len(rows)))
            print("COMPLETE", out, flush=True)
        except Exception as exc:
            write_json(out / "FAILED.json", dict(error=repr(exc), final_test_read=False, v24_read=False))
            raise


if __name__ == "__main__":
    main()
