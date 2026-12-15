#!/usr/bin/env python
"""Development-only 25/50 epoch budget validation for Sum-OvR.

This script deliberately reads only the already pinned development feature
caches. It compares the current equal-weight 12-layer route with matched
controls under the same initialization, optimizer, ID order and auxiliary
sample stream. It never reads Threshold-ID/Test-ID/Test-OOD/v24 roles.
"""
from __future__ import annotations

import argparse
import fcntl
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / "results/budget_validation_v1"

# The validated P2 loader pins the two teacher seeds, source hashes, roles and
# development-only feature caches. Importing it also installs the historical
# helper modules used by the locked protocol.
sys.path.insert(0, str(PROJECT / "supplements/submission_baselines_v1"))
from p2_inputs import (  # noqa: E402
    BaselineInputs,
    FOLDS,
    HEAD_SEED,
    SEEDS,
    load_development,
    prepare_fold,
)
from loss_method import equal_view, loss_parts  # noqa: E402
from confirmation import operating_metrics, paired_orders  # noqa: E402
from closure_method import known_scores  # noqa: E402
from run_confirmation import LinearTeacher  # noqa: E402
from run_xmix import Progress, digest, logits, safe_child, write_csv  # noqa: E402
from common import freeze_json, load_torch, read_json, save_torch, sha, write_json  # noqa: E402
from mineral_ftof.models import LinearHead, sqrt_inverse_weights  # noqa: E402


ARMS = ("equal_idonly", "equal_sum", "equal_uniform")
FULL_EPOCHS = 50
FULL_CHECKPOINTS = (25, 50)
SMOKE_EPOCHS = 2
SMOKE_CHECKPOINTS = (1, 2)
ROLES = ("dev_threshold", "dev_id", "dev_ood")
METRICS = (
    "macro_far",
    "macro_auroc",
    "fpr_id_at_ood95",
    "macro_f1_k1",
    "oscr_v2",
    "id_acceptance",
)


def result_row(seed, fold, arm, epochs, metrics):
    return dict(
        teacher_seed=seed,
        head_seed=HEAD_SEED,
        fold=fold,
        method=arm,
        epochs=epochs,
        auxiliary_exposure=arm != "equal_idonly",
        feature_route="12-layer equal-weight normalized CLS",
        **{key: float(metrics[key]) for key in METRICS},
        tail_acceptance=float(metrics["id_groups_macro"]["tail"]["acceptance"]),
        tail_correct_accepted=float(
            metrics["id_groups_macro"]["tail"]["correct_and_accepted"]
        ),
    )


def train_until(arm, data, initial, out, token, seed, fold, args, progress, job_index):
    """Train one head to 50 epochs and save exact 25/50 states.

    The 50-epoch run contains the first 25 epochs, so the 25/50 comparison is
    a continuation check, not two separately initialized experiments.
    """
    if arm not in ARMS:
        raise ValueError(arm)
    out.mkdir(parents=True, exist_ok=True)
    model = LinearHead(768, 36).to(args.device)
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    identity = dict(
        run_hash=token,
        teacher_seed=seed,
        head_seed=HEAD_SEED,
        fold=fold,
        arm=arm,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        auxiliary_exposure=arm != "equal_idonly",
    )
    history, first = [], 0
    latest = out / "latest.pt"
    if latest.exists():
        checkpoint = load_torch(latest)
        if any(checkpoint.get(key) != value for key, value in identity.items()):
            raise RuntimeError(f"Resume provenance mismatch: {out}")
        model.load_state_dict(checkpoint["state"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history, first = checkpoint["history"], int(checkpoint["epoch"])
        if first != len(history) or not 0 <= first <= args.epochs:
            raise RuntimeError(f"Invalid resume epoch: {out}")
        print(f"RESUME seed={seed} fold={fold} arm={arm}: {first}/{args.epochs}", flush=True)

    xi = torch.as_tensor(data["train_id"]["features"], dtype=torch.float32, device=args.device)
    yi = torch.as_tensor(data["train_id"]["labels"], dtype=torch.long, device=args.device)
    uses_aux = arm != "equal_idonly"
    xa = (
        torch.as_tensor(data["train_aux"]["features"], dtype=torch.float32, device=args.device)
        if uses_aux
        else None
    )
    weights = sqrt_inverse_weights(data["train_id"]["labels"], 36, args.device)
    steps = math.ceil(len(xi) / args.batch_size)
    checkpoints = set(args.checkpoints)
    total_jobs = len(SEEDS) * len(FOLDS) * len(ARMS)

    for epoch in range(first, args.epochs):
        epoch_started = time.monotonic()
        last_report = epoch_started
        ids, aux = paired_orders(
            len(xi), data["train_aux"]["names"], epoch, args.batch_size, HEAD_SEED
        )
        sums = np.zeros(3, dtype=np.float64)
        model.train()
        for step in range(steps):
            ix = torch.as_tensor(
                ids[step * args.batch_size : (step + 1) * args.batch_size],
                device=args.device,
            )
            z_id = model(xi[ix])
            z_aux = None
            if uses_aux:
                ax = torch.as_tensor(
                    aux[step * args.batch_size : (step + 1) * args.batch_size],
                    device=args.device,
                )
                z_aux = model(xa[ax])
            id_loss, aux_loss = loss_parts(z_id, yi[ix], z_aux, weights, arm)
            loss = id_loss + aux_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite head loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Missing or nonfinite gradient")
            optimizer.step()
            sums += [float(loss.detach()), float(id_loss.detach()), float(aux_loss.detach())]
            if time.monotonic() - last_report > 15:
                progress.update(
                    "head_batch",
                    teacher_seed=seed,
                    fold=fold,
                    arm=arm,
                    epoch=epoch + 1,
                    epochs=args.epochs,
                    batch=step + 1,
                    batches=steps,
                )
                last_report = time.monotonic()

        record = dict(
            epoch=epoch + 1,
            loss=float(sums[0] / steps),
            id_loss=float(sums[1] / steps),
            aux_loss=float(sums[2] / steps),
            seconds=float(time.monotonic() - epoch_started),
            optimizer_steps=(epoch + 1) * steps,
            id_order_sha256=digest(ids.tolist()),
            aux_order_sha256=digest(aux.tolist()),
            auxiliary_exposure=uses_aux,
        )
        history.append(record)
        payload = dict(
            **identity,
            state={key: value.detach().cpu() for key, value in model.state_dict().items()},
            optimizer=optimizer.state_dict(),
            history=history,
            epoch=epoch + 1,
        )
        save_torch(latest, payload)
        write_json(out / "history.json", history)
        if epoch + 1 in checkpoints:
            save_torch(out / f"epoch_{epoch + 1:02d}.pt", payload)
        completed = job_index * args.epochs + epoch + 1
        total = total_jobs * args.epochs
        progress.update(
            "head_epoch",
            teacher_seed=seed,
            fold=fold,
            arm=arm,
            completed_epochs=completed,
            total_epochs=total,
            percent=round(100.0 * completed / total, 2),
            training_eta_seconds=round(
                float(np.mean([r["seconds"] for r in history[-3:]])) * (total - completed),
                1,
            ),
            **record,
        )
    return history


def load_state_model(path, device):
    checkpoint = load_torch(path)
    model = LinearHead(768, 36).to(device)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model


def evaluate_checkpoint(model, eval_data, teacher_predictions, arrays, inputs, device):
    values = {role: logits(model, eval_data[role]["features"], device) for role in ROLES}
    scores = {role: known_scores(values[role], "ovr") for role in ROLES}
    metrics = operating_metrics(scores, teacher_predictions, arrays, inputs, 0.95)
    return metrics, scores


def aggregate(table):
    rows = []
    for arm in ARMS:
        for epochs in sorted(set(int(r["epochs"]) for r in table)):
            cell = [r for r in table if r["method"] == arm and int(r["epochs"]) == epochs]
            if len(cell) != len(SEEDS) * len(FOLDS):
                raise RuntimeError(f"Incomplete budget cell: {arm}/{epochs}")
            row = dict(method=arm, epochs=epochs, n_seed_folds=len(cell))
            for key in METRICS + ("tail_acceptance", "tail_correct_accepted"):
                vals = np.asarray([float(r[key]) for r in cell], dtype=np.float64)
                row[key + "_mean"] = float(vals.mean())
                row[key + "_sample_sd"] = float(vals.std(ddof=1))
            rows.append(row)
    return rows


def render(out, table, smoke):
    write_csv(out / "summary.csv", table)
    if not smoke:
        write_csv(out / "budget_summary.csv", aggregate(table))
    decision = dict(
        stage="development_budget_validation",
        smoke=smoke,
        final_test_read=False,
        v24_read=False,
        backbone_trained=False,
        methods=list(ARMS),
        checkpoints=list(SMOKE_CHECKPOINTS if smoke else FULL_CHECKPOINTS),
        threshold_fit="each checkpoint/method uses dev_threshold ID empirical 95% coverage",
        interpretation="25/50 is a budget/convergence diagnostic; it is not a new test-set selection result",
        next_step=("TECHNICAL_SMOKE_ONLY" if smoke else
                   "REVIEW_25_VS_50_DEVELOPMENT_RESULTS_BEFORE_FINAL_TEST"),
    )
    write_json(out / "decision.json", decision)
    lines = [
        "# Sum-OvR 25/50轮预算验证（开发集）",
        "",
        "本轮只读取已锁定的开发角色：dev_threshold、dev_id、dev_ood；不读取正式 Test-OOD、v24 或最终确认集。",
        "三种方法使用同一 Teacher 初始化、同一 12 层等权特征、同一 ID/辅助样本顺序和 AdamW 超参数。",
        "equal_uniform 是当前主方法；equal_idonly 与 equal_sum 是匹配的损失控制。50轮是从同一初始化连续训练到50轮，25轮状态是同一轨迹的中间检查点。",
        "",
        "|seed|fold|方法|轮数|macro FAR↓|AUROC↑|FPR95↓|K+1 F1↑|OSCR↑|ID接受率|尾类接受率|",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"|{r['teacher_seed']}|{r['fold']}|{r['method']}|{r['epochs']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['fpr_id_at_ood95']:.4f}|{r['macro_f1_k1']:.4f}|{r['oscr_v2']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|"
        for r in table
    ]
    lines += [
        "",
        "## 判定边界",
        "",
        "- 先看 50−25 的开发集变化是否稳定，再决定最终正式评估采用哪个预算；不能根据本表反复调参后直接宣称 Test-OOD 提升。",
        "- 主要关注 macro FAR、AUROC、FPR95、K+1 F1 和尾类接受率的共同变化；只改善单一指标不构成收敛或主方法升级证据。",
        "- 本轮仍是开发证据，不替代最终一次性 Test-OOD/v24 读取。",
    ]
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
        print("No budget validation run yet.", flush=True)


def verify_latest():
    pointer = ROOT / "LATEST_RUN.json"
    if not pointer.exists():
        pointer = ROOT / "LATEST_SMOKE.json"
    if not pointer.exists():
        raise RuntimeError("No budget validation pointer found")
    info = read_json(pointer)
    out = safe_child(ROOT, Path(info["output"]).name)
    complete = out / "COMPLETE.json"
    protocol_path = out / "protocol.json"
    if not complete.exists() or not protocol_path.exists():
        raise RuntimeError(f"Incomplete budget validation output: {out}")
    protocol = read_json(protocol_path)
    done = read_json(complete)
    if done.get("final_test_read") or done.get("v24_read"):
        raise RuntimeError("Unexpected final/v24 read flag in budget output")
    for rel, expected in protocol["source_hashes"].items():
        if sha(safe_child(PROJECT, rel)) != expected:
            raise RuntimeError("Source changed after run: " + rel)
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
        status()
        return
    if args.verify:
        verify_latest()
        return
    args.epochs = SMOKE_EPOCHS if args.smoke else FULL_EPOCHS
    args.checkpoints = SMOKE_CHECKPOINTS if args.smoke else FULL_CHECKPOINTS
    args.batch_size = 32 if args.smoke else 256
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu only for smoke/check-only")
    if not args.smoke and args.device == "cpu":
        raise RuntimeError("CPU is supported only for --smoke or --check-only")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False

    print("PREFLIGHT: development-only 25/50 budget validation; final roles CLOSED", flush=True)
    inputs = BaselineInputs()
    if args.check_only:
        print("CHECK OK: pinned inputs, source hashes and development protocol are valid", flush=True)
        inputs.verify_unchanged()
        return
    import shutil

    if shutil.disk_usage(PROJECT).free < 1_000_000_000:
        raise RuntimeError("Need at least 1 GB free; no old results are deleted")

    source_files = [
        *sorted(HERE.glob("*.py")),
        PROJECT / "scripts/run_budget_validation.sh",
        PROJECT / "supplements/submission_baselines_v1/p2_inputs.py",
        PROJECT / "supplements/submission_closure_v2/loss_method.py",
        PROJECT / "supplements/equal_confirm_v1/confirmation.py",
        PROJECT / "src/mineral_ftof/models.py",
        PROJECT / "src/mineral_ftof/ovr.py",
    ]
    protocol = dict(
        version="budget-validation-v1",
        smoke=args.smoke,
        seeds=list(SEEDS),
        folds=list(FOLDS),
        arms=list(ARMS),
        checkpoints=list(args.checkpoints),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=0.001,
        weight_decay=0.01,
        feature_route="12-layer equal-weight normalized CLS",
        threshold="per method/checkpoint dev_threshold ID empirical 95%",
        final_test_read=False,
        v24_read=False,
        backbone_trained=False,
        source_hashes={str(p.relative_to(PROJECT)): sha(p) for p in source_files},
        deterministic=True,
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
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
            print("ALREADY COMPLETE", out, flush=True)
            return
        progress = Progress(out)
        table = []
        finished = []
        try:
            for seed_index, seed in enumerate(SEEDS):
                with progress.heartbeat("load_immutable_development_features", teacher_seed=seed):
                    parents, views, banks, audit = load_development(inputs, seed, args.smoke, progress)
                write_json(out / f"seed{seed}_cache_audit.json", audit)
                teacher = LinearTeacher(inputs.by_seed[seed].base.ck["teacher_head"], args.device)
                initial = inputs.by_seed[seed].base.ck["teacher_head"]
                for fold_index, fold in enumerate(FOLDS):
                    data, arrays, rows, audit = prepare_fold(inputs, seed, parents, banks, fold, args.smoke)
                    folder = out / f"seed{seed}" / fold
                    folder.mkdir(parents=True, exist_ok=True)
                    write_json(folder / "data_audit.json", audit)
                    equal_data = {role: equal_view(value, banks, views) for role, value in data.items()}
                    equal_eval = {role: equal_view(value, banks, views) for role, value in arrays.items()}
                    teacher_predictions = {
                        role: logits(teacher, arrays[role]["features"], args.device).argmax(1)
                        for role in ROLES
                    }
                    for arm_index, arm in enumerate(ARMS):
                        arm_out = folder / arm
                        history = train_until(
                            arm,
                            equal_data,
                            initial,
                            arm_out,
                            token,
                            seed,
                            fold,
                            args,
                            progress,
                            (seed_index * len(FOLDS) * len(ARMS)) + (fold_index * len(ARMS)) + arm_index,
                        )
                        if len(history) != args.epochs:
                            raise RuntimeError(f"Unexpected history length: {arm_out}")
                        for checkpoint_epoch in args.checkpoints:
                            model = load_state_model(arm_out / f"epoch_{checkpoint_epoch:02d}.pt", args.device)
                            metrics, scores = evaluate_checkpoint(
                                model, equal_eval, teacher_predictions, arrays, inputs, args.device
                            )
                            dest = arm_out / f"epoch_{checkpoint_epoch:02d}"
                            dest.mkdir(parents=True, exist_ok=True)
                            write_json(dest / "metrics.json", metrics)
                            np.savez_compressed(
                                dest / "dev_scores.npz",
                                **{role + "_scores": scores[role] for role in ROLES},
                                **{role + "_paths": arrays[role]["paths"] for role in ROLES},
                                **{role + "_names": arrays[role]["names"] for role in ROLES},
                            )
                            table.append(result_row(seed, fold, arm, checkpoint_epoch, metrics))
                            write_csv(out / "summary.csv", table)
                            del model
                    finished.append((seed, fold))
                    progress.update(
                        "fold_complete",
                        teacher_seed=seed,
                        fold=fold,
                        completed_folds=len(finished),
                        total_folds=len(SEEDS) * len(FOLDS),
                    )
                del teacher, parents, views, banks
                inputs.verify_unchanged()
            expected = len(SEEDS) * len(FOLDS) * len(ARMS) * len(args.checkpoints)
            if len(table) != expected:
                raise RuntimeError(f"Incomplete result matrix: {len(table)} != {expected}")
            render(out, table, args.smoke)
            inputs.verify_unchanged()
            write_json(
                out / "COMPLETE.json",
                dict(
                    status="budget_validation_complete",
                    smoke=args.smoke,
                    final_test_read=False,
                    v24_read=False,
                    rows=len(table),
                    completed_folds=finished,
                ),
            )
            print("COMPLETE", out, flush=True)
        except Exception as exc:
            write_json(out / "FAILED.json", dict(error=repr(exc), final_test_read=False, v24_read=False))
            raise


if __name__ == "__main__":
    main()
