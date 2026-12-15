#!/usr/bin/env python3
"""Predeclared auxiliary-weight sensitivity; stage-B cached features only."""
from pathlib import Path
import argparse
import contextlib
import fcntl
import os
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
from weight_spec import (PROJECT, HERE, ROOT, SEEDS, FOLDS, HEAD_SEED, ARMS, NEW_ARMS,
    METRICS, EVAL_ROLES, sha, digest, read_json, inside, reference_files,
    serializable_arms, guard_roles, metric_parity, verify_output)


def pointer(kind):
    return ROOT / {"full": "LATEST_RUN.json", "smoke": "LATEST_SMOKE.json", "replay": "LATEST_REPLAY.json"}[kind]


def latest(kind):
    info = read_json(pointer(kind))
    return inside(ROOT, Path(info["output"]).name)


def print_status():
    found = False
    preflight = ROOT / "preflight/progress.json"
    if preflight.exists():
        print("Most recent preflight (timestamped, not proof of a live PID):", read_json(preflight), flush=True)
    for kind in ("full", "smoke", "replay"):
        if not pointer(kind).exists():
            continue
        found = True
        out = latest(kind)
        print(f"[{kind}] {out}", flush=True)
        for name in ("progress.json", "COMPLETE.json"):
            p = out / name
            if p.exists():
                value = read_json(p)
                if name == "COMPLETE.json":
                    value = {k: v for k, v in value.items() if k != "artifacts"}
                print(name, value, flush=True)
        if (out / "FAILED.json").exists() and not (out / "COMPLETE.json").exists():
            print("FAILED.json", read_json(out / "FAILED.json"), flush=True)
    if not found:
        print("No run yet. Use check/smoke/start. No training has been launched.", flush=True)


def snapshot_sources(inputs, rt):
    paths = set(HERE.glob("*.py"))
    paths.update((HERE / "SPEC.md", PROJECT / "scripts/run_weight_sensitivity.sh",
                  PROJECT / "scripts/run_env.sh"))
    for mod in list(sys.modules.values()):
        name = getattr(mod, "__file__", None)
        if name:
            p = Path(name).resolve()
            if p.suffix == ".py" and p.is_relative_to(PROJECT) and p.is_file():
                paths.add(p)
    hashes = dict(inputs.locked_sources)
    hashes.update({str(p.relative_to(PROJECT)): sha(p) for p in sorted(paths)})
    return hashes


def require_replay_checkpoint(rt, path, seed, fold, arm):
    ck = rt.load_torch(path)
    if (ck["teacher_seed"] != seed or ck["head_seed"] != HEAD_SEED or ck["fold"] != fold
            or ck["arm"] != arm.replay or ck["batch_size"] != 256 or ck["epoch"] != 50
            or len(ck["history"]) != 50):
        raise RuntimeError("Historical checkpoint identity mismatch: " + str(path))
    return ck


def metric_row(seed, fold, arm, score, metrics, origin, epochs):
    values = {k: float(metrics[k]) for k in METRICS if k != "tail_acceptance"}
    values["tail_acceptance"] = float(metrics["id_groups_macro"]["tail"]["acceptance"])
    return dict(teacher_seed=seed, head_seed=HEAD_SEED, fold=fold, method=arm.name,
        family=arm.family, absolute_weight=arm.absolute, uniform_weight=arm.uniform,
        score=score, epochs=epochs, origin=origin, **values)


def evaluate(rt, model, eval_data, arrays, rows, predictions, inputs, arm, folder, seed, fold, origin):
    import numpy as np
    folder.mkdir(parents=True, exist_ok=True)
    values = {r: rt.logits(model, eval_data[r]["features"], next(model.parameters()).device) for r in EVAL_ROLES}
    packed = {}
    for r in EVAL_ROLES:
        packed.update({r + "_" + key: value for key, value in dict(
            logits=values[r], prediction=predictions[r], names=arrays[r]["names"],
            labels=arrays[r]["labels"], paths=arrays[r]["paths"],
            groups=np.array([x["source_group"] for x in rows[r]])).items()})
    metrics_by_score = {}
    for score in arm.scores:
        scores = {r: rt.known_scores(values[r], score) for r in EVAL_ROLES}
        metrics = rt.operating_metrics(scores, predictions, arrays, inputs, .95)
        metrics["evidence_level"] = f"development only; Teacher seed {seed}; not a new backbone repetition per fold"
        metrics.update(teacher_seed=seed, head_seed=HEAD_SEED, fold=fold, method=arm.name, origin=origin)
        rt.write_json(folder / score / "metrics.json", metrics)
        rt.write_json(folder / score / "threshold.json", dict(value=metrics["threshold"],
            source="dev_threshold ID only", target_coverage=.95, quantile_method="linear"))
        metrics_by_score[score] = metrics
        packed.update({r + "_" + score + "_scores": s for r, s in scores.items()})
    rt.save_npz(folder / "dev_scores.npz", packed)
    return metrics_by_score


def train_head(rt, arm, tensors, initial, folder, identity, expected, args, progress, job_index, total_jobs):
    import numpy as np
    import torch
    from weight_method import loss_parts, check_history
    model = rt.LinearHead(768, 36).to(args.device)
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history = []
    path = folder / "latest.pt"
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        ck = rt.load_torch(path)
        if ck["identity"] != identity:
            raise RuntimeError("Resume identity changed; refusing checkpoint: " + str(path))
        model.load_state_dict(ck["state"])
        optimizer.load_state_dict(ck["optimizer"])
        history = ck["history"]
        if ck["epoch"] != len(history) or len(history) > args.epochs:
            raise RuntimeError("Resume history/epoch mismatch")
        check_history(history, expected, len(history))
        print(f"RESUME {arm.name}: {len(history)}/{args.epochs} epochs", flush=True)
    xi, yi, xa, weights, names = tensors
    steps = (len(xi) + args.batch_size - 1) // args.batch_size
    fields = dict(teacher_seed=identity["teacher_seed"], fold=identity["fold"], method=arm.name,
                  job=job_index + 1, total_new_jobs=total_jobs)
    for epoch in range(len(history), args.epochs):
        began = tick = time.monotonic()
        ids, aux = rt.paired_orders(len(xi), names, epoch, args.batch_size, HEAD_SEED)
        stream = dict(id_order_sha256=rt.digest(ids.tolist()), aux_order_sha256=rt.digest(aux.tolist()),
                      optimizer_steps=(epoch + 1) * steps)
        if expected is not None:
            if any(stream[k] != expected[epoch][k] for k in stream):
                raise RuntimeError("Sample stream changed before optimization")
        sums = np.zeros(7, dtype=np.float64)
        model.train()
        for step in range(steps):
            ix = torch.as_tensor(ids[step * args.batch_size:(step + 1) * args.batch_size], device=args.device)
            ax = torch.as_tensor(aux[step * args.batch_size:(step + 1) * args.batch_size], device=args.device)
            li, la, diag = loss_parts(model(xi[ix]), yi[ix], model(xa[ax]), weights, arm)
            loss = li + la  # Historical grouping; do not reassociate the weighted auxiliary terms.
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Missing/nonfinite gradients")
            optimizer.step()
            values = (loss, li, la, diag["absolute_raw"], diag["uniform_raw"],
                      diag["absolute_logit_gradient"], diag["uniform_logit_gradient"])
            sums += np.array([float(v.detach()) for v in values])
            if time.monotonic() - tick >= 15:
                progress.update("training_batch", **fields, epoch=epoch + 1, epochs=args.epochs,
                                batch=step + 1, batches=steps)
                tick = time.monotonic()
        keys = ("loss", "id_loss", "aux_loss", "absolute_raw", "uniform_raw",
                "absolute_logit_gradient", "uniform_logit_gradient")
        record = dict(epoch=epoch + 1, seconds=time.monotonic() - began, **stream,
                      **{k: float(v / steps) for k, v in zip(keys, sums)})
        history.append(record)
        ck = dict(identity=identity, state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                  optimizer=optimizer.state_dict(), epoch=epoch + 1, history=history)
        rt.save_torch(path, ck)
        if epoch + 1 == args.epochs:
            rt.save_torch(folder / f"epoch_{args.epochs:02d}.pt", ck)
        rt.write_json(folder / "history.json", history)
        complete, total = job_index * args.epochs + epoch + 1, total_jobs * args.epochs
        seconds = float(np.mean([h["seconds"] for h in history[-5:]]))
        progress.update("training_epoch", **fields, epoch=epoch + 1, epochs=args.epochs,
                        completed_epochs=complete, total_epochs=total, percent=round(100 * complete / total, 2),
                        training_eta_seconds=round(seconds * (total - complete), 1),
                        id_loss=record["id_loss"], aux_loss=record["aux_loss"])
        print(f"[HEAD {job_index+1}/{total_jobs}] seed={identity['teacher_seed']} {identity['fold']} {arm.name} "
              f"epoch={epoch+1}/{args.epochs} total={100*complete/total:.1f}% train-ETA={seconds*(total-complete)/60:.1f}min", flush=True)
    check_history(history, expected, args.epochs)
    model.eval()
    return model, history


def aggregate(rows, keys):
    import numpy as np
    result = []
    groups = sorted({tuple(r[k] for k in keys) for r in rows})
    for group in groups:
        selected = [r for r in rows if tuple(r[k] for k in keys) == group]
        out = dict(zip(keys, group), n_seed_folds=len(selected))
        for key in METRICS:
            a = np.array([float(r[key]) for r in selected])
            out[key + "_mean"] = float(a.mean())
            out[key + "_sample_sd"] = float(a.std(ddof=1)) if len(a) > 1 else 0.
        result.append(out)
    return result


def render(rt, out, rows, mode):
    from weight_spec import BY_NAME
    rt.write_csv(out / "summary.csv", rows)
    rt.write_csv(out / "weight_summary.csv", aggregate(rows, ("method", "score")))
    rt.write_csv(out / "teacher_summary.csv", aggregate(rows, ("teacher_seed", "method", "score")))
    lookup = {(r["teacher_seed"], r["fold"], r["method"], r["score"]): r for r in rows}
    pairs = []
    for row in rows:
        arm = BY_NAME[row["method"]]
        centers = [("ovr_abs020_uni050", "ovr")]
        if arm.family == "oe":
            centers.append(("oe_uni050", row["score"]))
        if arm.name == "ovr_abs040_uni000":
            centers.append(("ovr_abs020_uni000", "ovr"))
        for center, score in centers:
            ref = lookup.get((row["teacher_seed"], row["fold"], center, score))
            if ref is None or (center, score) == (row["method"], row["score"]):
                continue
            pairs.append(dict(teacher_seed=row["teacher_seed"], fold=row["fold"], method=row["method"],
                score=row["score"], reference=center, reference_score=score,
                **{key + "_delta": float(row[key]) - float(ref[key]) for key in METRICS}))
    if pairs:
        rt.write_csv(out / "paired_deltas.csv", pairs)
    decision = dict(stage="development_weight_sensitivity", mode=mode,
        final_test_read=False, v24_read=False, backbone_trained=False,
        automatically_promoted=False, next_step="TECHNICAL_ONLY" if mode != "full" else "REVIEW_WEIGHTS_AND_DATA_AUDIT_BEFORE_FREEZE",
        caveats=["Six seed-fold cells are dependent, not six independent replications.",
                 "Stronger absolute-only control is NOT declared gradient-matched.",
                 "No automatic best-weight selection or final-data evaluation."])
    rt.write_json(out / "decision.json", decision)
    lines = ["# 损失权重与匹配OE补充（仅开发集）", "", f"运行模式：{mode}。完整运行应为42个新小头，18个历史头回放，78条评分记录。",
        "主线配置不自动改变。smoke仅验证技术流程，不作性能结论；replay只核对历史中心点，不训练。", "",
        "|方法|分数|单元数|FAR↓|AUROC↑|FPR95-ID↓|K+1 F1↑|ID接受|尾类接受|", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aggregate(rows, ("method", "score")):
        lines.append(f"|{r['method']}|{r['score']}|{r['n_seed_folds']}|{r['macro_far_mean']:.4f}|{r['macro_auroc_mean']:.4f}|"
                     f"{r['fpr_id_at_ood95_mean']:.4f}|{r['macro_f1_k1_mean']:.4f}|{r['id_acceptance_mean']:.4f}|{r['tail_acceptance_mean']:.4f}|")
    lines += ["", "每种分数仅用dev_threshold-ID拟合95%经验接受目标；实际评价覆盖不保证95%。",
        "FPR95-ID指OOD检出率至少95%时的ID误拒；另报匹配评价ID95的macro FAR作为离线诊断，不能替代部署阈值。",
        "weight_summary.csv为描述性均值/SD，teacher_summary.csv按独立Teacher分开，paired_deltas.csv保留每个配对差值。",
        "训练历史含批平均前的每样本辅助logit梯度范数；它不是模型参数梯度范数，也不证明严格强度匹配。",
        "标准辅助池不变；没有图片增强重提取、骨干更新、正式Threshold-ID/Test-ID/Test-OOD或v24评分。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    import numpy as np
    import torch
    from weight_runtime import runtime, parent_audit
    rt = runtime()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. CPU is supported only for check/smoke.")
    if args.mode not in ("check", "smoke") and args.device == "cpu":
        raise RuntimeError("Use CUDA for full training or strict historical replay")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight = rt.Progress(ROOT / "preflight")
        with preflight.heartbeat("preflight_pinned_inputs_no_final_scoring"):
            inputs = rt.BaselineInputs()
            reference_hashes = parent_audit()
            reference_hashes.update(inputs.origin_hashes)
        preflight.update("preflight_complete", status="complete", final_test_read=False, v24_read=False)
        if args.mode == "check":
            inputs.verify_unchanged()
            print("CHECK OK: pinned two-Teacher development data; 42 new heads; centers reusable; final roles CLOSED", flush=True)
            return
        if shutil.disk_usage(PROJECT).free < 1_000_000_000:
            raise RuntimeError("Need 1 GB free; no historical data/results will be deleted")
        args.epochs, args.batch_size = (2, 32) if args.mode == "smoke" else (50, 256)
        seeds, folds = ((2027,), ("fold1",)) if args.mode == "smoke" else (SEEDS, FOLDS)
        arms = tuple(a for a in ARMS if a.replay) if args.mode == "replay" else ARMS
        total_jobs = len(seeds) * len(folds) * (len(arms) if args.mode == "smoke" else sum(not a.replay for a in arms))
        protocol = dict(version="weight-sensitivity-v1", date="2026-11-13", mode=args.mode,
            seeds=list(seeds), folds=list(folds), head_seed=HEAD_SEED, arms=serializable_arms(),
            epochs=args.epochs, batch_size=args.batch_size, lr=.001, weight_decay=.01,
            feature_route="12 normalized CLS equal mean times original final CLS norm",
            threshold="per method/score dev_threshold-ID 5% empirical quantile, linear interpolation",
            final_test_read=False, v24_read=False, backbone_trained=False,
            new_training_jobs=total_jobs, source_hashes=snapshot_sources(inputs, rt),
            reference_hashes=reference_hashes, torch_version=str(torch.__version__),
            numpy_version=np.__version__, device=args.device,
            gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None)
        prefix = "" if args.mode == "full" else args.mode + "_"
        out = ROOT / (prefix + digest(protocol)[:16])
        out.mkdir(exist_ok=True)
        rt.freeze_json(out / "protocol.json", protocol)
        rt.write_json(pointer(args.mode), dict(output=str(out), pid=os.getpid()))
        if (out / "COMPLETE.json").exists():
            verify_output(out)
            print("ALREADY COMPLETE AND VERIFIED", out, flush=True)
            return
        progress, table, job_index = rt.Progress(out), [], 0
        try:
            for seed in seeds:
                with progress.heartbeat("load_development_caches", teacher_seed=seed, total_new_jobs=total_jobs):
                    parents, views, banks, audit = rt.load_development(inputs, seed, args.mode == "smoke", progress)
                rt.write_json(out / f"seed{seed}_cache_audit.json", audit)
                initial = inputs.by_seed[seed].base.ck["teacher_head"]
                teacher = rt.LinearTeacher(initial, args.device)
                for fold in folds:
                    data, arrays, rows, audit = rt.prepare_fold(inputs, seed, parents, banks, fold, args.mode == "smoke")
                    guard_roles(data, arrays)
                    folder = out / f"seed{seed}" / fold
                    rt.write_json(folder / "data_audit.json", audit)
                    train = {r: rt.equal_view(a, banks, views) for r, a in data.items()}
                    evaluation = {r: rt.equal_view(a, banks, views) for r, a in arrays.items()}
                    predictions = {r: rt.logits(teacher, arrays[r]["features"], args.device).argmax(1) for r in EVAL_ROLES}
                    tensors = (torch.as_tensor(train["train_id"]["features"], device=args.device),
                        torch.as_tensor(train["train_id"]["labels"], dtype=torch.long, device=args.device),
                        torch.as_tensor(train["train_aux"]["features"], device=args.device),
                        rt.sqrt_inverse_weights(train["train_id"]["labels"], 36, args.device), train["train_aux"]["names"])
                    center_history = None
                    for arm in arms:
                        target = folder / arm.name
                        origin = "new_50epoch_development_head"
                        if arm.replay and args.mode != "smoke":
                            checkpoint, old_metrics = reference_files(seed, fold, arm)
                            ck = require_replay_checkpoint(rt, checkpoint, seed, fold, arm)
                            if center_history is None:
                                center_history = ck["history"]
                            from weight_method import check_history
                            check_history(ck["history"], center_history, 50)
                            if ck.get("initial_sha256", rt.tensor_digest(initial)) != rt.tensor_digest(initial):
                                raise RuntimeError("Historical Teacher initializer changed")
                            model = rt.LinearHead(768, 36).to(args.device)
                            model.load_state_dict(ck["state"])
                            model.eval()
                            origin = "strict_historical_checkpoint_replay"
                        else:
                            identity = dict(run_hash=digest(protocol), teacher_seed=seed, fold=fold,
                                method=arm.name, family=arm.family, absolute_weight=arm.absolute,
                                uniform_weight=arm.uniform, initial_sha256=rt.tensor_digest(initial),
                                head_seed=HEAD_SEED, batch_size=args.batch_size, epochs=args.epochs)
                            model, history = train_head(rt, arm, tensors, initial, target, identity,
                                center_history, args, progress, job_index, total_jobs)
                            job_index += 1
                            if center_history is None:
                                center_history = history
                            if args.mode == "smoke":
                                origin = "technical_smoke_only"
                        with progress.heartbeat("evaluate_development_only", teacher_seed=seed, fold=fold, method=arm.name):
                            metrics = evaluate(rt, model, evaluation, arrays, rows, predictions, inputs,
                                               arm, target, seed, fold, origin)
                        if arm.replay and args.mode != "smoke":
                            checks = {s: metric_parity(metrics[s], read_json(old_metrics[s])) for s in arm.scores}
                            rt.write_json(target / "replay_audit.json", dict(checkpoint=str(checkpoint),
                                checkpoint_sha256=sha(checkpoint), maximum_metric_tolerance=1e-9, deltas=checks))
                            print(f"REPLAY PASS seed={seed} {fold} {arm.name}", flush=True)
                        for score, m in metrics.items():
                            table.append(metric_row(seed, fold, arm, score, m, origin, args.epochs))
                        rt.write_csv(out / "summary.csv", table)
                        del model
                    del tensors, train, evaluation, data, arrays
                    torch.cuda.empty_cache()
                del teacher, parents, views, banks
                with progress.heartbeat("verify_immutable_inputs", teacher_seed=seed):
                    inputs.verify_unchanged()
            expected_rows = len(seeds) * len(folds) * sum(len(a.scores) for a in arms)
            if len(table) != expected_rows or job_index != total_jobs:
                raise RuntimeError("Incomplete matrix")
            render(rt, out, table, args.mode)
            for path, expected in reference_hashes.items():
                if sha(path) != expected:
                    raise RuntimeError("Read-only reference changed: " + path)
            with progress.heartbeat("hash_completed_artifacts"):
                artifacts = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
                    if p.is_file() and not p.name.endswith(".partial")
                    and p.name not in ("progress.json", "COMPLETE.json", "FAILED.json")}
            # Progress is volatile. Finalize it BEFORE COMPLETE and never include it in the artifact lock.
            progress.update("complete", status="complete", percent=100., rows=len(table), new_heads_trained=job_index,
                            total_new_jobs=total_jobs, final_test_read=False, v24_read=False)
            rt.write_json(out / "COMPLETE.json", dict(status="weight_sensitivity_complete", mode=args.mode,
                protocol_sha256=sha(out / "protocol.json"), rows=len(table), new_heads_trained=job_index,
                final_test_read=False, v24_read=False, backbone_trained=False, artifacts=artifacts,
                volatile_exclusions=["progress.json", "FAILED.json"]))
            verify_output(out)
            print("COMPLETE AND VERIFIED", out, flush=True)
        except BaseException as exc:
            rt.write_json(out / "FAILED.json", dict(error=repr(exc), resumable=True,
                final_test_read=False, v24_read=False, backbone_trained=False))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    for name in ("check-only", "smoke", "replay-only", "status", "verify"):
        modes.add_argument("--" + name, action="store_true")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.status:
        print_status()
        return
    if args.verify:
        kind = next((k for k in ("full", "replay", "smoke") if pointer(k).exists()), None)
        if kind is None:
            raise RuntimeError("No completed run to verify")
        result = verify_output(latest(kind))
        print("VERIFIED", latest(kind), "mode=", result["mode"], flush=True)
        return
    args.mode = "check" if args.check_only else "smoke" if args.smoke else "replay" if args.replay_only else "full"
    run(args)


if __name__ == "__main__":
    main()
