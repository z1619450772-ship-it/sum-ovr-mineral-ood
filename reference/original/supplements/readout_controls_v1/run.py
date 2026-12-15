#!/usr/bin/env python3
"""Paired cached development controls for Sum-OvR, with an optional LN probe."""
import argparse
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "results/readout_controls_dev_v1"
sys.path.insert(0, str(PROJECT / "supplements/weight_sensitivity_v1"))
from weight_runtime import runtime
from weight_runner import snapshot_sources, train_head
from weight_spec import Arm, HEAD_SEED, EVAL_ROLES, guard_roles, read_json, sha

import numpy as np
import torch
from torch.nn import functional as F

TEACHER = 3407
FOLDS = ("fold1", "fold2", "fold3")
ROLES = ("train_id", "train_aux", "calibration_id")
METRICS = ("macro_far", "macro_auroc", "macro_far_at_id95_roc", "id_acceptance",
           "fpr_id_at_ood95", "macro_f1_k1", "oscr_v2", "tail_correct_accepted")
FULL = "full_readout"
CONST = "constant_norm"
NO_LN = "no_shared_ln_intermediate"
BACKBONE_SHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"


def alternatives(raw, norm):
    """Bypass the shared LN on intermediate blocks only, not on the last block."""
    if raw.ndim != 3 or raw.shape[1:] != (12, 768):
        raise ValueError("Expected a raw N x 12 x 768 CLS bank")
    h = torch.stack([norm(raw[:, i]) for i in range(12)], dim=1)
    radius = h[:, -1].norm(dim=1)
    if not torch.isfinite(h).all() or torch.any(h.norm(dim=2) <= 1e-8):
        raise RuntimeError("Invalid normalized CLS bank")
    if not torch.isfinite(raw).all() or torch.any(raw[:, :-1].norm(dim=2) <= 1e-8):
        raise RuntimeError("Invalid raw intermediate CLS bank")
    normal = F.normalize(h, dim=2)
    bypass = torch.cat((F.normalize(raw[:, :-1], dim=2), normal[:, -1:]), dim=1)
    return h[:, -1], normal, bypass, radius


def loader_for_raw(inputs, parents, views, banks, args, progress, probe=False):
    from torch.utils.data import DataLoader
    from xmix_cache import CheckedImages, load_backbone
    from xmix_method import mix
    source = inputs.by_seed[TEACHER]
    model, transform = load_backbone(source, args.device)
    values, handles, outputs, radii, audits = [], [], {FULL: {}, NO_LN: {}}, {}, {}
    def hook(_module, _args, out):
        if out.ndim != 3:
            raise RuntimeError("Expected batch/token/channel output")
        values.append(out[:, 0].detach())
    weights = np.full(12, 1 / 12)
    total = sum(min(4, len(parents[r]["paths"])) if probe else len(parents[r]["paths"]) for r in ROLES)
    done, begin = 0, time.monotonic()
    try:
        for block in model.blocks:
            handles.append(block.register_forward_hook(hook))
        for role in ROLES:
            base = parents[role]
            limit = min(4, len(base["paths"])) if probe else len(base["paths"])
            paths = base["paths"][:limit]
            row_of = {r["relative_path"]: r for r in source.base.rows[role]}
            rows = [row_of[str(p)] for p in paths]
            prefix = {"train_id": "ID/", "calibration_id": "ID/", "train_aux": "Train_OOD/"}[role]
            if any(row["role"] != role or not row["relative_path"].startswith(prefix)
                   or ".." in Path(row["relative_path"]).parts for row in rows):
                raise RuntimeError("Forbidden image role/path; no formal roles allowed")
            loader = DataLoader(CheckedImages(rows, transform), batch_size=args.extract_batch,
                                shuffle=False, num_workers=0 if probe else args.workers,
                                pin_memory=args.device.startswith("cuda"))
            for result in outputs.values():
                result[role] = np.empty((limit, 768), np.float32)
            radii[role] = np.empty(limit, np.float32)
            offset, max_error, rel_error, tick = 0, 0., 0., time.monotonic()
            with torch.inference_mode():
                for x, hashes in loader:
                    values.clear()
                    final = model(x.to(args.device, non_blocking=True))
                    if len(values) != 12:
                        raise RuntimeError("Incomplete block readout")
                    last, normal, bypass, radius = alternatives(torch.stack(values, dim=1), model.norm)
                    if not torch.allclose(last, final, atol=2e-5, rtol=2e-5):
                        raise RuntimeError("Last CLS is not the original model readout")
                    radius = radius.cpu().numpy()
                    replay = mix(normal.cpu().numpy(), weights, radius)
                    stop = offset + len(x)
                    ref = views[role][offset:stop]
                    max_error = max(max_error, float(np.abs(replay - ref).max()))
                    rel_error = max(rel_error, float(np.max(np.linalg.norm(replay-ref, axis=1)
                                      / np.maximum(np.linalg.norm(ref, axis=1), 1e-8))))
                    if not np.array_equal(np.asarray(hashes), banks[role]["image_sha256"][offset:stop]):
                        raise RuntimeError(f"Cached image-byte mismatch in {role}")
                    # Diagnostic across extraction sessions, not a parity claim. Never mix
                    # cached detector features into a freshly extracted LN comparison.
                    if not np.isfinite(replay).all() or rel_error > .005:
                        raise RuntimeError(f"Unexpected cached feature divergence in {role}: {rel_error}")
                    outputs[FULL][role][offset:stop] = replay
                    outputs[NO_LN][role][offset:stop] = mix(bypass.cpu().numpy(), weights, radius)
                    radii[role][offset:stop] = radius
                    offset = stop
                    done += len(x)
                    if time.monotonic() - tick >= 15 or stop == limit:
                        rate = done / max(time.monotonic() - begin, 1e-9)
                        progress.update("extract_development", role=role, images_done=done, images_total=total,
                                        eta_seconds=round((total - done) / rate, 1))
                        print(f"[EXTRACT] {role} {done}/{total}; ETA {(total-done)/rate/60:.1f} min", flush=True)
                        tick = time.monotonic()
            if offset != limit or any(not np.isfinite(result[role]).all() for result in outputs.values()):
                raise RuntimeError("Incomplete optional readout features")
            audits[role] = dict(rows=limit, exact_byte_match=True,
                                cache_max_abs=max_error, cache_max_relative_l2=rel_error)
            print(f"[REPLAY] {role}: {limit} images, max abs {max_error:.6g}, "
                  f"max relative L2 {rel_error:.6g}", flush=True)
        return outputs, radii, audits
    finally:
        for handle in handles:
            handle.remove()
        values.clear()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run(args, rt, inputs, out, protocol):
    progress = rt.Progress(out)
    smoke = args.mode == "smoke"
    check = args.mode == "check"
    with progress.heartbeat("load_locked_development_features", teacher_seed=TEACHER):
        parents, views, banks, audit = rt.load_development(inputs, TEACHER, smoke or check, progress)
    if set(parents) != set(ROLES):
        raise RuntimeError("Unexpected feature roles")
    if check:
        for fold in FOLDS:
            data, arrays, _, _ = rt.prepare_fold(inputs, TEACHER, parents, banks, fold, True)
            guard_roles(data, arrays)
        if args.try_no_ln:
            loader_for_raw(inputs, parents, views, banks, args, progress, probe=True)
        print("CHECK OK; no head training or formal images", flush=True)
        return
    rt.write_json(out / "input_audit.json", audit)
    features = {FULL: views}
    if args.try_no_ln:
        features, radii, replay_audit = loader_for_raw(inputs, parents, views, banks, args, progress)
        rt.write_json(out / "extraction_audit.json", replay_audit)
    else:
        radii = {r: np.linalg.norm(parents[r]["features"], axis=1) for r in ROLES}
    if any(not np.isfinite(v).all() or (v <= 1e-8).any() for v in radii.values()):
        raise RuntimeError("Invalid original last-layer radii")
    train_radius = float(radii["train_id"].mean(dtype=np.float64))
    features[CONST] = {r: features[FULL][r] * (train_radius / radii[r])[:, None] for r in ROLES}
    initial = inputs.by_seed[TEACHER].base.ck["teacher_head"]
    teacher = rt.LinearTeacher(initial, args.device)
    folds = FOLDS[:1] if smoke else FOLDS
    args.epochs, args.batch_size = (2, 32) if smoke else (50, 256)
    total = len(folds) * len(features)
    records, deltas, job = [], [], 0
    for fold in folds:
        data, arrays, _, split = rt.prepare_fold(inputs, TEACHER, parents, banks, fold, smoke)
        guard_roles(data, arrays)
        folder = out / fold
        rt.write_json(folder / "data_audit.json", split)
        prediction = {r: rt.logits(teacher, arrays[r]["features"], args.device).argmax(1) for r in EVAL_ROLES}
        history_ref, baseline = None, None
        for key, feature_view in features.items():
            arm = Arm(key, "ovr", .2, 1.)
            train = {r: rt.equal_view(a, banks, feature_view) for r, a in data.items()}
            evaluation = {r: rt.equal_view(a, banks, feature_view) for r, a in arrays.items()}
            ten = (torch.as_tensor(train["train_id"]["features"], device=args.device),
                   torch.as_tensor(train["train_id"]["labels"], dtype=torch.long, device=args.device),
                   torch.as_tensor(train["train_aux"]["features"], device=args.device),
                   rt.sqrt_inverse_weights(train["train_id"]["labels"], 36, args.device),
                   train["train_aux"]["names"])
            identity = dict(run_hash=rt.digest(protocol), teacher_seed=TEACHER, fold=fold,
                            head_seed=HEAD_SEED, arm=asdict(arm), initial_sha256=rt.tensor_digest(initial))
            head, history = train_head(rt, arm, ten, initial, folder / key, identity, history_ref,
                                       args, progress, job, total)
            if history_ref is None:
                history_ref = history
            score = {r: rt.known_scores(rt.logits(head, evaluation[r]["features"], args.device), "ovr")
                     for r in EVAL_ROLES}
            m = rt.operating_metrics(score, prediction, arrays, inputs, .95)
            metrics = {k: float(m[k]) for k in METRICS if k != "tail_correct_accepted"}
            metrics["tail_correct_accepted"] = float(m["id_groups_macro"]["tail"]["correct_and_accepted"])
            if not np.isfinite(list(metrics.values())).all():
                raise RuntimeError("Nonfinite development metrics")
            row = dict(fold=fold, teacher_seed=TEACHER, head_seed=HEAD_SEED, method=key,
                       threshold=float(m["threshold"]), technical_smoke=smoke, **metrics)
            records.append(row)
            rt.write_json(folder / key / "metrics.json", row)
            if key == FULL:
                baseline = metrics
            else:
                deltas.append(dict(fold=fold, method=key,
                                   **{k + "_delta_pp": 100 * (metrics[k] - baseline[k]) for k in METRICS}))
            rt.write_csv(out / "summary.csv", records)
            if deltas:
                rt.write_csv(out / "paired_deltas.csv", deltas)
            job += 1
            del head, ten, train, evaluation
    inputs.verify_unchanged()
    for source, value in protocol["sources"].items():
        if sha(PROJECT / source) != value:
            raise RuntimeError("Source changed during run")
    rt.write_json(out / "COMPLETE.json", dict(technical_smoke_only=smoke, rows=len(records),
                  final_test_read=False, v24_read=False, frozen_teacher=True,
                  train_id_mean_last_norm=train_radius, artifacts={
                      name: sha(out / name) for name in ("summary.csv", "paired_deltas.csv")}))
    print("COMPLETE:", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "smoke", "run", "status"))
    p.add_argument("--try-no-ln", action="store_true")
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--extract-batch", default=64, type=int)
    p.add_argument("--workers", default=4, type=int)
    args = p.parse_args()
    pointer = ROOT / "LATEST.json"
    if args.mode == "status":
        if not pointer.is_file():
            print("No readout control run yet.")
            return
        out = ROOT / Path(read_json(pointer)["output"]).name
        print(out)
        for n in ("progress.json", "FAILED.json", "COMPLETE.json"):
            if (out / n).is_file():
                print(n, read_json(out / n))
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; use --device cpu only for check/smoke")
    if args.extract_batch < 1 or args.workers < 0 or (args.mode == "run" and args.device != "cuda"):
        p.error("Invalid settings, or full run without CUDA")
    if shutil.disk_usage(PROJECT).free < 400_000_000:
        raise RuntimeError("Need >=400 MB free for logs and new head checkpoints")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rt = runtime()
        inputs = rt.BaselineInputs()
        sources = snapshot_sources(inputs, rt)
        for file in (Path(__file__), PROJECT / "scripts/run_readout_controls.sh"):
            sources[str(file.relative_to(PROJECT))] = sha(file)
        weight_sha = sha(PROJECT / "weights/dinov2_vitb14_pretrain.pth") if args.try_no_ln else None
        if args.try_no_ln and weight_sha != BACKBONE_SHA:
            raise RuntimeError("Unexpected local pretrained DINOv2 weights")
        protocol = dict(mode=args.mode, readout_controls=[FULL, CONST] + ([NO_LN] if args.try_no_ln else []),
                        teacher_seed=TEACHER, head_seed=HEAD_SEED, abs_weight=.2, uni_weight=1.,
                        folds=list(FOLDS[:1] if args.mode == "smoke" else FOLDS), sources=sources,
                        base_weight_sha256=weight_sha, paired_extraction=args.try_no_ln,
                        epochs=2 if args.mode == "smoke" else 50, batch_size=32 if args.mode == "smoke" else 256,
                        origins=inputs.origin_hashes, device=args.device, torch_version=str(torch.__version__),
                        extract_batch=args.extract_batch, workers=args.workers,
                        final_test_read=False, automatic_promotion=False)
        out = ROOT / (args.mode + "_" + rt.digest(protocol)[:16])
        out.mkdir(exist_ok=True)
        rt.freeze_json(out / "protocol.json", protocol)
        if args.mode != "check":
            rt.write_json(pointer, dict(output=str(out), pid=os.getpid()))
        if (out / "COMPLETE.json").is_file():
            for name, value in read_json(out / "COMPLETE.json")["artifacts"].items():
                if sha(out / Path(name).name) != value:
                    raise RuntimeError("Completed metric bundle was modified")
            print("Already completed:", out)
            return
        try:
            run(args, rt, inputs, out, protocol)
        except Exception as err:
            if args.mode != "check":
                rt.write_json(out / "FAILED.json", dict(error=repr(err)))
            raise


if __name__ == "__main__":
    main()
