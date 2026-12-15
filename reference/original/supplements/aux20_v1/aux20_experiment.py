#!/usr/bin/env python
"""Incremental Aux-15 versus Aux-20 development experiment.

The first five screening-only classes are exactly the locked Aux-15 selection;
five additional classes are selected by the same metadata-only SHA-256 order
from the remaining safe screening pool. No formal Test-OOD/Test-ID/v24 images
are read.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT / "results/aux20_dev_v1"
sys.path.insert(0, str(PROJECT / "supplements/aux15_v1"))
import aux15_experiment as base  # noqa: E402

from p2_inputs import BaselineInputs, FOLDS, SEEDS, load_development, prepare_fold, P1  # noqa: E402
from mineral_ftof.models import LinearHead  # noqa: E402


OLD_CAP = 150
NEW_CAP = 120
NEW_MIN = 120
TOTAL_NEW = 5
ARM_NAMES = ("aux15", "aux20")


def build_rows(label, files, cap, namespace):
    picked = sorted(files, key=lambda p: base.hashlib.sha256(
        f"{namespace}:{p.relative_to(base.DATA_ROOT).as_posix()}".encode()).digest())[:cap]
    rows = []
    for p in picked:
        rel = p.relative_to(base.DATA_ROOT).as_posix()
        data = p.read_bytes()
        rows.append(dict(role="train_aux_extra", label=label, label_idx=-1,
                         source_group=f"aux20:{label}:{p.stem}", relative_path=rel,
                         bytes=len(data), image_sha256=base.sha256_bytes(data)))
    if len(rows) != cap:
        raise RuntimeError(f"Class {label} has fewer than requested {cap} images")
    return rows


def choose_rows(inputs):
    old_rows, old_selection = base.choose_extra_rows(inputs)
    old_classes = set(old_selection["selected_classes"])
    forbidden = set(inputs.classes) | set(sum(inputs.heldouts, []))
    forbidden |= base.manifest_labels(PROJECT / "manifests/v23_final/fold1.csv")
    forbidden |= base.manifest_labels(PROJECT / "manifests/v24/fold1.csv")
    known_duplicate = {"Phlogopite": "known v24 audit: 23.75% byte overlap with Test-OOD/Biotite"}
    forbidden |= set(known_duplicate)
    screening = base.DATA_ROOT / "73minerals_screening"
    candidates = []
    for d in sorted(screening.iterdir()):
        if not d.is_dir() or d.name in forbidden or d.name in old_classes:
            continue
        files = sorted(p for p in d.iterdir() if p.is_file())
        if NEW_MIN <= len(files) <= 1000:
            candidates.append((d.name, len(files), files))
    ordered = sorted(candidates, key=lambda q: base.hashlib.sha256(
        f"{base.SELECTION_NAMESPACE}:{q[0]}".encode()).digest())
    if len(ordered) < TOTAL_NEW:
        raise RuntimeError(f"Only {len(ordered)} safe remaining classes; need {TOTAL_NEW}")
    selected = ordered[:TOTAL_NEW]
    new_rows = []
    new_audit = []
    for label, available, files in selected:
        rows = build_rows(label, files, NEW_CAP, "aux20-cap-v1")
        new_rows.extend(rows)
        new_audit.append(dict(label=label, available=available, selected=len(rows), cap=NEW_CAP))
    combined = old_rows + new_rows
    if len({r["image_sha256"] for r in combined}) != len(combined):
        raise RuntimeError("Duplicate bytes among Aux-15/Aux-20 screening rows")
    selection = dict(version="aux20-incremental-selection-v1", old_selection=old_selection,
                     new_namespace=base.SELECTION_NAMESPACE, new_cap_namespace="aux20-cap-v1",
                     remaining_candidates=[dict(label=n, available=c) for n, c, _ in ordered],
                     selected_new_classes=[r["label"] for r in new_audit], new_classes=new_audit,
                     total_old=len(old_rows), total_new=len(new_rows), total_aux20=len(combined),
                     old_cap=OLD_CAP, new_cap=NEW_CAP, min_new_class_images=NEW_MIN,
                     excluded_known_duplicate_classes=known_duplicate, source_root=str(screening))
    return old_rows, new_rows, combined, selection


def active_rows(rows, smoke):
    if not smoke:
        return rows
    out = []
    for label in sorted({r["label"] for r in rows}):
        ix = [r for r in rows if r["label"] == label]
        out.extend(ix[:4])
    return out


def row(m, seed, fold, arm):
    return dict(seed=seed, fold=fold, method=arm, macro_far=m["macro_far"],
                macro_auroc=m["macro_auroc"], macro_f1_k1=m["macro_f1_k1"],
                id_acceptance=m["id_acceptance"],
                tail_acceptance=m["id_groups_macro"]["tail"]["acceptance"],
                train_aux_rows=m["train_aux_rows"], threshold=m["threshold"])


def run_pair(inputs, seed, parents, views, banks, old_rows, new_rows, all_rows,
             features, fold, args, out, token, table, progress, job_index):
    data, arrays, _, audit = prepare_fold(inputs, seed, parents, banks, fold, args.smoke)
    current = base.cap_aux(base.equal_view(data["train_aux"], banks, views), args.smoke)
    n_old = len(old_rows)
    old_extra = base.extra_array(old_rows, features[:n_old], args.smoke)
    all_extra = base.extra_array(all_rows, features, args.smoke)
    train_id = base.equal_view(data["train_id"], banks, views)
    teacher = LinearHead(768, 36).to(args.device)
    initial = inputs.by_seed[seed].base.ck["teacher_head"]
    teacher.load_state_dict(initial); teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    pred = {}
    with torch.inference_mode():
        for r, a in arrays.items():
            z = teacher(torch.as_tensor(a["features"], dtype=torch.float32, device=args.device))
            pred[r] = z.argmax(1).cpu().numpy()
    for arm_index, arm in enumerate(ARM_NAMES):
        extra = old_extra if arm == "aux15" else all_extra
        aux = base.concat_arrays(current, extra)
        train_data = {"train_id": train_id, "train_aux": aux}
        folder = out / fold / f"seed{seed}" / arm
        model, _ = base.train_head(arm, train_data, initial, folder, token, fold, seed,
                                   args, progress, job_index * len(ARM_NAMES) + arm_index)
        ev = {r: base.equal_view(a, banks, views) for r, a in arrays.items()}
        with torch.inference_mode():
            z = {r: model(torch.as_tensor(a["features"], dtype=torch.float32,
                                           device=args.device)).cpu().numpy() for r, a in ev.items()}
        scores = {r: (1. / (1. + np.exp(-z[r]))).max(1).astype(float) for r in base.ROLES}
        m = base.operating_metrics(scores, pred, arrays, inputs, .95)
        added = [r["label"] for r in (old_rows if arm == "aux15" else all_rows)]
        m.update(method=arm, teacher_seed=seed, added_classes=added, train_aux_rows=int(len(aux["paths"])),
                 evidence_level="development-only; original roles frozen; no final/v24 read")
        base.write_json(folder / "metrics.json", m)
        np.savez_compressed(folder / "dev_scores.npz", **{
            **{r + "_scores": scores[r] for r in base.ROLES},
            **{r + "_prediction": pred[r] for r in base.ROLES},
            **{r + "_paths": arrays[r]["paths"] for r in base.ROLES},
            **{r + "_names": arrays[r]["names"] for r in base.ROLES},
        })
        base.write_json(folder / "data_audit.json", {**audit, "arm": arm,
                       "old_extra_classes": sorted({r["label"] for r in old_rows}),
                       "new_extra_classes": sorted({r["label"] for r in new_rows})})
        table.append(row(m, seed, fold, arm)); base.write_csv(out / "summary.csv", table)
        progress.update("fold_arm_complete", seed=seed, fold=fold, arm=arm,
                        macro_far=round(m["macro_far"], 6), macro_auroc=round(m["macro_auroc"], 6),
                        macro_f1_k1=round(m["macro_f1_k1"], 6))
        del model
    del teacher


def report(out, table, selection):
    lines = ["# Aux-15 vs Aux-20：增量辅助矿物敏感性实验", "",
             "仅开发集、冻结 DINOv2+LoRA 表示和原始角色；未读取正式 Test-OOD/Test-ID/v24。",
             "Aux-15 使用原先固定的 5 类（每类 150 张），Aux-20 在此基础上增加 5 类（每类 120 张）。", "",
             "## 固定选择", "", "```json", json.dumps(selection, ensure_ascii=False, indent=2), "```", "",
             "## 结果", "", "|seed|fold|方法|macro FAR↓|AUROC↑|K+1 F1↑|ID接受率|尾类接受率|辅助行数|",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        lines.append(f"|{r['seed']}|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|{r['train_aux_rows']}|")
    lines += ["", "新增类别只用于辅助训练；每个 fold 仍保留原有 dev_ood 物种隔离。", "Aux-20 是否优于 Aux-15 应以 6 个配对 seed-fold 单元的平均差异和稳定性判断。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def status():
    for name in ("LATEST_SMOKE.json", "LATEST_RUN.json"):
        p = ROOT / name
        if not p.exists():
            continue
        info = json.loads(p.read_text(encoding="utf-8")); print(name, json.dumps(info, ensure_ascii=False), flush=True)
        out = Path(info["output"])
        for rel in ("progress.json", "FAILED.json", "decision.json", "REPORT.md"):
            if (out / rel).exists():
                print(rel, (out / rel).read_text(encoding="utf-8")[-4000:], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(); mode.add_argument("--smoke", action="store_true"); mode.add_argument("--status", action="store_true")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--extract-batch", type=int, default=64)
    args = ap.parse_args()
    if args.status:
        status(); return
    args.epochs = args.epochs or (1 if args.smoke else 25); args.batch_size = args.batch_size or (32 if args.smoke else 256)
    if not args.smoke and args.device != "cuda":
        raise RuntimeError("Full Aux-20 run requires CUDA")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); torch.backends.cuda.matmul.allow_tf32 = False
    # Reuse the same training implementation but report the incremental arm names and total budget correctly.
    base.ARM_NAMES = ARM_NAMES
    print("PREFLIGHT Aux-20: locked development roles only; no final/v24 read", flush=True)
    inputs = BaselineInputs(); old_rows, new_rows, all_rows, selection = choose_rows(inputs)
    active_old, active_new, active_all = active_rows(old_rows, args.smoke), active_rows(new_rows, args.smoke), active_rows(all_rows, args.smoke)
    source_paths = [HERE / "aux20_experiment.py", PROJECT / "supplements/aux15_v1/aux15_experiment.py",
                    PROJECT / "src/mineral_ftof/models.py", PROJECT / "src/mineral_ftof/ovr.py",
                    PROJECT / "supplements/sumovr_boundary_v1/method.py", PROJECT / "supplements/xmix_v1/xmix_method.py"]
    protocol = dict(version="aux20-dev-v1", smoke=args.smoke, seeds=list(SEEDS), folds=list(FOLDS), arms=list(ARM_NAMES),
                    epochs=args.epochs, batch_size=args.batch_size, extract_batch=args.extract_batch,
                    old_cap=OLD_CAP, new_cap=NEW_CAP, selection=selection, final_test_read=False,
                    v24_read=False, backbone_trained=False, threshold_fit="dev_threshold-ID 95% only",
                    sources={str(p.relative_to(PROJECT)): base.file_sha(p) for p in source_paths},
                    parent_results={str(s): str(P1[s]) for s in SEEDS})
    token = base.stable_digest(protocol); ROOT.mkdir(parents=True, exist_ok=True)
    out = ROOT / (("smoke_" if args.smoke else "") + token[:16]); out.mkdir(exist_ok=True)
    base.write_json(out / "protocol.json", protocol); base.write_json(ROOT / ("LATEST_SMOKE.json" if args.smoke else "LATEST_RUN.json"), {"output": str(out), "pid": os.getpid()})
    progress = base.Progress(out); progress.update("preflight_complete", old_rows=len(active_old), new_rows=len(active_new), total_rows=len(active_all))
    table = []
    try:
        extra_by_seed = {}
        with progress.heartbeat("extract_or_load_extra_features"):
            for seed in ([SEEDS[0]] if args.smoke else SEEDS):
                extra_by_seed[seed] = base.extract_extra(inputs.by_seed[seed], seed, active_all, out, args, progress)
        seed_list = [SEEDS[0]] if args.smoke else list(SEEDS); fold_list = [FOLDS[0]] if args.smoke else list(FOLDS)
        for si, seed in enumerate(seed_list):
            with progress.heartbeat("load_locked_development_features", seed=seed):
                parents, views, banks, _ = load_development(inputs, seed, args.smoke, progress)
            hashes = set().union(*[set(map(str, b.get("image_sha256", []))) for b in banks.values()])
            if hashes & {r["image_sha256"] for r in active_all}:
                raise RuntimeError("Aux-20 selected bytes overlap locked development roles")
            for fi, fold in enumerate(fold_list):
                run_pair(inputs, seed, parents, views, banks, active_old, active_new, active_all,
                         extra_by_seed[seed]["features"], fold, args, out, token, table, progress,
                         si * len(FOLDS) + fi)
        if not args.smoke and len(table) != len(SEEDS) * len(FOLDS) * 2:
            raise RuntimeError("Incomplete Aux-20 result matrix")
        report(out, table, selection)
        for rel, expected in protocol["sources"].items():
            if base.file_sha(PROJECT / rel) != expected:
                raise RuntimeError("Source changed during Aux-20 run: " + rel)
        base.write_json(out / "decision.json", dict(status="smoke_only" if args.smoke else "development_complete", matrix_rows=len(table), final_test_read=False, v24_read=False))
        files = [p for p in out.rglob("*") if p.is_file() and p.name not in ("COMPLETE.json", "FAILED.json")]
        base.write_json(out / "COMPLETE.json", dict(status="smoke_complete" if args.smoke else "aux20_development_complete", matrix_rows=len(table), final_test_read=False, artifacts={str(p.relative_to(out)): base.file_sha(p) for p in files}))
        progress.update("complete", output=str(out), rows=len(table)); print("RESULT", out / "REPORT.md", flush=True)
    except BaseException as exc:
        base.write_json(out / "FAILED.json", {"type": type(exc).__name__, "message": str(exc), "time": time.time()}); progress.update("failed", error=str(exc)); raise


if __name__ == "__main__":
    main()
