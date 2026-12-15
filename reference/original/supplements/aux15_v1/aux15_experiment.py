#!/usr/bin/env python
"""Development-only Aux-10 versus Aux-15 sensitivity experiment.

This module deliberately does not open Threshold-ID/Test-ID/Test-OOD/v24 images.
It reuses the locked two-seed development features for the original auxiliary
pool and extracts features only for five pre-declared screening-only species.
The experiment is a matched small-head comparison, not a replacement for the
locked main result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / "results/aux15_dev_v1"
DATA_ROOT = PROJECT.parent / "dataset_v23"

# The old modules are intentionally imported as modules, not copied or edited.
for _sub in (
    "sumovr_boundary_v1",
    "submission_baselines_v1",
    "submission_closure_v2",
    "submission_loss_seed3407_v1",
    "equal_confirm_v1",
    "xmix_v1",
):
    sys.path.insert(0, str(PROJECT / "supplements" / _sub))

from p2_inputs import (  # noqa: E402
    BaselineInputs,
    FOLDS,
    SEEDS,
    load_development,
    prepare_fold,
    P1,
)
from confirmation import operating_metrics, paired_orders  # noqa: E402
from mineral_ftof.models import LinearHead, sqrt_inverse_weights  # noqa: E402
from mineral_ftof.ovr import ovr_id_loss  # noqa: E402
from method import auxiliary_loss  # noqa: E402
from xmix_method import LayerCapture, mix  # noqa: E402


SELECTION_NAMESPACE = "aux15-screening-selection-v1"
CAP_NAMESPACE = "aux15-cap-v1"
MAX_PER_CLASS = 150
MIN_CLASS_IMAGES = 150
EXTRA_CLASSES = 5
ARM_NAMES = ("aux10", "aux15")
HEAD_SEED = 3407
TRAIN_ROLES = ("train_id", "train_aux")
ROLES = ("dev_threshold", "dev_id", "dev_ood")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_digest(obj) -> str:
    def default(x):
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)

    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=default)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


class Progress:
    """Small dependency-free progress logger visible with tail -f."""

    def __init__(self, out: Path):
        self.out = out
        self.path = out / "progress.json"
        self.started = time.time()

    def update(self, phase: str, **fields):
        rec = {"phase": phase, "time": time.time(), "elapsed_seconds": time.time() - self.started, **fields}
        write_json(self.path, rec)
        print("[AUX15] " + json.dumps(rec, ensure_ascii=False, sort_keys=True), flush=True)

    @contextmanager
    def heartbeat(self, phase: str, **fields):
        self.update(phase + ":start", **fields)
        try:
            yield
        finally:
            self.update(phase + ":done", **fields)


def subset(a: dict, ix: np.ndarray) -> dict:
    ix = np.asarray(ix, dtype=np.int64)
    return {k: (v[ix] if isinstance(v, np.ndarray) and len(v) == len(a["paths"]) else v)
            for k, v in a.items()}


def concat_arrays(a: dict, b: dict) -> dict:
    keys = set(a) | set(b)
    out = {}
    for k in keys:
        if k not in a or k not in b:
            raise RuntimeError(f"Cannot concatenate mismatched array key: {k}")
        if isinstance(a[k], np.ndarray) and isinstance(b[k], np.ndarray) and a[k].ndim >= 1:
            out[k] = np.concatenate([a[k], b[k]], axis=0)
        else:
            out[k] = a[k]
    return out


def manifest_labels(path: Path) -> set[str]:
    labels = set()
    if not path.exists():
        return labels
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key in ("label", "name", "class", "mineral"):
                if row.get(key):
                    labels.add(row[key])
                    break
    return labels


def choose_extra_rows(inputs: BaselineInputs) -> tuple[list[dict], dict]:
    """Select five screening-only classes by metadata/count, before any score read."""
    forbidden = set(inputs.classes)
    forbidden |= set(sum(inputs.heldouts, []))
    forbidden |= manifest_labels(PROJECT / "manifests/v23_final/fold1.csv")
    forbidden |= manifest_labels(PROJECT / "manifests/v24/fold1.csv")
    # Construction audit for v24 found byte-level overlap between this
    # screening class and Test-OOD/Biotite. It is excluded without reading
    # any Test-OOD image in this experiment.
    known_duplicate_classes = {"Phlogopite": "known v24 audit: 23.75% byte overlap with Test-OOD/Biotite"}
    forbidden |= set(known_duplicate_classes)
    screening = DATA_ROOT / "73minerals_screening"
    candidates = []
    for d in sorted(screening.iterdir()):
        if not d.is_dir() or d.name in forbidden:
            continue
        files = sorted(p for p in d.iterdir() if p.is_file())
        count = len(files)
        # Middle-sized pool: excludes tiny classes and very large classes.
        if MIN_CLASS_IMAGES <= count <= 1000:
            candidates.append((d.name, count, files))
    if len(candidates) < EXTRA_CLASSES:
        raise RuntimeError(f"Only {len(candidates)} eligible screening classes; need {EXTRA_CLASSES}")
    ordered = sorted(candidates, key=lambda q: hashlib.sha256(
        f"{SELECTION_NAMESPACE}:{q[0]}".encode()).digest())
    selected = ordered[:EXTRA_CLASSES]
    rows = []
    class_audit = []
    for label, available, files in selected:
        picked = sorted(files, key=lambda p: hashlib.sha256(
            f"{CAP_NAMESPACE}:{p.relative_to(DATA_ROOT).as_posix()}".encode()).digest())[:MAX_PER_CLASS]
        class_audit.append(dict(label=label, available=available, selected=len(picked), cap=MAX_PER_CLASS))
        for p in picked:
            rel = p.relative_to(DATA_ROOT).as_posix()
            data = p.read_bytes()
            rows.append(dict(
                role="train_aux_extra", label=label, label_idx=-1, source_group=f"aux15:{label}:{p.stem}",
                relative_path=rel, bytes=len(data), image_sha256=sha256_bytes(data),
            ))
    if len(rows) != EXTRA_CLASSES * MAX_PER_CLASS:
        raise RuntimeError("Aux-15 selected image count is not balanced")
    if len({r["image_sha256"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate bytes inside Aux-15 selected images")
    return rows, dict(namespace=SELECTION_NAMESPACE, cap_namespace=CAP_NAMESPACE,
                      forbidden_label_count=len(forbidden), eligible_candidates=[
                          dict(label=n, available=c) for n, c, _ in candidates],
                      selected_classes=[r["label"] for r in class_audit], classes=class_audit,
                      total_selected=len(rows), source_root=str(screening),
                      excluded_known_duplicate_classes=known_duplicate_classes,
                      min_class_images=MIN_CLASS_IMAGES, max_class_images=1000)


class ExtraImages(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p = DATA_ROOT / r["relative_path"]
        data = p.read_bytes()
        if len(data) != int(r["bytes"]) or sha256_bytes(data) != r["image_sha256"]:
            raise RuntimeError(f"Extra image changed during extraction: {p}")
        with Image.open(__import__("io").BytesIO(data)) as im:
            x = self.transform(im.convert("RGB"))
        return x, r["relative_path"], sha256_bytes(data)


def load_frozen_backbone(inp, device):
    sys.path.insert(0, str(PROJECT / "scripts"))
    from run_pilot import make_extractor
    from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
    model, transform = make_extractor("dinov2_vitb14", device)
    cfg = inp.base.ck["config"]
    blocks = inject_dinov2_qv_lora(model, last_blocks=4, rank=int(cfg["lora_rank"]),
                                   alpha=float(cfg["lora_alpha"]), dropout=float(cfg["lora_dropout"]))
    if blocks != [8, 9, 10, 11]:
        raise RuntimeError(f"Unexpected LoRA placement: {blocks}")
    load_trainable_state_dict(model, inp.base.ck["backbone_trainable"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, transform


def extract_extra(inp, seed: int, rows: list[dict], out: Path, args, progress: Progress) -> dict:
    cache = out / "cache_extra" / f"seed{seed}.npz"
    identity = dict(seed=seed, rows_sha256=stable_digest(rows), n=len(rows), shape=[len(rows), 768],
                    feature="equal_12_layer_normalized_CLS_times_original_final_norm")
    if cache.exists() and (cache.with_suffix(".json")).exists():
        meta = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
        q = np.load(cache, allow_pickle=False)
        if meta != identity:
            raise RuntimeError("Extra feature cache provenance mismatch")
        if not np.array_equal(q["paths"], np.asarray([r["relative_path"] for r in rows])):
            raise RuntimeError("Extra feature cache path mismatch")
        features = q["features"].astype(np.float32, copy=False)
        if features.shape != (len(rows), 768) or not np.isfinite(features).all():
            raise RuntimeError("Invalid extra feature cache")
        progress.update("extra_features_cache_reused", seed=seed, rows=len(rows))
        return dict(features=features, paths=np.asarray([r["relative_path"] for r in rows]),
                    image_sha256=np.asarray([r["image_sha256"] for r in rows]))

    model = capture = None
    try:
        with progress.heartbeat("load_extra_backbone", seed=seed):
            model, transform = load_frozen_backbone(inp, args.device)
            capture = LayerCapture(model)
        dl = DataLoader(ExtraImages(rows, transform), batch_size=args.extract_batch,
                        shuffle=False, num_workers=0, pin_memory=args.device == "cuda")
        chunks, paths, hashes = [], [], []
        for batch, (images, pp, hh) in enumerate(dl, 1):
            _, unit, norm = capture(images.to(args.device, non_blocking=True))
            f = mix(unit.cpu().numpy(), np.ones(12) / 12, norm.cpu().numpy())
            chunks.append(f); paths.extend(pp); hashes.extend(hh)
            progress.update("extra_feature_batch", seed=seed, batch=batch,
                            batches=math.ceil(len(rows) / args.extract_batch), rows_done=len(paths),
                            rows_total=len(rows))
        features = np.concatenate(chunks).astype(np.float32, copy=False)
        expected_paths = np.asarray([r["relative_path"] for r in rows])
        expected_hashes = np.asarray([r["image_sha256"] for r in rows])
        if not np.array_equal(np.asarray(paths), expected_paths) or not np.array_equal(np.asarray(hashes), expected_hashes):
            raise RuntimeError("Extra extraction order/hash mismatch")
        if features.shape != (len(rows), 768) or not np.isfinite(features).all():
            raise RuntimeError("Invalid extracted extra features")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, features=features, paths=expected_paths, image_sha256=expected_hashes)
        write_json(cache.with_suffix(".json"), identity)
        return dict(features=features, paths=expected_paths, image_sha256=expected_hashes)
    finally:
        if capture is not None:
            capture.close()
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def equal_view(a: dict, banks: dict, views: dict) -> dict:
    paths = [str(p) for p in a["paths"]]
    for role, bank in banks.items():
        if all(p in bank["lookup"] for p in paths):
            ix = np.asarray([bank["lookup"][p] for p in paths], dtype=np.int64)
            feat = views[role][ix]
            if feat.shape != (len(paths), 768) or not np.isfinite(feat).all():
                raise RuntimeError("Invalid equal feature view")
            return {**a, "features": feat}
    raise RuntimeError("Feature request outside locked development bank")


def cap_aux(a: dict, smoke: bool) -> dict:
    take_per = 4 if smoke else MAX_PER_CLASS
    selected = []
    for name in sorted(np.unique(a["names"]).tolist()):
        ix = np.flatnonzero(a["names"] == name)
        order = sorted(ix.tolist(), key=lambda i: hashlib.sha256(
            f"{CAP_NAMESPACE}:{a['paths'][i]}".encode()).digest())
        selected.extend(order[:min(take_per, len(order))])
    if not selected:
        raise RuntimeError("Empty auxiliary training pool")
    return subset(a, np.asarray(selected, dtype=np.int64))


def extra_array(rows: list[dict], features: np.ndarray, smoke: bool) -> dict:
    if smoke:
        keep = []
        for label in sorted({r["label"] for r in rows}):
            ix = [i for i, r in enumerate(rows) if r["label"] == label]
            keep.extend(ix[:4])
        rows = [rows[i] for i in keep]
        features = features[np.asarray(keep)]
    return dict(features=np.asarray(features, dtype=np.float32),
                labels=np.full(len(rows), -1, dtype=np.int64),
                paths=np.asarray([r["relative_path"] for r in rows]),
                names=np.asarray([r["label"] for r in rows]))


def train_head(arm: str, data: dict, initial: dict, out: Path, token: str,
               fold: str, seed: int, args, progress: Progress, job_index: int):
    out.mkdir(parents=True, exist_ok=True)
    model = LinearHead(768, 36).to(args.device)
    model.load_state_dict(initial)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    identity = dict(run_hash=token, arm=arm, fold=fold, teacher_seed=seed, head_seed=HEAD_SEED,
                    epochs=args.epochs, batch_size=args.batch_size, max_per_class=MAX_PER_CLASS)
    history, first = [], 0
    if (out / "latest.pt").exists():
        ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
        if any(ck.get(k) != v for k, v in identity.items()):
            raise RuntimeError("Aux-15 checkpoint provenance mismatch")
        model.load_state_dict(ck["state"]); opt.load_state_dict(ck["optimizer"])
        history, first = ck["history"], ck["epoch"]
    xi = torch.as_tensor(data["train_id"]["features"], dtype=torch.float32, device=args.device)
    yi = torch.as_tensor(data["train_id"]["labels"], dtype=torch.long, device=args.device)
    xa = torch.as_tensor(data["train_aux"]["features"], dtype=torch.float32, device=args.device)
    weights = sqrt_inverse_weights(data["train_id"]["labels"], 36, args.device)
    steps = math.ceil(len(xi) / args.batch_size)
    spec = dict(name="sum_uniform", weight=.2, relative="uniform", beta=.5, mining=False)
    for epoch in range(first, args.epochs):
        begin = time.monotonic()
        ids, aux = paired_orders(len(xi), data["train_aux"]["names"], epoch, args.batch_size, HEAD_SEED)
        sums = np.zeros(3, dtype=np.float64); model.train()
        for step in range(steps):
            ix = torch.as_tensor(ids[step * args.batch_size:(step + 1) * args.batch_size], device=args.device)
            ax = torch.as_tensor(aux[step * args.batch_size:(step + 1) * args.batch_size], device=args.device)
            li = ovr_id_loss(model(xi[ix]), yi[ix], weights)
            la, _ = auxiliary_loss(model(xa[ax]), spec, .05)
            loss = li + la
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Aux-15 loss")
            opt.zero_grad(set_to_none=True); loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Missing/nonfinite Aux-15 gradient")
            opt.step()
            sums += [float(loss.detach()), float(li.detach()), float(la.detach())]
        rec = dict(epoch=epoch + 1, loss=float(sums[0] / steps), id_loss=float(sums[1] / steps),
                   aux_loss=float(sums[2] / steps), seconds=time.monotonic() - begin,
                   optimizer_steps=(epoch + 1) * steps,
                   id_order_sha256=stable_digest(ids.tolist()), aux_order_sha256=stable_digest(aux.tolist()),
                   arm=arm, seed=seed, fold=fold)
        history.append(rec)
        torch.save(dict(**identity, state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                        optimizer=opt.state_dict(), history=history, epoch=epoch + 1), out / "latest.pt")
        write_json(out / "history.json", history)
        complete = job_index * args.epochs + epoch + 1
        total = len(SEEDS) * len(FOLDS) * len(ARM_NAMES) * args.epochs
        eta = float(np.mean([r["seconds"] for r in history[-3:]])) * max(total - complete, 0)
        progress.update("head_epoch", epochs=args.epochs, completed_epochs=complete, total_epochs=total,
                        percent=round(100 * complete / total, 2), eta_seconds=round(eta, 1), **rec)
    return model, history


def result_row(seed, fold, arm, m):
    return dict(seed=seed, fold=fold, method=arm, macro_far=m["macro_far"],
                macro_auroc=m["macro_auroc"], macro_f1_k1=m["macro_f1_k1"],
                id_acceptance=m["id_acceptance"], tail_acceptance=m["id_groups_macro"]["tail"]["acceptance"],
                tail_correct_accepted=m["id_groups_macro"]["tail"]["correct_and_accepted"],
                threshold=m["threshold"], train_aux_rows=m.get("train_aux_rows", ""),
                evidence_level=m.get("evidence_level", "development"))


def run_pair(inputs, seed, parents, views, banks, extra_rows, extra_features,
             fold, args, out, token, table, progress, job_index):
    data, arrays, rows, audit = prepare_fold(inputs, seed, parents, banks, fold, args.smoke)
    # The held-out two auxiliary species remain excluded. Only the cap changes.
    current_aux = cap_aux(equal_view(data["train_aux"], banks, views), args.smoke)
    extra = extra_array(extra_rows, extra_features, args.smoke)
    initial = inputs.by_seed[seed].base.ck["teacher_head"]
    train_id = equal_view(data["train_id"], banks, views)
    teacher = LinearHead(768, 36).to(args.device); teacher.load_state_dict(initial); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    pred = {}
    with torch.inference_mode():
        for r, a in arrays.items():
            z = teacher(torch.as_tensor(a["features"], dtype=torch.float32, device=args.device))
            pred[r] = z.argmax(1).cpu().numpy()
    for arm_index, arm in enumerate(ARM_NAMES):
        aux = current_aux if arm == "aux10" else concat_arrays(current_aux, extra)
        train_data = {"train_id": train_id, "train_aux": aux}
        folder = out / fold / f"seed{seed}" / arm
        model, history = train_head(arm, train_data, initial, folder, token, fold, seed,
                                    args, progress, job_index * len(ARM_NAMES) + arm_index)
        ev = {r: equal_view(a, banks, views) for r, a in arrays.items()}
        with torch.inference_mode():
            z = {r: model(torch.as_tensor(a["features"], dtype=torch.float32, device=args.device)).cpu().numpy()
                for r, a in ev.items()}
        scores = {r: (1.0 / (1.0 + np.exp(-z[r]))).max(1).astype(float) for r in ROLES}
        m = operating_metrics(scores, pred, arrays, inputs, .95)
        m.update(method=arm, teacher_seed=seed, added_classes=([] if arm == "aux10" else [r["label"] for r in extra_rows]),
                 train_aux_rows=int(len(aux["paths"])), train_aux_classes=sorted(set(aux["names"].tolist())),
                 evidence_level="development-only; original roles frozen; no final/v24 read")
        write_json(folder / "metrics.json", m)
        np.savez_compressed(folder / "dev_scores.npz", **{
            **{r + "_scores": scores[r] for r in ROLES},
            **{r + "_prediction": pred[r] for r in ROLES},
            **{r + "_paths": arrays[r]["paths"] for r in ROLES},
            **{r + "_names": arrays[r]["names"] for r in ROLES},
        })
        write_json(folder / "data_audit.json", {**audit, "arm": arm, "train_aux_cap": MAX_PER_CLASS,
                                                  "extra_classes": m["added_classes"]})
        table.append(result_row(seed, fold, arm, m)); write_csv(out / "summary.csv", table)
        progress.update("fold_arm_complete", seed=seed, fold=fold, arm=arm,
                        macro_far=round(m["macro_far"], 6), macro_auroc=round(m["macro_auroc"], 6),
                        macro_f1_k1=round(m["macro_f1_k1"], 6), id_acceptance=round(m["id_acceptance"], 6))
        del model
    del teacher


def render_report(out: Path, table: list[dict], selection: dict, args):
    lines = ["# Aux-10 vs Aux-15：辅助矿物数量敏感性实验", "",
             "仅开发集、冻结 DINOv2+LoRA 表示和原始角色；未读取正式 Test-OOD/v24。",
             "Aux-10 为每个未被当前 fold 留作 dev_ood 的原始 Train-OOD 类最多 150 张；Aux-15 在相同协议上增加 5 个筛选池类别，每类 150 张。", "",
             "## 固定选择", "", "```json", json.dumps(selection, ensure_ascii=False, indent=2), "```", "",
             "## 训练与评估", "", "- 两个教师种子 2027/3407、三个 fold、两个匹配头：sum_uniform（ID OvR + 0.2 softplus absolute + 0.5 uniform relative）。",
             "- DINOv2-B/14、最后四个 block Q/V LoRA、等权 12 层特征；原始开发缓存不重算。",
             "- 阈值只在每个方法自己的 dev_threshold-ID 上拟合 95% 覆盖；指标只读 dev_id/dev_ood。",
             "- 该实验用于回答“辅助类别增加是否改善”，不是重新选择最终 Test-OOD 阈值。", "",
             "|seed|fold|方法|macro FAR↓|AUROC↑|K+1 F1↑|ID接受率|尾类接受率|辅助行数|", "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        lines.append(f"|{r['seed']}|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|{r.get('train_aux_rows','')}|")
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
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--status", action="store_true")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--extract-batch", type=int, default=64)
    args = ap.parse_args()
    if args.status:
        status(); return
    args.epochs = args.epochs or (1 if args.smoke else 25)
    args.batch_size = args.batch_size or (32 if args.smoke else 256)
    if not args.smoke and args.device != "cuda":
        raise RuntimeError("Full Aux-15 run requires CUDA; use --smoke for CPU diagnostics")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print("PREFLIGHT Aux-15: locked development roles only; no final/v24 read", flush=True)
    inputs = BaselineInputs()
    extra_rows, selection = choose_extra_rows(inputs)
    active_extra_rows = extra_rows
    if args.smoke:
        keep = []
        for label in selection["selected_classes"]:
            ix = [i for i, r in enumerate(extra_rows) if r["label"] == label]
            keep.extend(ix[:4])
        active_extra_rows = [extra_rows[i] for i in keep]
        selection["smoke_rows"] = len(active_extra_rows)
    protocol = dict(version="aux15-dev-v1", smoke=args.smoke, seeds=list(SEEDS), folds=list(FOLDS), arms=list(ARM_NAMES),
                    epochs=args.epochs, batch_size=args.batch_size, extract_batch=args.extract_batch,
                    max_per_class=MAX_PER_CLASS, extra_selection=selection, final_test_read=False,
                    v24_read=False, backbone_trained=False, threshold_fit="dev_threshold-ID 95% only",
                    loss="OvR ID loss + sum_uniform auxiliary loss", lora="DINOv2-B/14 last 4 block Q/V",
                    parent_results={str(s): str(P1[s]) for s in SEEDS})
    source_paths = [
        HERE / "aux15_experiment.py",
        PROJECT / "src/mineral_ftof/models.py",
        PROJECT / "src/mineral_ftof/ovr.py",
        PROJECT / "src/mineral_ftof/lora.py",
        PROJECT / "supplements/sumovr_boundary_v1/method.py",
        PROJECT / "supplements/xmix_v1/xmix_method.py",
        PROJECT / "scripts/run_pilot.py",
    ]
    protocol["sources"] = {str(p.relative_to(PROJECT)): file_sha(p) for p in source_paths}
    token = stable_digest(protocol)
    ROOT.mkdir(parents=True, exist_ok=True)
    out = ROOT / (("smoke_" if args.smoke else "") + token[:16]); out.mkdir(exist_ok=True)
    write_json(out / "protocol.json", protocol)
    write_json(ROOT / ("LATEST_SMOKE.json" if args.smoke else "LATEST_RUN.json"), {"output": str(out), "pid": os.getpid()})
    progress = Progress(out); progress.update("preflight_complete", selected_classes=selection["selected_classes"], selected_rows=len(extra_rows))
    table = []
    try:
        with progress.heartbeat("extract_or_load_extra_features"):
            extra_by_seed = {}
            # Feature extraction happens once per frozen Teacher seed, then is reused by all folds/arms.
            for seed in SEEDS:
                if args.smoke and seed != SEEDS[0]:
                    # Smoke is intentionally one seed/fold to stay a cheap plumbing test.
                    continue
                extra_by_seed[seed] = extract_extra(inputs.by_seed[seed], seed, active_extra_rows, out, args, progress)
        seed_list = [SEEDS[0]] if args.smoke else list(SEEDS)
        fold_list = [FOLDS[0]] if args.smoke else list(FOLDS)
        for seed_index, seed in enumerate(seed_list):
            with progress.heartbeat("load_locked_development_features", seed=seed):
                parents, views, banks, audit = load_development(inputs, seed, args.smoke, progress)
            # Detect any byte-level overlap between newly selected images and locked development banks.
            old_hashes = set().union(*[set(map(str, b.get("image_sha256", []))) for b in banks.values()])
            if old_hashes & set(r["image_sha256"] for r in extra_rows):
                raise RuntimeError("Aux-15 selected bytes overlap locked development roles")
            for fold_index, fold in enumerate(fold_list):
                run_pair(inputs, seed, parents, views, banks, active_extra_rows,
                         extra_by_seed[seed]["features"], fold, args, out, token,
                         table, progress, seed_index * len(FOLDS) + fold_index)
        if not args.smoke and len(table) != len(SEEDS) * len(FOLDS) * len(ARM_NAMES):
            raise RuntimeError("Incomplete Aux-15 result matrix")
        render_report(out, table, selection, args)
        for rel, expected in protocol["sources"].items():
            if file_sha(PROJECT / rel) != expected:
                raise RuntimeError("Source changed during Aux-15 run: " + rel)
        write_json(out / "decision.json", dict(status="smoke_only" if args.smoke else "development_complete",
                                               matrix_rows=len(table), final_test_read=False, v24_read=False,
                                               next_step="Review Aux-15 deltas before any final evaluation"))
        files = [p for p in out.rglob("*") if p.is_file() and p.name not in ("COMPLETE.json", "FAILED.json")]
        write_json(out / "COMPLETE.json", dict(status="smoke_complete" if args.smoke else "aux15_development_complete",
                                                matrix_rows=len(table), final_test_read=False,
                                                artifacts={str(p.relative_to(out)): file_sha(p) for p in files}))
        progress.update("complete", output=str(out), rows=len(table))
        print("RESULT", out / "REPORT.md", flush=True)
    except BaseException as exc:
        write_json(out / "FAILED.json", {"type": type(exc).__name__, "message": str(exc), "time": time.time()})
        progress.update("failed", error=str(exc)); raise


if __name__ == "__main__":
    main()
