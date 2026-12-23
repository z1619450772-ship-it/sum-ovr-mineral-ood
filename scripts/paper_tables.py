"""Rebuild the six paper tables and diagnostics from the public release (no images)."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from paper_groups import MAIN, ROOT, SEEDS, build, read_csv, write_csv

RESULTS = ROOT / "results"
DEV = RESULTS / "development"
SCORES = RESULTS / "scores/development"
FAR = "macro_far"
ALIGNED = "macro_far_at_id95_roc"
TAIL = "tail_correct_accepted"
AUC = "macro_auroc"
ID = "id_acceptance"
ARMS = ("ovr_abs020_uni050", "ovr_abs020_uni100", "ovr_abs040_uni050")
BUDGETS = {"bindisc_bce":"binary", "bindisc_mlp36":"binary", "energy_gap2_l010":"energy",
           "imood_logit_adjust_l050":"binary", "sum_ovr":"ovr"}
CONTROLS = ["strong_"+m for m in list(BUDGETS)[:-1]]
METRICS = [FAR, AUC, "oscr_v2", ID, TAIL]


def pct(x):
    return f"{100*float(x):.2f}"


def formal(out):
    with gzip.open(ROOT/"data/manifests/v23.csv.gz", "rt", encoding="utf-8-sig") as f:
        counts = Counter((r["role"], r["label"]) for r in csv.DictReader(f))
    roles = ["train_id", "calibration_id", "threshold_id", "test_id", "train_aux", "ood_test"]
    t1 = []
    for role in roles:
        n = [count for (r, _), count in counts.items() if r == role]
        t1.append(dict(role=role, labels=len(n), photographs=sum(n)))
    write_csv(out/"T1_cohort.csv", t1)
    data = {r["method"]:r for r in read_csv(RESULTS/"metrics/combined_summary.csv")
            if r["scenario"] == "original"}
    comparisons = ["id_msp","id_maxlogit","id_energy","id_knn50","equal_knn50",
                   "id_mahalanobis_lw","equal_mahalanobis_lw","id_vim512",
                   "equal_oe_uni100_msp","equal_oe_uni100_energy",*CONTROLS,MAIN]
    ablations = ["equal_idonly","equal_uniform_only_uni100","equal_sum","last_sum",
                 "last_complete_uni100",MAIN]
    for file, methods in [("T2_comparison", comparisons), ("T3_ablation", ablations)]:
        rows = []
        for name in methods:
            r = data[name]
            assert int(r["teacher_seeds"]) == 2
            rows.append(dict(method=name, **{k+"_"+stat:pct(r[k+"_"+stat])
                         for k in METRICS for stat in ("mean","sd")}))
        write_csv(out/(file+".csv"), rows)


def paired(rows, method):
    pairs = [r for r in rows if r["method"] == method]
    keys = {(int(r["teacher_seed"]),r["fold"]) for r in pairs}
    if len(pairs) != 10 or keys != {(s,f"fold{f}") for s in SEEDS for f in range(1,6)}:
        raise ValueError(f"Missing or duplicate folds: {method}")
    return pairs


def summarize(rows, keys):
    return {k:pct(mean(float(r[k]) for r in rows)) for k in keys}


def loss_and_scoring(out):
    classes = json.loads((ROOT/"configs/classes.json").read_text())
    tail = [classes.index(r["label"]) for r in read_csv(RESULTS/"diagnostics/train_counts.csv")
            if r["frequency_group"] == "tail"]
    assert len(tail) == 12
    rows = read_csv(DEV/"weight_confirmation_dev_v1/all_folds_raw.csv")
    by_cell = {(int(r["teacher_seed"]),r["fold"],r["method"]):r for r in rows}
    diag = []
    for seed in SEEDS:
        with np.load(SCORES/f"seed{seed}.npz", allow_pickle=False) as pack:
            for fold in range(1,6):
                prefix = f"fold{fold}_"
                labels, correct, groups = (pack[prefix+k] for k in ("id_labels","correct","ood_group"))
                assert set(np.unique(groups)) == {0,1}

                def far(scores, cut):
                    return mean(float((scores[groups == g] >= cut).mean()) for g in (0,1))

                def measure(m):
                    t,i,o = (pack[prefix+m+"_dev_"+role] for role in ("threshold","id","ood"))
                    cut = float(np.quantile(t,.05))
                    aligned = np.sort(i)[int(.05*len(i))]
                    return cut, i>=cut, o, far(o,cut), far(o,aligned)

                for arm in ARMS:
                    cut, accepted, _, raw, aligned = measure(arm)
                    r = by_cell[seed,f"fold{fold}",arm]
                    np.testing.assert_allclose([raw,aligned,accepted.mean()],
                        [float(r[k]) for k in (FAR,ALIGNED,ID)], atol=1e-9,rtol=0)
                    r[TAIL] = mean(float((correct & accepted)[labels == c].mean()) for c in tail)
                u, _, _, candidate, ca = measure("candidate")
                v, _, maximum, recal, ma = measure(ARMS[1])
                diag.append(dict(seed=seed, fold=fold, candidate_threshold=u, maximum_threshold=v,
                    candidate_far=candidate, maximum_old_cut_far=far(maximum,u),
                    maximum_recalibrated_far=recal, candidate_aligned95_far=ca, maximum_aligned95_far=ma))
    t4 = []
    for arm in ARMS:
        cells = paired(rows, arm)
        t4.append(dict(method=arm, absolute=cells[0]["absolute_weight"], uniform=cells[0]["uniform_weight"],
                       **summarize(cells,[FAR,ALIGNED,AUC,TAIL])))
    write_csv(out/"T4_loss.csv", t4)
    write_csv(out/"dev_scoring.csv", diag)

def fusion_budget(out):
    cells = read_csv(DEV/"layer_weight_dev_v1/cells.csv")
    write_csv(out/"T5_fusion.csv", [
        dict(method=m, **summarize(paired(cells,m), [FAR,ALIGNED,AUC,ID,TAIL]))
        for m in ("last9","variance","learned","equal12")])
    data = read_csv(DEV/"strong_budget_dev_v1/summary.csv")
    t6 = []
    for m, score in BUDGETS.items():
        row = {"method":m}
        for epoch in (50,75,100):
            cells = paired([r for r in data if r["score"] == score and int(r["budget"]) == epoch], m)
            for k,v in summarize(cells,[FAR,ALIGNED,ID]).items():
                row[f"{k}_{epoch}"] = v
        t6.append(row)
    write_csv(out/"T6_budget.csv", t6)


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    formal(out)
    loss_and_scoring(out)
    fusion_budget(out)
    build(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare outputs with released CSV files")
    args = parser.parse_args()
    out = ROOT/"outputs/paper"
    generate(out)
    if args.check:
        paths = sorted((RESULTS/"paper").glob("*.csv"))
        if len(paths) != 14 or {p.name for p in paths} != {p.name for p in out.glob("*.csv")}:
            raise ValueError("Expected 6 tables and 8 diagnostic CSVs")
        for path in paths:
            expected, actual = read_csv(path), read_csv(out/path.name)
            assert len(expected) == len(actual), path
            for a,b in zip(expected, actual):
                assert a.keys() == b.keys(), path
                for k in a:
                    if a[k] != b[k]:
                        np.testing.assert_allclose(float(a[k]),float(b[k]),atol=1e-9,rtol=0)
        print("Paper table replay matched.")
    print("Saved to", out)
