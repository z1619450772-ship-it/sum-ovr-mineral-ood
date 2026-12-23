"""Reanalyse pinned scores for manuscript revision; no fitting, inference, or image reads."""
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np

import gzip

ROOT = Path(__file__).resolve().parents[1]
MAIN, OE = "equal_complete_uni100", "equal_oe_uni100_msp"
SUM = "equal_sum"
SEEDS = (2027, 3407)
def read_csv(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    assert rows
    with Path(p).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group_interval(delta, labels, groups, repeats=2000, seed=2718):
    """Paired label-stratified filename-group bootstrap, retaining the set of labels."""
    delta, labels, groups = np.asarray(delta), np.asarray(labels), np.asarray(groups)
    assert delta.shape == labels.shape == groups.shape
    rng = np.random.default_rng(seed)
    draws = np.zeros(repeats)
    observed = []
    names = sorted(set(labels))
    for name in names:
        selected = labels == name
        _, inv = np.unique(groups[selected], return_inverse=True)
        num = np.bincount(inv, weights=delta[selected])
        den = np.bincount(inv)
        observed.append(float(delta[selected].mean()))
        for start in range(0, repeats, 32):
            n = min(32, repeats-start)
            pick = rng.integers(0, len(num), size=(n, len(num)))
            draws[start:start+n] += num[pick].sum(1)/den[pick].sum(1)/len(names)
    low, high = np.quantile(draws, [.025, .975])
    return dict(delta_pp=100*mean(observed), ci95_low_pp=100*low, ci95_high_pp=100*high,
                repeats=repeats, bootstrap_seed=seed, labels_fixed=len(names))


def test():
    a = group_interval([0, 0, 0, 0], ["a", "a", "b", "b"], ["1", "2", "3", "4"])
    assert a["delta_pp"] == a["ci95_low_pp"] == a["ci95_high_pp"] == 0
    a = group_interval([-1, -1, 0, 0], ["a", "a", "b", "b"], ["1", "2", "3", "4"])
    assert a["delta_pp"] == a["ci95_low_pp"] == a["ci95_high_pp"] == -50
    # One group may contain several photographs; it must move as a unit.
    a = group_interval([1, 1, 0], ["a"]*3, ["same", "same", "other"])
    assert abs(a["delta_pp"]-200/3) < 1e-10


def build(out):
    test()
    out.mkdir(parents=True, exist_ok=True)
    cuts = json.loads((ROOT/"configs/frozen_thresholds.json").read_text())["original"]
    with gzip.open(ROOT/"data/manifests/v23.csv.gz", "rt", encoding="utf-8-sig") as f:
        mm = list(csv.DictReader(f))
    by_path = {r["relative_path"]: r for r in mm}
    counts = Counter(r["label"] for r in mm if r["role"] == "train_id")
    order = sorted(counts, key=lambda c: (counts[c], c))
    groups = {label: ("tail", "middle", "head")[i//12] for i,label in enumerate(order)}
    metric_rows = read_csv(ROOT/"results/metrics/original_per_seed_metrics.csv")
    per = read_csv(ROOT/"results/tables/per_class.csv")
    id_rows = [r for r in per if r["scenario"] == "original" and r["role"] == "test_id"]
    lookup = {(int(r["teacher_seed"]), r["method"], r["label"]): r for r in id_rows}
    group_rows, seed_tail, tail_class = [], [], []
    for seed in SEEDS:
        for method in (MAIN, OE, SUM):
            for group in ("head", "middle", "tail"):
                rr = [lookup[seed, method, label] for label in order if groups[label] == group]
                group_rows.append(dict(seed=seed, method=method, group=group, classes=len(rr),
                    images=sum(int(r["n"]) for r in rr),
                    closed_pct=100*mean(float(r["closed_recall"]) for r in rr),
                    accepted_pct=100*mean(float(r["acceptance"]) for r in rr),
                    correct_accepted_pct=100*mean(float(r["correct_and_accepted"]) for r in rr)))
        for label in order[:12]:
            a, b = lookup[seed, MAIN, label], lookup[seed, OE, label]
            tail_class.append(dict(seed=seed, label=label, n=int(a["n"]),
                main_correct_accepted_pct=100*float(a["correct_and_accepted"]),
                oe_correct_accepted_pct=100*float(b["correct_and_accepted"]),
                delta_pp=100*(float(a["correct_and_accepted"])-float(b["correct_and_accepted"]))))
    write_csv(out/"已知分组_逐种子.csv", group_rows)
    write_csv(out/"尾类差值_逐标签逐种子.csv", tail_class)

    # Reference and candidate are evaluated on identical saved photographs and predictions.
    differences, disagreement, route_rows = [], [], []
    expected_paths = None
    for seed in SEEDS:
        with np.load(ROOT/f"results/scores/original/seed{seed}/test_id.npz", allow_pickle=False) as q:
            paths, names, y, pred = (q[k] for k in ("paths", "names", "labels", "prediction"))
            assert [by_path[str(p)]["label"] for p in paths] == names.tolist()
            assert all(by_path[str(p)]["role"] == "test_id" for p in paths)
            if expected_paths is None:
                expected_paths = paths.copy()
                id_names = names.copy()
                filename_groups = np.array([by_path[str(p)]["source_group"] for p in paths])
            assert np.array_equal(paths, expected_paths) and np.array_equal(names, id_names)
            cut = cuts[str(seed)]
            accepted = {m:q[m] >= cut[m]["original_ID95"] for m in (MAIN, OE)}
            good = pred == y
            mask = np.isin(names, order[:12])
            delta = (accepted[MAIN].astype(float)-accepted[OE])*good
            differences.append(delta.copy())
            interval = group_interval(delta[mask], names[mask], filename_groups[mask])
            for m in (MAIN, OE):
                frozen = next(r for r in metric_rows if r["scenario"] == "original" and
                              int(r["teacher_seed"]) == seed and r["method"] == m)
                observed = mean(float((accepted[m]&good)[names == l].mean()) for l in order[:12])
                assert abs(observed-float(frozen["tail_correct_accepted"])) < 1e-12
            a, b = (mean(float((accepted[m]&good)[names==l].mean()) for l in order[:12]) for m in (MAIN, OE))
            assert abs(interval["delta_pp"]-100*(a-b)) < 1e-10
            seed_tail.append(dict(seed=str(seed), main_pct=100*a, oe_pct=100*b, **interval))
            disagree = q["main_logits"].argmax(1) != pred
            for flag in (False, True):
                m = accepted[MAIN] & (disagree == flag)
                disagreement.append(dict(seed=seed, disagree=flag, accepted=int(m.sum()),
                    accepted_id_total=int(accepted[MAIN].sum()),
                    share_of_accepted_pct=100*float(m.sum()/accepted[MAIN].sum()),
                    misnamed=int((m & ~good).sum()), error_pct=100*float((~good)[m].mean())))
        with np.load(ROOT/f"results/scores/original/seed{seed}/ood_test.npz", allow_pickle=False) as q:
            accepts = q[MAIN] >= cuts[str(seed)][MAIN]["original_ID95"]
            for label, dest in (("Turquoise", "Malachite"), ("Goethite", "Hematite"), ("Adularia", "Albite")):
                sel = (q["names"] == label) & accepts
                target = next(int(r["label_idx"]) for r in mm if r["role"]=="train_id" and r["label"]==dest)
                route_rows.append(dict(seed=seed, true_label=label, destination=dest,
                                      accepted=int(sel.sum()), routed=int((sel & (q["prediction"]==target)).sum())))
    mask = np.isin(id_names, order[:12])
    # Shared bootstrap indices across the two fixed models: not two independent datasets.
    average = group_interval(np.mean(differences, axis=0)[mask], id_names[mask], filename_groups[mask])
    seed_tail.append(dict(seed="fixed_two_seed_average", main_pct=mean(r["main_pct"] for r in seed_tail),
                          oe_pct=mean(r["oe_pct"] for r in seed_tail), **average))
    write_csv(out/"尾类差值_条件区间.csv", seed_tail)
    write_csv(out/"分支分歧_接受样本规模.csv", disagreement)
    write_csv(out/"误收去向_口径核查.csv", route_rows)
    for label, accepted, routed in (("Turquoise", 732, 379), ("Goethite", 2609, 937), ("Adularia", 92, 25)):
        rr = [r for r in route_rows if r["true_label"] == label]
        assert sum(r["accepted"] for r in rr) == accepted and sum(r["routed"] for r in rr) == routed

    sensitivity = []
    for scenario in ("original", "strict_fixed_threshold", "strict_ID_recalibrated"):
        for method in (MAIN, OE):
            rr = [r for r in metric_rows if r["scenario"]==scenario and r["method"]==method]
            assert len(rr)==2
            sensitivity.append(dict(scenario=scenario, method=method,
                **{k+"_pct":100*mean(float(r[k]) for r in rr) for k in
                   ("macro_far", "macro_auroc", "id_acceptance", "tail_correct_accepted")}))
    write_csv(out/"质量筛查_匹配方法比较.csv", sensitivity)
    # Verify all reported group means directly against their individual-class data.
    summary = []
    for g in ("head", "middle", "tail"):
        a = mean(r["correct_accepted_pct"] for r in group_rows if r["method"]==MAIN and r["group"]==g)
        b = mean(r["correct_accepted_pct"] for r in group_rows if r["method"]==OE and r["group"]==g)
        summary.append(dict(group=g, main_pct=a, oe_pct=b, delta_pp=a-b))
    write_csv(out/"已知分组_匹配方法比较.csv", summary)


if __name__ == "__main__":
    build(ROOT/"outputs/paper")
