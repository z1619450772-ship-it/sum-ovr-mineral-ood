"""Reconstruct the development table and paired differences without images."""
import csv
import itertools
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"results/development/layer_weight_dev_v1"
METHODS = ("equal12", "last9", "variance", "learned")
PAIRS = list(itertools.product(("2027", "3407"), (f"fold{i}" for i in range(1, 6))))


def read(name):
    with (ROOT/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_development_table():
    raw = read("cells.csv")
    cells = {(r["teacher_seed"], r["fold"], r["method"]): r for r in raw}
    assert len(raw) == len(cells) == 40 and all(r["smoke"] == "False" for r in raw)
    summary = read("summary.csv")
    assert len(summary) == 4 and {r["method"] for r in summary} == set(METHODS)
    metrics = set(summary[0]) - {"method", "n"}
    for row in summary:
        assert int(row["n"]) == 10
        for k in metrics:
            mu = statistics.mean(float(cells[s, f, row["method"]][k]) for s, f in PAIRS)
            assert abs(mu - float(row[k])) < 1e-12
    delta = read("paired_delta_pp.csv")
    assert len(delta) == 30
    assert {(r["teacher_seed"],r["fold"],r["method"]) for r in delta} == {
        (s,f,m) for s,f in PAIRS for m in METHODS[1:]}
    for r in delta:
        s, f = r["teacher_seed"], r["fold"]
        for k in metrics:
            expected = 100*(float(cells[s,f,r["method"]][k])-float(cells[s,f,"equal12"][k]))
            assert abs(expected-float(r[k])) < 1e-10
    assert sum(float(r["macro_far"]) > 0 for r in delta if r["method"]=="learned") == 9


def test_layer_coefficients():
    def weights(r):
        v = [float(r[f"w{i}"]) for i in range(1,13)]
        assert all(0 <= a <= 1 for a in v) and abs(sum(v)-1) < 1e-10
        return v
    for row in read("cells.csv"):
        w = weights(row)
        if row["method"]=="learned":
            path = "seed{teacher_seed}/{fold}/learned/weights.csv".format(**row)
            trace = read(path)
            assert [int(r["epoch"]) for r in trace] == list(range(1,51))
            assert all(math.isfinite(float(r["loss"])) for r in trace)
            assert [weights(r) for r in trace][-1] == w
        elif row["method"]=="equal12":
            assert w == [1/12]*12
        elif row["method"]=="last9":
            assert w == [0]*3+[1/9]*9
