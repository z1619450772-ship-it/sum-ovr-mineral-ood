"""Check paper-specific development and test evidence without network or images."""
import csv
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_paper_replay():
    subprocess.run([sys.executable, str(ROOT/"scripts/paper_tables.py"), "--check"], check=True)
    base = ROOT/"results/paper"
    for idx, n in enumerate([6,15,6,3,4,5], 1):
        assert len(read(next(base.glob(f"T{idx}_*.csv")))) == n
    diag = read(base/"dev_scoring.csv")
    assert len(diag) == 10
    fields = ("candidate_far","maximum_old_cut_far","maximum_recalibrated_far",
              "candidate_aligned95_far","maximum_aligned95_far")
    assert [round(100*mean(float(r[k]) for r in diag),2) for k in fields] == [
        16.72,19.47,14.29,18.27,16.42]
    for r in diag:
        assert float(r["candidate_aligned95_far"]) > float(r["maximum_aligned95_far"])
    rows = read(base/"分支分歧_接受样本规模.csv")
    assert [sum(int(r[k]) for r in rows if flag is None or r["disagree"] == flag)
            for flag in (None,"True") for k in ("accepted","misnamed")] == [21764,3063,2546,1363]


def test_development_arrays_and_barite():
    base = ROOT/"results/scores/development"
    for seed in (2027,3407):
        with np.load(base/f"seed{seed}.npz",allow_pickle=False) as data:
            assert len(data.files) == 75
            for key in data.files:
                values = data[key]
                assert values.ndim == 1 and values.dtype.kind in "bif"
                assert np.isfinite(values).all()
                if "_dev_" in key:
                    assert 0 <= values.min() <= values.max() <= 1
    cases = read(base/"barite.csv")
    assert {c["outcome_group"] for c in cases} == {"OOD_accepted","OOD_rejected"}
    for c in cases:
        total = float(c["bias"]) + sum(float(c[f"layer{i:02d}_logit_contribution"]) for i in range(1,13))
        assert abs(total - float(c["max_logit"])) < 1e-5
        assert abs(1/(1+np.exp(-total)) - float(c["score"])) < 1e-6
        assert (float(c["score"]) >= float(c["threshold"])) == (c["outcome_group"] == "OOD_accepted")
