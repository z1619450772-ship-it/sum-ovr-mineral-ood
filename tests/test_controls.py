"""The exported heads must load without an optimizer, GPU, images or backbone."""
import hashlib
import json
from pathlib import Path
import torch
from sumovr.method import LinearHead
from reference.original.supplements.strong_baselines_v1.baseline_methods import BaselineHead

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf8"))


@torch.inference_mode()
def test_final_comparison_weights():
    rows = read("checkpoints/controls_index.json")
    thresholds = read("configs/frozen_thresholds.json")
    assert len(rows) == len({r["file"] for r in rows}) == 20
    for seed in (2027, 3407):
        adapter = torch.load(ROOT/f"checkpoints/adapters/seed{seed}.pt", map_location="cpu", weights_only=True)
        seen = set()
        for r in rows:
            if r["teacher_seed"] != seed:
                continue
            file = ROOT/r["file"]
            assert file == ROOT/f"checkpoints/adapters/controls/seed{seed}"/(r["method"]+".pt")
            assert hashlib.sha256(file.read_bytes()).hexdigest() == r["sha256"]
            assert r["epochs"] == 50 and r["route"] in ("equal", "last")
            assert r["score_keys"] and set(r["score_keys"]) <= set(thresholds[r["threshold_group"]][str(seed)])
            arm = r["arm"]
            head = (BaselineHead(adapter["teacher_head"], arm["family"], arm["hidden_binary"])
                    if arm else LinearHead())
            state = torch.load(file, map_location="cpu", weights_only=True)
            assert all(torch.is_tensor(x) and torch.isfinite(x).all() for x in state.values())
            head.load_state_dict(state, strict=True)
            assert head.eval()(torch.zeros(2, 768)).shape == (2, 36)
            seen.add(r["method"])
        assert len(seen) == 10


def test_research_snapshot():
    index = read("release/research_index.json")
    assert len(index["development"]) == 28
    for r in index["files"]:
        path = ROOT/r["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        if path.suffix in {".py", ".sh", ".csv"} and r["path"] != "scripts/plot_results.py":
            assert r["input_sha256"] == r["sha256"]
