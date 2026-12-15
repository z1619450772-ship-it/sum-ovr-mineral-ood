"""Fixed development matrix. No final-test gate or automatic promotion exists."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / "results/weight_sensitivity_dev_v1"
SEEDS = (2027, 3407)
FOLDS = ("fold1", "fold2", "fold3")
HEAD_SEED = 3407
TRAIN_ROLES = ("train_id", "train_aux")
EVAL_ROLES = ("dev_threshold", "dev_id", "dev_ood")
BUDGET = PROJECT / "results/budget_validation_v1/585df8071bfd67c5"
OE50 = PROJECT / "results/oe_budget_validation_v1/13b615a989b16ecd"


@dataclass(frozen=True)
class Arm:
    name: str
    family: str
    absolute: float
    uniform: float
    replay: str = ""

    @property
    def scores(self):
        return ("ovr",) if self.family == "ovr" else ("msp", "energy")


ARMS = (
    Arm("ovr_abs020_uni050", "ovr", .2, .5, "equal_uniform"),
    Arm("ovr_abs020_uni000", "ovr", .2, 0., "equal_sum"),
    Arm("oe_uni050", "oe", 0., .5, "equal_oe050"),
    Arm("ovr_abs010_uni050", "ovr", .1, .5),
    Arm("ovr_abs040_uni050", "ovr", .4, .5),
    Arm("ovr_abs020_uni025", "ovr", .2, .25),
    Arm("ovr_abs020_uni100", "ovr", .2, 1.),
    Arm("ovr_abs040_uni000", "ovr", .4, 0.),
    Arm("oe_uni025", "oe", 0., .25),
    Arm("oe_uni100", "oe", 0., 1.),
)
BY_NAME = {a.name: a for a in ARMS}
NEW_ARMS = tuple(a for a in ARMS if not a.replay)
METRICS = ("macro_far", "macro_auroc", "fpr_id_at_ood95", "macro_f1_k1", "oscr_v2",
           "id_acceptance", "tail_acceptance", "macro_far_at_id95_roc", "accepted_id_error")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def inside(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Unsafe relative path")
    result = (Path(root) / path).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError("Path escapes result directory")
    return result


def reference_files(seed, fold, arm):
    if seed not in SEEDS or fold not in FOLDS or not arm.replay:
        raise ValueError("Non-allowlisted replay")
    if arm.family == "oe":
        base = OE50 / f"seed{seed}" / fold / arm.replay
        return base / "latest.pt", {s: base / s / "metrics.json" for s in arm.scores}
    base = BUDGET / f"seed{seed}" / fold / arm.replay
    return base / "epoch_50.pt", {"ovr": base / "epoch_50/metrics.json"}


def serializable_arms():
    return [asdict(a) for a in ARMS]


def guard_roles(data, arrays):
    if set(data) != set(TRAIN_ROLES) or set(arrays) != set(EVAL_ROLES):
        raise RuntimeError("Forbidden/missing development feature role")
    train_names = set(map(str, data["train_aux"]["names"]))
    ood_names = set(map(str, arrays["dev_ood"]["names"]))
    if train_names & ood_names:
        raise RuntimeError("Held-out auxiliary label leaked into training")


def metric_parity(actual, expected, tolerance=1e-9):
    keys = ("threshold", "macro_far", "macro_auroc", "fpr_id_at_ood95", "macro_f1_k1",
            "oscr_v2", "id_acceptance", "macro_far_at_id95_roc")
    deltas = {k: float(actual[k]) - float(expected[k]) for k in keys}
    if any(abs(v) > tolerance for v in deltas.values()):
        raise RuntimeError("Historical center replay failed: " + repr(deltas))
    return deltas


def verify_output(out):
    out = Path(out)
    protocol, complete = read_json(out / "protocol.json"), read_json(out / "COMPLETE.json")
    if digest(protocol)[:16] != out.name.removeprefix("smoke_").removeprefix("replay_"):
        raise RuntimeError("Protocol/output identity mismatch")
    if complete["protocol_sha256"] != sha(out / "protocol.json"):
        raise RuntimeError("Protocol hash changed")
    for flags in (protocol, complete):
        if flags.get("final_test_read") or flags.get("v24_read") or flags.get("backbone_trained"):
            raise RuntimeError("Unexpected final-data/backbone flag")
    for rel, expected in protocol["source_hashes"].items():
        if sha(inside(PROJECT, rel)) != expected:
            raise RuntimeError("Run source changed: " + rel)
    for path, expected in protocol["reference_hashes"].items():
        if sha(Path(path)) != expected:
            raise RuntimeError("Pinned replay input changed: " + path)
    for rel, expected in complete["artifacts"].items():
        if sha(inside(out, rel)) != expected:
            raise RuntimeError("Run artifact changed: " + rel)
    return complete
