"""Use the locked two-Teacher feature loaders without new extraction."""
from functools import lru_cache
from types import SimpleNamespace
import sys
from weight_spec import PROJECT, BUDGET, OE50, ARMS, SEEDS, FOLDS, sha, read_json, reference_files


@lru_cache(maxsize=1)
def runtime():
    sys.path.insert(0, str(PROJECT / "supplements/submission_baselines_v1"))
    from p2_inputs import BaselineInputs, load_development, prepare_fold, tensor_digest
    from loss_method import equal_view
    from confirmation import operating_metrics, paired_orders
    from closure_method import known_scores
    from run_confirmation import LinearTeacher
    from run_xmix import logits, write_csv
    from common import Progress, freeze_json, load_torch, save_torch, write_json, save_npz, digest
    from method import auxiliary_loss
    from mineral_ftof.models import LinearHead, sqrt_inverse_weights
    from mineral_ftof.ovr import ovr_id_loss
    return SimpleNamespace(**locals())


def parent_audit():
    fingerprints = {}
    for parent, status in ((BUDGET, "budget_validation_complete"), (OE50, "oe_budget_validation_complete")):
        p, c = read_json(parent / "protocol.json"), read_json(parent / "COMPLETE.json")
        if (p["smoke"] or p["epochs"] != 50 or p["batch_size"] != 256 or c["status"] != status
                or p["final_test_read"] or p["v24_read"] or p["backbone_trained"]
                or c["smoke"] or c["final_test_read"] or c["v24_read"]):
            raise RuntimeError("Wrong/incomplete parent: " + str(parent))
        for rel, expected in p["source_hashes"].items():
            if sha(PROJECT / rel) != expected:
                raise RuntimeError("Historical source changed: " + rel)
        for name in ("protocol.json", "COMPLETE.json"):
            fingerprints[str(parent / name)] = sha(parent / name)
    for seed in SEEDS:
        for fold in FOLDS:
            for arm in ARMS:
                if not arm.replay:
                    continue
                checkpoint, metrics = reference_files(seed, fold, arm)
                for path in (checkpoint, checkpoint.with_suffix(".sha256"), checkpoint.parent / "history.json", *metrics.values()):
                    if not path.is_file():
                        raise RuntimeError("Missing pinned parent artifact: " + str(path))
                    fingerprints[str(path)] = sha(path)
    return fingerprints
