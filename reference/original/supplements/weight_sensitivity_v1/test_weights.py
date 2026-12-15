"""CPU mathematical, isolation, pairing and artifact-lock checks; no data I/O."""
from pathlib import Path
import tempfile
import unittest
import contextlib
import io
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from weight_spec import (ARMS, BY_NAME, NEW_ARMS, METRICS, SEEDS, FOLDS, digest, sha,
    guard_roles, inside, metric_parity, verify_output)
from weight_runtime import runtime
from weight_method import loss_parts, check_history


class WeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rt = runtime()

    def tensors(self):
        g = torch.Generator().manual_seed(9027)
        return (torch.randn(17, 36, generator=g, dtype=torch.float64, requires_grad=True),
                torch.arange(17) % 36,
                torch.randn(19, 36, generator=g, dtype=torch.float64, requires_grad=True),
                torch.linspace(.3, 1.9, 36, dtype=torch.float64))

    def test_fixed_matrix(self):
        self.assertEqual(len(ARMS), 10)
        self.assertEqual(len(NEW_ARMS) * len(SEEDS) * len(FOLDS), 42)
        self.assertEqual(sum(len(a.scores) for a in ARMS) * 6, 78)
        self.assertEqual(sum(bool(a.replay) for a in ARMS) * 6, 18)

    def test_ovr_center_matches_original_values_and_gradients(self):
        from loss_method import loss_parts as original
        zi, y, za, w = self.tensors()
        for name, old in [("ovr_abs020_uni050", "equal_uniform"), ("ovr_abs020_uni000", "equal_sum")]:
            li, la, _ = loss_parts(zi, y, za, w, BY_NAME[name])
            oi, oa = original(zi, y, za, w, old)
            self.assertTrue(torch.equal(li, oi) and torch.equal(la, oa))
            left = torch.autograd.grad(li + la, (zi, za), retain_graph=True)
            right = torch.autograd.grad(oi + oa, (zi, za), retain_graph=True)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(left, right)))

    def test_oe_center_matches_original(self):
        from closure_method import loss_parts as original
        zi, y, za, w = self.tensors()
        li, la, _ = loss_parts(zi, y, za, w, BY_NAME["oe_uni050"])
        oi, oa = original(zi, y, za, w, "equal_oe050")
        self.assertTrue(torch.equal(li, oi) and torch.equal(la, oa))

    def test_all_weight_formulae(self):
        zi, y, za, w = self.tensors()
        uniform = (torch.logsumexp(za, 1) - za.mean(1)).mean()
        for arm in ARMS:
            li, la, diag = loss_parts(zi, y, za, w, arm)
            expected = arm.uniform * uniform
            if arm.family == "ovr":
                expected = expected + arm.absolute * F.softplus(za).sum(1).mean()
            self.assertTrue(torch.allclose(la, expected, atol=1e-12, rtol=1e-12))
            self.assertTrue(torch.isfinite(li + la))
            self.assertGreaterEqual(float(diag["absolute_logit_gradient"]), 0.)

    def test_uniform_shift_and_sum_mean(self):
        _, _, za, _ = self.tensors()
        a = (torch.logsumexp(za, 1) - za.mean(1)).mean()
        z = za + 8.4
        b = (torch.logsumexp(z, 1) - z.mean(1)).mean()
        self.assertTrue(torch.allclose(a, b, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(.2 * F.softplus(za).sum(1).mean(), 7.2 * F.softplus(za).mean()))

    def test_label_not_forwarded_to_auxiliary_classification(self):
        zi, y, za, w = self.tensors()
        li, la, _ = loss_parts(zi, y, za, w, BY_NAME["ovr_abs020_uni050"])
        gi, ga = torch.autograd.grad(li + la, (zi, za))
        self.assertEqual(gi.shape, zi.shape)
        self.assertEqual(ga.shape, za.shape)
        self.assertTrue(torch.isfinite(ga).all())

    def test_auxiliary_shape_guard(self):
        zi, y, _, w = self.tensors()
        with self.assertRaises(ValueError):
            loss_parts(zi, y, torch.ones(5, 35), w, ARMS[0])

    def test_roles_and_heldout_isolation(self):
        data = dict(train_id={}, train_aux=dict(names=["a", "b"]))
        arrays = dict(dev_threshold={}, dev_id={}, dev_ood=dict(names=["c"]))
        guard_roles(data, arrays)
        with self.assertRaises(RuntimeError):
            guard_roles(data, {**arrays, "test_id": {}})
        arrays["dev_ood"]["names"] = ["a"]
        with self.assertRaises(RuntimeError):
            guard_roles(data, arrays)

    def test_sampling_is_paired(self):
        names = np.array(["a"] * 3 + ["b"] * 8)
        one = self.rt.paired_orders(129, names, 3, 32, 3407)
        two = self.rt.paired_orders(129, names, 3, 32, 3407)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(one, two)))
        self.assertEqual(len(one[1]), 5 * 32)
        self.assertEqual(len(np.unique(one[0])), 129)

    def test_resume_stream_guard(self):
        row = dict(epoch=1, id_order_sha256="a", aux_order_sha256="b", optimizer_steps=2)
        check_history([row], [row], 1)
        with self.assertRaises(RuntimeError):
            check_history([row], [{**row, "aux_order_sha256": "c"}], 1)

    def test_metric_replay_guard(self):
        m = {k: .5 for k in ("threshold", "macro_far", "macro_auroc", "fpr_id_at_ood95",
                             "macro_f1_k1", "oscr_v2", "id_acceptance", "macro_far_at_id95_roc")}
        self.assertTrue(all(v == 0 for v in metric_parity(m, m).values()))
        with self.assertRaises(RuntimeError):
            metric_parity({**m, "threshold": .50001}, m)

    def test_safe_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(inside(tmp, "ok.json"), Path(tmp) / "ok.json")
            with self.assertRaises(ValueError):
                inside(tmp, "../escape")
            with self.assertRaises(ValueError):
                inside(tmp, "/tmp/outside")

    def test_artifacts_and_volatile_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = dict(mode="smoke", source_hashes={}, reference_hashes={},
                     final_test_read=False, v24_read=False, backbone_trained=False)
            out = Path(tmp) / ("smoke_" + digest(p)[:16])
            out.mkdir()
            self.rt.write_json(out / "protocol.json", p)
            self.rt.write_json(out / "value.json", dict(value=1))
            self.rt.write_json(out / "COMPLETE.json", dict(mode="smoke", protocol_sha256=sha(out / "protocol.json"),
                final_test_read=False, v24_read=False, backbone_trained=False,
                artifacts={"value.json": sha(out / "value.json")}))
            self.rt.write_json(out / "progress.json", dict(state="done"))
            verify_output(out)
            self.rt.write_json(out / "progress.json", dict(state="display changed"))
            verify_output(out)
            self.rt.write_json(out / "value.json", dict(value=2))
            with self.assertRaises(RuntimeError):
                verify_output(out)

    def test_interrupted_adamw_resume_matches_uninterrupted_training(self):
        from weight_runner import train_head
        torch.manual_seed(729)
        initial = self.rt.LinearHead(768, 36).state_dict()
        g = torch.Generator().manual_seed(190)
        tensors = (torch.randn(48, 768, generator=g), torch.arange(48) % 36,
                   torch.randn(20, 768, generator=g), torch.ones(36),
                   np.array(["a"] * 10 + ["b"] * 10))
        args = SimpleNamespace(device="cpu", epochs=4, batch_size=16)
        arm = BY_NAME["ovr_abs020_uni050"]
        identity = dict(run_hash="synthetic", teacher_seed=2027, fold="fold1", method=arm.name,
                        absolute_weight=.2, uniform_weight=.5, epochs=4)
        class NoProgress:
            def update(self, *a, **k):
                pass
        class InterruptAfterSavedEpoch(NoProgress):
            def update(self, stage, **k):
                if stage == "training_epoch" and k["epoch"] == 2:
                    raise KeyboardInterrupt("synthetic interruption after atomic checkpoint")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            full, _ = train_head(self.rt, arm, tensors, initial, root / "full", identity, None,
                                 args, NoProgress(), 0, 1)
            with self.assertRaises(KeyboardInterrupt):
                train_head(self.rt, arm, tensors, initial, root / "resume", identity, None,
                           args, InterruptAfterSavedEpoch(), 0, 1)
            with self.assertRaises(RuntimeError):
                train_head(self.rt, arm, tensors, initial, root / "resume",
                           {**identity, "absolute_weight": .4}, None, args, NoProgress(), 0, 1)
            resumed, history = train_head(self.rt, arm, tensors, initial, root / "resume", identity,
                                          None, args, NoProgress(), 0, 1)
            self.assertEqual(len(history), 4)
            self.assertTrue(all(torch.equal(full.state_dict()[k], resumed.state_dict()[k]) for k in full.state_dict()))


if __name__ == "__main__":
    unittest.main()
