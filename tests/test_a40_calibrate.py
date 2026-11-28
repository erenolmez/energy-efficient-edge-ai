import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hpc import a40_calibrate as C


class CalibrationHelperTests(unittest.TestCase):
    def test_isotonic_is_monotone_and_pools_violators(self):
        rng = np.random.default_rng(0)
        x = rng.random(500)
        y = (rng.random(500) < x).astype(float)
        model = C.isotonic_fit(x, y)
        grid = np.linspace(0, 1, 101)
        out = C.isotonic_apply(model, grid)
        self.assertTrue(np.all(np.diff(out) >= -1e-12))
        right, vals = C.isotonic_fit(np.array([0.1, 0.2, 0.3]), np.array([1.0, 0.0, 1.0]))
        np.testing.assert_allclose(vals, [0.5, 1.0])

    def test_out_of_fold_never_uses_its_own_fold(self):
        score = np.tile(np.linspace(0, 1, 40), (2, 1))
        correct = np.zeros((2, 40), bool)
        fold = np.repeat([0, 1], 20)
        correct[:, fold == 1] = True  # fold 0 is all wrong, fold 1 all right
        out = C.calibrate_iso(score, correct, fold)
        self.assertTrue(np.all(out[:, fold == 0] == 1.0))  # fitted on fold 1 only
        self.assertTrue(np.all(out[:, fold == 1] == 0.0))

    def test_class_drop_and_rules(self):
        labels = np.repeat([0, 1], 4)
        ref = np.ones(8)
        mix = np.array([1, 1, 1, 1, 0, 0, 1, 1.0])
        d, se = C.class_drop(ref, mix, labels, n_classes=2)
        np.testing.assert_allclose(d, [0, 0.5])
        np.testing.assert_allclose(se[1], np.std([0, 0, 1, 1], ddof=1) / 2)
        self.assertEqual(list(C.worse_classes(d, se, C.parse_rule("sig:2.0:0"))), [False, False])
        self.assertEqual(list(C.worse_classes(d, se, C.parse_rule("sig:1.645:0"))), [False, True])
        self.assertEqual(list(C.worse_classes(d, se, C.parse_rule("drop:40:0"))), [False, True])
        with self.assertRaises(RuntimeError):
            C.parse_rule("brier:1:1")

    def test_cheapest_policy_and_shares(self):
        cb = np.array([3.0, 1.0, 2.0, 10.0])
        mp = np.array([[0.9, 0.2], [0.5, 0.1], [0.8, 0.3], [0.95, 0.9]])
        np.testing.assert_array_equal(C.policy_choices("cheapest", 0.8, mp, cb, 3), [2, 3])
        np.testing.assert_array_equal(C.policy_choices("cheapest", 0.4, mp, cb, 3), [1, 3])
        np.testing.assert_array_equal(C.policy_choices("lambda", 0.0, mp, cb, 3), [3, 3])
        bt = [np.array([[0, 1], [2, 3]]), np.array([[0, 2], [1, 4]])]
        sh = C.route_shares([np.array([0, 1]), np.array([1, 1])], bt, 6, 2)
        np.testing.assert_allclose(sh[0], [0.5, 0.5])
        np.testing.assert_allclose(sh[4], [0, 1])
        self.assertTrue(np.isnan(sh[5]).all())  # never batched

    def test_judge_counts(self):
        correct = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], bool)  # model 0 cheap, model 1 = reference
        oc = C.batch_outcomes(correct, 1, np.array([[0, 1, 2, 3]]))
        rows = C.judge_path(np.array([[1.0, 1, 1, 1], [0, 0, 0, 0]]), [oc], [np.array([[0, 1, 2, 3]])],
                            np.array([1.0, 2.0]), 1, 0.0, np.array([1.0, 0.0]), "cheapest")
        r = rows[0]  # threshold 0: cheapest model
        self.assertEqual((r["saves"], r["rescues"], r["losses"]), (1, 1, 1))
        self.assertAlmostEqual(r["gap"], 0.0)
        self.assertAlmostEqual(r["accuracy"], 50.0)


class EndToEndTests(unittest.TestCase):
    def test_cheap_model_is_used_only_on_its_strong_classes(self):
        names = ["cheap", "bad", "resnet101"]
        per_val, per_pool = 10, 20
        val_lab = np.repeat(np.arange(100), per_val)
        pool_lab = np.repeat(np.arange(100), per_pool)
        label = np.r_[val_lab, pool_lab]
        role = np.r_[np.zeros(len(val_lab)), np.tile([1, 2], len(pool_lab) // 2)].astype(np.int8)
        index = np.arange(len(label))
        strong = label < 50
        pred = np.stack([np.where(strong, label, (label + 1) % 100), (label + 1) % 100, label])
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            np.savez(d / "predictions.npz", models=np.array(names),
                     roles=np.array(["classifier_validation", "router_train", "router_calibration"]),
                     index=index, role=role, label=label, pred_trt_fp16_gpu=pred)
            cost = dict(cheap=1.0, bad=0.5, resnet101=4.0)
            rows = [dict(model=n, variant="trt_fp16", batch=b, latency_ms=cost[n], energy_mj=cost[n])
                    for n in names for b in (8, 16, 32, 64, 128)]
            (d / "costs_pipeline.json").write_text(json.dumps(dict(meta=dict(test_evaluated=False), rows=rows)))
            pidx = index[role > 0]
            plab = label[role > 0]
            prob = np.stack([np.where(plab < 50, 0.95, 0.05), np.full(len(plab), 0.1), np.full(len(plab), 0.9)], 1)
            prob = np.clip(prob + rng.normal(0, 0.01, prob.shape), 0, 1)
            fold = np.tile(np.arange(5), len(plab) // 5)
            np.savez(d / "oracle-s42.npz", index=pidx, models=np.array(names), correct_prob=prob, fold=fold)
            out = d / "out"
            C.main(["--stage-a", str(d), "--scores", str(d / "oracle-s42.npz"), "--output", str(out),
                    "--repeats", "3", "--coherent", "1", "--class-rules", "sig:1.645:0", "drop:5:0"])
            rep = json.loads((out / "calibration.json").read_text())
            cells = [c for c in rep["cells"] if c["batch"] == 8 and c["variant"] == "raw"
                     and c["objective"] == "latency"]
            self.assertEqual(len(cells), 4)  # 2 policies x 2 rules
            for c in cells:
                self.assertEqual(c["decision"], "route", c)
                self.assertEqual(c["classes_worse_val"], 0)
                self.assertAlmostEqual(c["gap_pp"], 0.0)
                self.assertGreater(c["saving_pct"], 30)
                cheap = [x for x in c["breakdown"] if x["model"] == "cheap"][0]
                self.assertAlmostEqual(cheap["right_pct"], 100.0)
                self.assertTrue(all(t["cls"] < 50 for t in cheap["top_classes"]))
            self.assertIn("Val bias", (out / "calibration.md").read_text())


if __name__ == "__main__":
    unittest.main()
