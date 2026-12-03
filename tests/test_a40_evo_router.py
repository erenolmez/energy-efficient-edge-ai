import argparse
import unittest

import numpy as np

from hpc import a40_evo_router as R


class SearchAndLockTests(unittest.TestCase):
    def test_end_to_end_numpy(self):
        rng = np.random.default_rng(0)
        names = ["resnet18", "resnet34", "resnet50", "resnet101", "mobilenetv3_small", "mobilenetv3_large",
                 "efficientnet_b0", "shufflenetv2_x1_0"]
        ref = 3
        sizes = (500, 300, 200)
        n = sum(sizes)
        role = np.repeat([0, 0, 1], sizes)
        feats = rng.standard_normal((n, 128)).astype(np.float32)
        hard = feats[:, 0]
        skill = np.array([0.2, 0.4, 0.6, 1.0, -0.6, 0.3, 0.2, -0.3])
        correct = (hard[None] < skill[:, None] + 0.5 * rng.standard_normal((8, n)))
        ms = {b: [0.4, 0.6, 0.8, 1.2, 0.3, 0.4, 0.5, 0.35] for b in R.BATCHES}
        table = dict(fixed={str(j): {str(b): [ms[b][j] * b, ms[b][j] * b * 50] for b in R.BATCHES} for j in range(8)},
                     evo={str(j): {str(b): [ms[b][j] * b + 0.2, (ms[b][j] * b + 0.2) * 50] for b in R.BATCHES} for j in range(8)},
                     router={str(b): [0.2, 10.0] for b in R.BATCHES})
        self.run_case(feats, correct, role, sizes, table, names, ref, list(R.FAMILIES), "point")
        locked = self.run_case(feats, correct, role, sizes, table, names, ref, ["evo-cmaes", R.TWO_MODEL], "ci")
        for v in locked.values():
            self.assertGreaterEqual(v["cal_gap_ci_pp"][0], -R.BUDGET_PP - 1e-9)
            if v["family"] == R.TWO_MODEL and not v["fallback"]:
                ch = np.flatnonzero(np.asarray(v["shares"]) > 0)
                self.assertTrue(set(ch) <= {3, 5}, v["shares"])

    def run_case(self, feats, correct, role, sizes, table, names, ref, families, rule):
        args = argparse.Namespace(seed=0, generations=6, popsize=8, sigma=0.5, draws=3, pga_pop=4, pga_generations=2,
                                  pga_steps=20, pga_batches=200, boot=200, families=families, lock_rule=rule)
        locked, cal, P, pm = R.search_and_lock(feats, correct, role, sizes[:2], table, names, ref, 4, args)
        self.assertEqual(len(locked), len(R.BATCHES) * len(R.OBJECTIVES) * len(families))
        for v in locked.values():
            self.assertGreaterEqual(v["cal_gap_pp"], -R.BUDGET_PP - 1e-9)
            if v["fallback"]:
                self.assertEqual(v["policy"]["family"], "fixed")
        res = dict(label="x", fixed_accuracy={nm: 50.0 for nm in names}, parity={}, vram={}, models=names,
                   cost_table=table, locked=locked, calibration=cal)
        md = R.markdown_cal(res)
        self.assertIn("PERTINENCE", md)
        self.assertIn("| 128 |", md)
        import json
        json.dumps(locked, default=float)
        return locked

    def test_gap_ci_images(self):
        correct = np.zeros((2, 1000), bool); correct[1] = True; correct[0, :900] = True
        bt = np.arange(1000).reshape(-1, 10)
        g, lo, hi = R.gap_ci_images(correct, bt, np.zeros(len(bt), int), 1, np.random.default_rng(0), 500)
        self.assertAlmostEqual(g, -10.0)
        self.assertLess(lo, g); self.assertGreater(hi, g)
        self.assertEqual(R.gap_ci_images(correct, bt, np.ones(len(bt), int), 1, np.random.default_rng(0), 50)[:2], (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
