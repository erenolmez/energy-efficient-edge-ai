import unittest

import numpy as np

from hpc import a40_serving as S


class ServingHelperTests(unittest.TestCase):
    def test_rule_picks_cheapest_not_worse_than_reference(self):
        prob = np.array([[0.9, 0.8, 0.85], [0.5, 0.6, 0.7]])  # 2 images x 3 models, ref = 2
        cost = np.array([1.0, 2.0, 5.0])
        bt1 = np.array([[0], [1]])
        np.testing.assert_array_equal(S.rule_choice(prob, bt1, cost, 2), [0, 2])
        np.testing.assert_array_equal(S.rule_choice(prob, np.array([[0, 1]]), cost, 2), [2])  # 1.4 < 1.55
        np.testing.assert_array_equal(S.rule_choice(prob, np.array([[0, 1]]), cost, 2, margin=0.1), [0])

    def test_stream_within_groups_and_exact_random_mix(self):
        rng = np.random.default_rng(0)
        groups = np.repeat([0, 1], 20)
        bt, gid = S.make_stream(40, 8, rng, groups)
        self.assertEqual(bt.shape, (4, 8))
        for row, g in zip(bt, gid):
            self.assertTrue((groups[row] == g).all())
        correct = np.zeros((2, 40), bool)
        correct[0, :] = True  # model 0 always right, model 1 (ref) never
        choice = np.array([0, 1, 0, 1])
        r = S.evaluate(correct, bt, choice, 1, gid, cost=[1.0, 2.0])
        self.assertAlmostEqual(r["accuracy"], 50.0)
        self.assertAlmostEqual(r["random_accuracy"], 50.0)
        self.assertAlmostEqual(r["saves_per_1000"], 500.0)
        self.assertAlmostEqual(r["cost_saving_pct"], 25.0)
        # a router that sends the batches where model 0 is right to model 0 beats random
        correct2 = np.zeros((2, 40), bool)
        correct2[0, bt[[0, 2]].ravel()] = True
        correct2[1, bt[[1, 3]].ravel()] = True
        r2 = S.evaluate(correct2, bt, choice, 1, gid)
        self.assertAlmostEqual(r2["accuracy"], 100.0)
        self.assertAlmostEqual(r2["lift_pp"], 50.0)
        lo, hi = S.lift_ci(correct2, bt, choice, 1, gid, rng, n_boot=50)
        self.assertLessEqual(lo, hi)

    def test_cascade_and_grouping(self):
        correct = np.array([[1, 0, 1, 0], [1, 1, 0, 1]], bool)  # first model, ref
        esc = S.cascade_escalate(np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
        r = S.cascade_evaluate(correct, 0, 1, esc)
        self.assertAlmostEqual(r["accuracy"], 100.0)
        self.assertAlmostEqual(r["random_accuracy"], 50 * 0.5 + 75 * 0.5)
        self.assertAlmostEqual(r["escalated_share"], 0.5)
        np.testing.assert_array_equal(S.grouped_sequence(np.array([2, 0, 2, 1]), [3.0, 1.0, 2.0]), [1, 2, 2, 0])

    def test_stage_a_costs_and_times(self):
        rows = [dict(model=m, variant="trt_fp16", batch=b, latency_ms=1.0 + i, energy_mj=10.0)
                for i, m in enumerate(["a", "b"]) for b in S.BATCHES]
        c = S.stage_a_costs(dict(rows=rows), ["b", "a"])
        np.testing.assert_allclose(c["latency"][1], [2.0, 1.0])
        with self.assertRaises(RuntimeError):
            S.stage_a_costs(dict(rows=rows), ["a", "c"])
        t = S.summarize_times([0.001, 0.002, 0.003], 30.0, 3)
        self.assertAlmostEqual(t["latency_ms"], 2.0)
        self.assertAlmostEqual(t["energy_mj_per_image"], 10.0)


try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class RankLossTests(unittest.TestCase):
    def test_rank_loss_matches_pc_definition(self):
        import torch.nn.functional as F
        from hpc.a40_crossfit import rank_loss, router_model
        g = torch.Generator().manual_seed(0)
        z = torch.randn(10, 8, generator=g)
        t = (torch.rand(10, 8, generator=g) > 0.5).float()
        t[:, 3] = 1.0  # a classifier with no wrong image contributes no ranking term
        terms = [F.softplus(-(z[t[:, j] > .5, j][:, None] - z[t[:, j] < .5, j][None, :])).mean()
                 for j in range(8) if 0 < t[:, j].sum() < 10]
        want = torch.stack(terms).mean() + 0.1 * F.binary_cross_entropy_with_logits(z, t)
        self.assertAlmostEqual(float(rank_loss(z, t)), float(want), places=6)
        net = router_model("wide32", "rank")
        self.assertEqual(sum(p.numel() for p in net.parameters()), 6936)
        self.assertEqual(set(net.keys()), {"encoder", "correct"})


if __name__ == "__main__":
    unittest.main()
