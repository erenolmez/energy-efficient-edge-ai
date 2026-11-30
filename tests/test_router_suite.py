import unittest

import numpy as np

from hpc import a40_cascades as K
from hpc import router_suite as S


class RouterSuiteTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n, self.ref, self.mnl = 64, 3, 5
        self.preds = {j: rng.integers(0, 5, self.n) for j in range(8)}
        self.confs = {j: rng.random(self.n) for j in range(8)}
        self.preds["r8"], self.confs["r8"] = rng.integers(0, 5, self.n), rng.random(self.n)
        self.preds["r8w2"], self.confs["r8w2"] = rng.integers(0, 5, self.n), rng.random(self.n)
        self.P = rng.random((self.n, 9))

    def test_matches_v1_cascades(self):
        pm = np.stack([self.preds[j] for j in range(8)])
        pols = [dict(family="cascade", t=0.3), dict(family="batch-rerun", t=0.5),
                dict(family="greedy-r8", share=0.25, t=0.4),
                dict(family="two-threshold", mid=0, t_hard=0.2, t_mid=0.5, verify=True),
                dict(family="two-threshold", mid=0, t_hard=0.2, t_mid=0.5, verify=False),
                dict(family="jump-class", t=0.6, verify=True, choice=[0, 3, 5, 1, 3]),
                dict(family="fixed", model=2)]
        for b in (1, 8):
            bt = np.arange(self.n).reshape(-1, b)
            for pol in pols:
                c1, l1 = K.simulate(pol, bt, pm, self.confs[self.mnl], self.confs["r8"], self.ref, self.mnl)
                c2, l2 = S.simulate2(pol, bt, self.preds, self.confs, None, self.ref, self.mnl)
                np.testing.assert_array_equal(l1, l2, err_msg=str(pol))
                self.assertEqual([(c[1], c[2]) for c in c1], [(c[1], c[2]) for c in c2])

    def test_chain3_and_agree(self):
        ix = np.arange(8)[None]
        pol = dict(family="chain3", first=0, mid=self.mnl, t1=0.5, t2=0.3)
        calls, lab = S.simulate2(pol, ix, self.preds, self.confs, None, self.ref, self.mnl)
        c0, cm = self.confs[0][:8], self.confs[self.mnl][:8]
        want = np.where(c0 >= 0.5, 0, np.where(cm < 0.3, self.ref, self.mnl))
        np.testing.assert_array_equal(lab[0], want)
        self.assertTrue(calls[0][2])
        agree = dict(family="two-threshold", first=self.mnl, mid=0, t_hard=-1.0, t_mid=2.0, verify=True)
        _, lab = S.simulate2(agree, ix, self.preds, self.confs, None, self.ref, self.mnl)
        same = self.preds[0][:8] == self.preds[self.mnl][:8]
        np.testing.assert_array_equal(lab[0], np.where(same, 0, self.ref))

    def test_head_and_class_strength(self):
        P = np.array([[0.9, 0, 0, 0.8, 0, 0, 0, 0, 0.95], [0.5, 0, 0, 0.9, 0, 0, 0, 0, 0.1]])
        order = [8, 0, 4, 7, 5, 1, 2, 6, 3]
        np.testing.assert_array_equal(S.option_choice(P, order, 3, 0.0), [8, 3])
        np.testing.assert_array_equal(S.option_choice(P, order, 3, 0.45), [8, 0])
        preds = {j: np.zeros(2, int) for j in range(8)}; preds["r8w2"] = np.array([0, 1])
        confs = {k: np.ones(2) for k in preds}
        pol = dict(family="head-8way", margin=0.0, order=order)
        calls, lab = S.simulate2(pol, np.array([[0, 1]]), preds, confs, P, 3, 5)
        np.testing.assert_array_equal(lab[0], [S.OWN, 3])
        self.assertEqual(calls[0], ("r8w2", [(3, 1)], False))
        pol = dict(family="class-strength", choice=[0, 8])
        _, lab = S.simulate2(pol, np.array([[0, 1]]), preds, confs, P, 3, 5)
        np.testing.assert_array_equal(lab[0], [0, S.OWN])

    def test_head_batch_one_model_per_request(self):
        order = [S.OWN, 4, 5, 0, 3]
        P = np.zeros((8, 9)); P[:, 3] = 0.9; P[:, 5] = 0.88; P[:, 4] = 0.5; P[:, S.OWN] = 0.6
        conf = np.zeros(8)
        L = dict(conf=conf, pred=np.zeros(8, int), P=P)
        g, d, v, e = S.decide2(dict(family="head-batch", margin=0.05, order=order), L, 3, 5)
        self.assertEqual(list(g), [5]); np.testing.assert_array_equal(g[5], np.arange(8)); self.assertFalse(d.any())
        g, d, _, _ = S.decide2(dict(family="head-batch", margin=0.0, order=order), L, 3, 5)
        self.assertEqual(g, {}); self.assertTrue(d.all())
        g, d, _, _ = S.decide2(dict(family="head-batch", margin=0.5, order=order), L, 3, 5)
        self.assertEqual(g, {}); self.assertFalse(d.any())          # own answer for the whole request
        self.assertIn("head-batch", S.BATCH_LEVEL)

    def test_good_enough_choice(self):
        T = np.array([[0.50, 0.70, 0.72, 0.80], [0.90, 0.60, 0.95, 0.96]])
        order = [0, 1, 2, 3]
        np.testing.assert_array_equal(S.good_enough_choice(T, order, 0.0), [3, 3])
        np.testing.assert_array_equal(S.good_enough_choice(T, order, 0.02), [3, 2])
        np.testing.assert_array_equal(S.good_enough_choice(T, order, 0.10), [1, 0])

    def test_class_batch_uses_class_probabilities_times_table(self):
        n = 8
        Q = np.zeros((self.n, 100)); Q[:, 0] = 0.5; Q[:, 1] = 0.5
        T = np.zeros((100, 9)); T[:, 3] = 0.9; T[0, 5], T[1, 5] = 0.95, 0.80; T[:, S.OWN] = 0.3
        pol = dict(family="class-batch", margin=0.03, order=[S.OWN, 4, 5, 0, 3], table=T.tolist())
        bt = np.arange(n)[None]
        calls, lab = S.simulate2(pol, bt, self.preds, self.confs, self.P, self.ref, self.mnl, Q)
        np.testing.assert_array_equal(lab[0], np.full(n, 5))           # 0.875 >= 0.9 - 0.03
        self.assertEqual(calls[0][1], [(5, n)])
        pol["margin"] = 0.01
        _, lab = S.simulate2(pol, bt, self.preds, self.confs, self.P, self.ref, self.mnl, Q)
        np.testing.assert_array_equal(lab[0], np.full(n, self.ref))
        self.assertIn("class-batch", S.BATCH_LEVEL)

    def test_family_own_locks(self):
        try:
            from hpc.a40_routers2 import family_own_locks
        except Exception as exc:  # pragma: no cover
            self.skipTest(repr(exc))
        mk = lambda name, gap, lat, en: dict(family="head-batch", batch=1, policy=dict(name=name), acc=84 + gap, gap_pp=gap,
                                              lift_pp=0.5, cost=dict(latency=lat, energy=en), saving_pct=dict(latency=1, energy=1),
                                              shares=[0] * 9)
        grid = [mk("a", -0.5, 1.0, 3.0), mk("b", -0.9, 2.0, 1.0), mk("c", -2.0, 0.1, 0.1),
                dict(mk("x", -3.0, 0.1, 0.1), family="class-batch")]
        main = {"head-batch|1|latency|budget": dict(family="head-batch", batch=1, fallback=False, policy=dict(name="a"))}
        own = family_own_locks(grid, main, ["head-batch", "class-batch"], [1])
        self.assertEqual(own["head-batch|1|latency|family-own"]["policy"]["name"], "a")
        self.assertTrue(own["head-batch|1|latency|family-own"]["selected"])
        self.assertEqual(own["head-batch|1|energy|family-own"]["policy"]["name"], "b")
        self.assertFalse(own["head-batch|1|energy|family-own"]["selected"])
        self.assertFalse(own["class-batch|1|latency|family-own"]["within_budget"])
        self.assertEqual(own["class-batch|1|latency|family-own"]["policy"]["name"], "x")


if __name__ == "__main__":
    unittest.main()
