import unittest

import numpy as np

from hpc import a40_cascades as K


class CascadeHelperTests(unittest.TestCase):
    def setUp(self):
        # 3 models: 0 = cheap mid, 1 = first (MNL role), 2 = reference
        self.ref, self.first = 2, 1
        self.preds = np.array([[0, 1, 2, 9], [0, 5, 6, 3], [0, 1, 2, 3]])
        self.conf = np.array([0.99, 0.2, 0.5, 0.9])
        self.conf8 = np.array([0.1, 0.9, 0.5, 0.3])

    def test_threshold_share(self):
        c = np.linspace(0, 1, 101)
        self.assertAlmostEqual((c < K.threshold(c, 0.25)).mean(), 0.25, places=2)

    def test_cascade_and_resolve(self):
        pol = dict(family="cascade", t=0.6)
        bt = np.array([[0, 1, 2, 3]])
        calls, lab = K.simulate(pol, bt, self.preds, self.conf, self.conf8, self.ref, self.first)
        np.testing.assert_array_equal(lab[0], [1, 2, 2, 1])
        self.assertEqual(calls[0], (1, [(2, 2)], False))

    def test_two_threshold_verify_escalates_disagreements(self):
        pol = dict(family="two-threshold", t_hard=0.3, t_mid=0.95, mid=0, verify=True)
        bt = np.array([[0, 1, 2, 3]])
        calls, lab = K.simulate(pol, bt, self.preds, self.conf, self.conf8, self.ref, self.first)
        # image 1 hard -> R; images 2, 3 medium -> model 0; 2 disagrees (2 vs 6) and 3 disagrees (9 vs 3)
        np.testing.assert_array_equal(lab[0], [1, 2, 2, 2])
        self.assertEqual(calls[0], (1, [(0, 2), (2, 3)], True))
        pol["verify"] = False
        _, lab = K.simulate(pol, bt, self.preds, self.conf, self.conf8, self.ref, self.first)
        np.testing.assert_array_equal(lab[0], [1, 2, 0, 0])

    def test_greedy_fixed_k_and_b1_threshold(self):
        pol = dict(family="greedy-r8", share=0.5, t=0.4)
        calls, lab = K.simulate(pol, np.array([[0, 1, 2, 3]]), self.preds, self.conf, self.conf8, self.ref, self.first)
        np.testing.assert_array_equal(lab[0], [2, 1, 1, 2])
        self.assertEqual(calls[0][0], "r8")
        _, lab1 = K.simulate(pol, np.arange(4)[:, None], self.preds, self.conf, self.conf8, self.ref, self.first)
        np.testing.assert_array_equal(lab1[:, 0], [2, 1, 1, 2])

    def test_batch_rerun_whole_request(self):
        pol = dict(family="batch-rerun", t=0.7)
        _, lab = K.simulate(pol, np.array([[0, 1], [2, 3]]), self.preds, self.conf, self.conf8, self.ref, self.first)
        np.testing.assert_array_equal(lab, [[2, 2], [1, 1]])  # means 0.595 and 0.70

    def test_class_table_and_jump(self):
        correct = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 1, 0]], bool)
        pred_first = np.array([0, 0, 1, 1])
        T, n_c = K.class_table(correct, pred_first, np.ones(4, bool), shrink=0.0, classes=2)
        np.testing.assert_allclose(T, [[1.0, 0.0, 0.5], [0.0, 0.0, 0.5]])
        ch = K.table_choice(T, order=[0, 1, 2], ref=2)
        np.testing.assert_array_equal(ch, [0, 2])
        pol = dict(family="jump-class", t=0.95, choice=[0, 2], verify=False)
        preds = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]])
        _, lab = K.simulate(pol, np.array([[0, 1, 2, 3]]), preds, np.array([0.99, 0.5, 0.5, 0.5]), self.conf8, 2, 1)
        np.testing.assert_array_equal(lab[0], [1, 0, 2, 2])

    def test_random_control_and_lock(self):
        correct = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], bool)
        lab = np.array([[0, 0, 1, 1]])
        got, rnd = K.accuracy_and_random(correct, np.array([[0, 1, 2, 3]]), lab, False)
        self.assertEqual(got.mean(), 1.0)
        self.assertAlmostEqual(rnd.mean(), 0.5)
        cands = [dict(acc=84.0, cost=dict(latency=1.0)), dict(acc=83.5, cost=dict(latency=0.5)),
                 dict(acc=82.0, cost=dict(latency=0.1))]
        self.assertEqual(K.lock_choice(cands, 84.0, "latency", 1.0)["acc"], 83.5)
        self.assertEqual(K.lock_choice(cands, 84.0, "latency", 0.0)["acc"], 84.0)

    def test_request_cost_and_pad(self):
        table = dict(first={"1": {"8": [1.0, 10.0]}}, sub={"2": [None, [0.5, 5]] + [[0.6, 6]] * 127}, sync=[0.05, 0.5])
        self.assertAlmostEqual(K.request_cost((1, [(2, 1)], True), 8, table, "latency"), 1.55)
        self.assertEqual(K.pad_size(5, 1.0, 0.8), 8)
        self.assertEqual(K.pad_size(5, 0.8, 1.0), 5)
        self.assertEqual(K.pad_size(8, 1.0, 0.5), 8)


if __name__ == "__main__":
    unittest.main()
