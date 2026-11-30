import unittest

import numpy as np

from hpc import evo_search as ES


def synthetic(n=4000, k=4, b=16, seed=0):
    """3 classifiers: 0 cheap, 1 mid, 2 = reference. Image difficulty is feature 0; the cheap model is
    right on easy images only. Requests are sorted-ish so pooled difficulty varies between requests."""
    rng = np.random.default_rng(seed)
    feats = rng.standard_normal((n, k))
    hard = feats[:, 0]
    correct = np.stack([hard < 0.0, hard < 0.8, np.ones(n, bool) & (rng.random(n) < 0.9)])
    order = np.argsort(hard + 0.7 * rng.standard_normal(n))
    bt = order[: (n // b) * b].reshape(-1, b)
    return feats, correct, bt


class EvoSearchTests(unittest.TestCase):
    def setUp(self):
        self.feats, self.correct, self.bt = synthetic()
        self.ref = 2
        self.cost = np.array([0.2, 0.5, 1.0])

    def problem(self, stat, allow):
        Sr = ES.pool(self.feats, self.bt, stat)
        mu, sd = Sr.mean(0), np.maximum(Sr.std(0), 1e-6)
        return ES.Problem((Sr - mu) / sd, ES.batch_accuracy(self.correct, self.bt), self.cost, self.ref, allow), mu, sd

    def test_init_genome_is_fixed_reference(self):
        prob, _, _ = self.problem("mean", 0.0)
        th = ES.init_genome(3, prob.d, self.ref)
        fit, gap, cost = prob.evaluate(th[None])
        self.assertAlmostEqual(gap[0], 0.0)
        self.assertAlmostEqual(cost[0], 1.0)
        np.testing.assert_allclose(prob.shares(th), [0, 0, 1])

    def test_pool_shapes_and_std(self):
        self.assertEqual(ES.pool(self.feats, self.bt, "mean").shape, (len(self.bt), 4))
        self.assertEqual(ES.pool(self.feats, self.bt, "meanstd").shape, (len(self.bt), 8))
        one = np.arange(len(self.feats))[:, None]
        self.assertTrue(np.all(ES.pool(self.feats, one, "meanstd")[:, 4:] == 0))

    def test_searches_beat_fixed_reference_within_allowance(self):
        for algo in ("cmaes", "ga"):
            prob, _, _ = self.problem("mean", 1.0)
            x0 = ES.init_genome(3, prob.d, self.ref)
            f = lambda X: prob.evaluate(X)[0]
            th, fbest, hist = (ES.cmaes(f, x0, 0.5, 120, popsize=16, seed=1) if algo == "cmaes"
                               else ES.ga(f, x0, 0.5, 60, popsize=32, seed=1))
            _, gap, cost = prob.evaluate(th[None])
            self.assertLess(cost[0], 0.9, algo)
            self.assertGreaterEqual(gap[0], -1.0 - 1e-9, algo)
            self.assertLessEqual(fbest, f(x0[None])[0], algo)
            self.assertTrue(all(a >= b - 1e-12 for a, b in zip(hist, hist[1:])) or algo == "cmaes")

    def test_penalty_dominates_cost(self):
        prob, _, _ = self.problem("mean", 0.0)
        cheap = ES.init_genome(3, prob.d, 0)                 # always the cheap model
        fit, gap, cost = prob.evaluate(cheap[None])
        self.assertLess(gap[0], -5)
        self.assertGreater(fit[0], 1.0)                      # worse than fixed reference (fitness ~1)

    def test_policy_choice_matches_problem(self):
        prob, mu, sd = self.problem("meanstd", 0.5)
        th = np.random.default_rng(3).standard_normal(3 * (prob.d + 1))
        W, b = ES.split_genome(th, 3, prob.d)
        pol = dict(pca_mean=np.zeros(4), pca=np.eye(4), stat="meanstd", mu=mu, sd=sd, W=W, b=b)
        np.testing.assert_array_equal(ES.policy_choice(pol, self.feats, self.bt), prob.choices(th[None])[0])

    def test_training_requests(self):
        rng = np.random.default_rng(0)
        self.assertEqual(ES.training_requests(8000, 1, rng).shape, (8000, 1))
        r = ES.training_requests(8000, 128, rng)
        self.assertEqual(r.shape[1], 128)
        self.assertTrue(all(len(set(row)) == 128 for row in r[:62]))


if __name__ == "__main__":
    unittest.main()
