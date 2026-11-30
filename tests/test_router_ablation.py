import unittest

import numpy as np

from hpc import router_ablation as RA


class RouterAblationTests(unittest.TestCase):
    def test_auroc_and_brier(self):
        y = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], bool)
        P = np.array([[0.9, 0.8], [0.7, 0.1], [0.2, 0.6], [0.1, 0.3]])
        m = RA.metrics(P, y, ["a", "b"])
        self.assertAlmostEqual(m["auroc"]["a"], 1.0)
        self.assertAlmostEqual(m["auroc"]["b"], 1.0)
        self.assertAlmostEqual(m["brier"]["a"], np.mean((P[:, 0] - y[0]) ** 2))
        self.assertTrue(np.isnan(RA.auroc([0.1, 0.2], [True, True])))
        self.assertAlmostEqual(RA.auroc([0.9, 0.1], [False, True]), 0.0)

    def test_markdown(self):
        r = dict(auroc=dict(resnet101=0.7, mobilenetv3_large=0.8), mean_auroc=0.75, mean_brier=0.2, params=1000,
                 latency={"1": dict(median_ms=0.1), "32": dict(median_ms=0.2), "128": dict(median_ms=0.3)})
        md = RA.markdown(dict(routers={nm: r for nm in RA.ROUTERS}, eval_images=2000, tinycnn_pre40k_accuracy_eval=40.0), "t")
        self.assertIn("tinycnn-e2e-3k", md)


if __name__ == "__main__":
    unittest.main()
