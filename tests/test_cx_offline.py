import numpy as np

from hpc.cx_offline import stratified_shuffle, member_features, softmax


def test_stratified_shuffle_keeps_bins_and_requests():
    rng = np.random.default_rng(0)
    n = 64
    bins = rng.integers(0, 4, n)
    bt = rng.permutation(n)[:56].reshape(7, 8)
    src = stratified_shuffle(n, bins, bt, rng)
    assert sorted(src) == list(range(n))
    assert (bins[src] == bins).all()
    req = np.full(n, -1); req[bt.ravel()] = np.repeat(np.arange(7), 8)
    assert (req[src] == req).all()


def test_member_features_shape():
    p = [softmax(np.random.default_rng(i).normal(size=(5, 100))) for i in range(3)]
    assert member_features(p).shape == (5, 3 * 3 + 3 + 6)
