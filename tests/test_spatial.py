"""Exactness checks: max-sum on the contour tree must find the best labelling
that brute force finds; ICM must never increase the MRF energy."""
import itertools
import math

import numpy as np

from floodmap.spatial import contour_tree, hmct, log_odds, mrf_icm


def hmct_score(y, u, parents, lam):
    log_rho, log_brk = math.log1p(-math.exp(-lam)), -lam
    s = float((u * y).sum())
    for v in range(len(y)):
        ps = [p for p in parents[v] if p >= 0]
        if ps:
            wet = all(y[p] for p in ps)
            s += log_rho if (y[v] == wet) else log_brk
    return s


def test_hmct_matches_brute_force(trials=300):
    rng = np.random.default_rng(1)
    for t in range(trials):
        h, w = rng.integers(2, 4), rng.integers(2, 4)
        dem = rng.normal(size=(h, w)).astype(np.float32)
        if t % 3 == 0:
            dem = np.round(dem)  # ties in elevation
        p = rng.uniform(0.01, 0.99, size=(h, w))
        valid = rng.uniform(size=(h, w)) > 0.2
        lam = float(rng.choice([0.5, 2.0, 8.0]))
        tree = contour_tree(dem)
        u = log_odds(p, valid).ravel()
        best = max(hmct_score(np.array(c), u, tree[1], lam)
                   for c in itertools.product([0, 1], repeat=h * w))
        # invalid pixels are free, so compare the score of the full MAP labelling
        from floodmap.spatial import _max_sum
        y = _max_sum(tree[0], tree[1], u, lam).astype(int)
        got = hmct_score(y, u, tree[1], lam)
        assert abs(got - best) < 1e-9, (t, got, best)


def test_tree_is_a_single_tree():
    rng = np.random.default_rng(2)
    dem = rng.normal(size=(40, 30))
    order, parents = contour_tree(dem)
    child_count = np.zeros(dem.size, int)
    for v in range(dem.size):
        for p in parents[v]:
            if p >= 0:
                child_count[p] += 1
                assert dem.ravel()[p] <= dem.ravel()[v]  # parents are lower
    assert child_count.max() == 1               # every node drains into one place above it
    assert (child_count == 0).sum() == 1        # exactly one top node


def mrf_energy(y, u, valid, beta):
    e = -(u * y).sum()
    yv = y & valid
    e += beta * ((yv[1:, :] != yv[:-1, :]) & valid[1:, :] & valid[:-1, :]).sum()
    e += beta * ((yv[:, 1:] != yv[:, :-1]) & valid[:, 1:] & valid[:, :-1]).sum()
    return e


def test_icm_lowers_energy():
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = rng.uniform(size=(64, 64))
        valid = rng.uniform(size=(64, 64)) > 0.1
        u = log_odds(p, valid)
        for beta in (0.5, 2.0, 8.0):
            y0 = valid & (u >= 0)
            y = mrf_icm(p, valid, beta)
            assert mrf_energy(y, u, valid, beta) <= mrf_energy(y0, u, valid, beta) + 1e-9
            assert not (y & ~valid).any()


if __name__ == "__main__":
    test_tree_is_a_single_tree(); print("tree structure: ok")
    test_hmct_matches_brute_force(); print("HMCT max-sum = brute force on 300 random terrains: ok")
    test_icm_lowers_energy(); print("ICM never raises the MRF energy: ok")
