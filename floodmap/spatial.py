"""The two spatial models applied to classifier probabilities.

Both take evidence from the same place: the log-odds of the pixel classifier,
u = log p - log(1 - p). Pixels outside the valid mask carry no evidence and are
never scored. Each model has exactly one strength parameter, tuned per fold.

MRF (M2, M4): Potts model on the 4-neighbour grid,
    E(y) = -sum_i log P(y_i | x_i) + beta * #{neighbour pairs with y_i != y_j},
minimised by iterated conditional modes (ICM) from the classifier's labels.

HMCT (M5): hidden Markov contour tree (Jiang & Sainju, KDD 2019; HMCT-PP as a
post-processor). Pixels are nodes of the join tree of the elevation surface:
each pixel's parents are the lower regions it drains into. Water can only
stand at a pixel if the lower places it drains into are also flooded:
    P(y_v = 1 | all parents water) = rho,  P(y_v = 1 | any parent dry) = 1 - rho,
with rho = 1 - exp(-lam), so every break in the flow pattern costs lam.
Exact MAP labels by max-sum dynamic programming over the tree. The class prior
is 0.5, matching the class-balanced classifier, so it drops out.
"""
import math

import numpy as np
from numba import njit

CLIP = 1e-6


def log_odds(p, valid):
    q = np.clip(np.nan_to_num(p, nan=0.5).astype(np.float64), CLIP, 1 - CLIP)
    return np.where(valid, np.log(q) - np.log1p(-q), 0.0)


# ---------------------------------------------------------------- MRF / ICM
def _neighbour_sum(a):
    s = np.zeros(a.shape, dtype=np.int16)
    s[1:, :] += a[:-1, :]
    s[:-1, :] += a[1:, :]
    s[:, 1:] += a[:, :-1]
    s[:, :-1] += a[:, 1:]
    return s


def mrf_icm(p, valid, beta, max_sweeps=30):
    u = log_odds(p, valid)
    y = valid & (u >= 0)
    n_valid = _neighbour_sum(valid.astype(np.int16))
    rr, cc = np.indices(valid.shape)
    colours = [valid & ((rr + cc) % 2 == k) for k in (0, 1)]
    for _ in range(max_sweeps):
        changed = 0
        for col in colours:
            n_water = _neighbour_sum(y.astype(np.int16))
            # E(water) <= E(dry)  <=>  u + beta * (2 * n_water - n_valid) >= 0
            want = u + beta * (2 * n_water - n_valid) >= 0
            flip = col & (want != y)
            changed += int(flip.sum())
            y = y ^ flip
        if changed == 0:
            break
    return y


# ---------------------------------------------------------------- HMCT
@njit(cache=True)
def _find(uf, a):
    root = a
    while uf[root] != root:
        root = uf[root]
    while uf[a] != root:
        nxt = uf[a]
        uf[a] = root
        a = nxt
    return root


@njit(cache=True)
def _join_tree(order, h, w):
    """Parents (n, 4), -1 padded. Pixels are added from lowest to highest; each
    distinct already-added region touching the new pixel is merged into it, and
    that region's highest pixel (its union-find root) becomes a parent."""
    n = h * w
    uf = np.arange(n)
    added = np.zeros(n, dtype=np.bool_)
    parents = np.full((n, 4), -1, dtype=np.int64)
    nb = np.empty(4, dtype=np.int64)
    for v in order:
        r = v // w
        c = v - r * w
        m = 0
        if r > 0:
            nb[m] = v - w
            m += 1
        if r < h - 1:
            nb[m] = v + w
            m += 1
        if c > 0:
            nb[m] = v - 1
            m += 1
        if c < w - 1:
            nb[m] = v + 1
            m += 1
        k = 0
        for j in range(m):
            if added[nb[j]]:
                root = _find(uf, nb[j])
                new = True
                for q in range(k):
                    if parents[v, q] == root:
                        new = False
                if new:
                    parents[v, k] = root
                    k += 1
        for q in range(k):
            uf[parents[v, q]] = v
        added[v] = True
    return parents


@njit(cache=True)
def _max_sum(order, parents, u, lam):
    n = u.size
    log_rho = math.log1p(-math.exp(-lam))
    log_brk = -lam
    m1 = np.zeros(n)
    m0 = np.zeros(n)
    dry1 = np.zeros(n, dtype=np.bool_)  # best config under y_v=1 has a dry parent
    dry0 = np.zeros(n, dtype=np.bool_)
    is_parent = np.zeros(n, dtype=np.bool_)
    for v in order:
        s_wet = 0.0
        s_best = 0.0
        all_wet = True
        gap = np.inf
        k = 0
        for q in range(4):
            p = parents[v, q]
            if p < 0:
                break
            k += 1
            is_parent[p] = True
            s_wet += m1[p]
            if m1[p] >= m0[p]:
                s_best += m1[p]
                if m1[p] - m0[p] < gap:
                    gap = m1[p] - m0[p]
            else:
                s_best += m0[p]
                all_wet = False
        if k == 0:  # local minimum of the surface
            m1[v] = u[v]
            m0[v] = 0.0
            continue
        s_dry = s_best - gap if all_wet else s_best
        a, b = s_wet + log_rho, s_dry + log_brk
        if a >= b:
            m1[v] = u[v] + a
        else:
            m1[v] = u[v] + b
            dry1[v] = True
        a, b = s_wet + log_brk, s_dry + log_rho
        if a >= b:
            m0[v] = a
        else:
            m0[v] = b
            dry0[v] = True
    y = np.zeros(n, dtype=np.bool_)
    for t in range(n - 1, -1, -1):
        v = order[t]
        if not is_parent[v]:  # highest pixel: top of the tree
            y[v] = m1[v] >= m0[v]
        if parents[v, 0] < 0:
            continue
        if not (dry1[v] if y[v] else dry0[v]):
            for q in range(4):
                p = parents[v, q]
                if p < 0:
                    break
                y[p] = True
        else:
            all_wet = True
            gap = np.inf
            arg = -1
            for q in range(4):
                p = parents[v, q]
                if p < 0:
                    break
                if m1[p] >= m0[p]:
                    y[p] = True
                    if m1[p] - m0[p] < gap:
                        gap = m1[p] - m0[p]
                        arg = p
                else:
                    y[p] = False
                    all_wet = False
            if all_wet:
                y[arg] = False
    return y


def contour_tree(dem):
    """Processing order and parents of the elevation join tree (reusable)."""
    h, w = dem.shape
    z = np.where(np.isfinite(dem), dem, np.inf).ravel()
    order = np.argsort(z, kind="stable")
    return order, _join_tree(order, h, w)


def hmct(p, valid, tree, lam):
    order, parents = tree
    u = log_odds(p, valid).ravel()
    return _max_sum(order, parents, u, float(lam)).reshape(valid.shape) & valid
