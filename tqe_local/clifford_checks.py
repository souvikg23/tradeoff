"""
clifford_checks.py
==================
Generalised Clifford sampler for the round-4 reviewer checks (post hoc).

Extends clifford_mc.py to (i) any per-layer sequence of single-qubit rotations from
{RX, RY, RZ} (each still has degree <= 2 per angle in the squared gradient, so the
4-point angle average is exact), and (ii) the all-parameter variance
mean_j Var[dC/d theta_j], estimated by drawing j uniformly per sample (unbiased, because
E[dC/d theta_j] = 0 for every j under uniform periodic angles).

Pauli codes: 0=I, 1=X (x=1,z=0), 2=Z (x=0,z=1), 3=Y (x=1,z=1).
Heisenberg conjugation by R_a(k pi/2): for the cyclic triple (a, b, c),
k=1: b -> -c, c -> b; k=2: b -> -b, c -> -c; k=3: b -> c, c -> -b; a unchanged.
(Consistent with clifford_mc._ry for a=Y, (Y,Z,X).) Verified against a statevector
in test_clifford_checks.py.
"""
import numpy as np

_P = {'I': 0, 'X': 1, 'Z': 2, 'Y': 3}
_CYC = {'X': ('Y', 'Z'), 'Y': ('Z', 'X'), 'Z': ('X', 'Y')}
# TAB[axis][k][p] = (new p, sign flip)
TAB = {}
for a, (b, c) in _CYC.items():
    t = np.zeros((4, 4, 2), np.uint8)
    for k in range(4):
        for p in range(4):
            t[k, p] = (p, 0)
        B, C = _P[b], _P[c]
        if k == 1: t[k, B] = (C, 1); t[k, C] = (B, 0)
        if k == 2: t[k, B] = (B, 1); t[k, C] = (C, 1)
        if k == 3: t[k, B] = (C, 0); t[k, C] = (B, 1)
    TAB[a] = t


def _cnot(x, z, r, c, t):
    r ^= x[:, c] & z[:, t] & (x[:, t] ^ z[:, c] ^ 1)
    x[:, t] ^= x[:, c]
    z[:, c] ^= z[:, t]


def _rot(x, z, r, q, axis, k):
    p = x[:, q] + 2 * z[:, q]
    t = TAB[axis][k, p]
    np_ = t[:, 0]
    r ^= t[:, 1]
    x[:, q] = np_ & 1
    z[:, q] = np_ >> 1


def expval_Z(n, L, edges, m, K, rots=('Y',)):
    """<Z_m>; K shape S x (L*n*len(rots)), index ((layer*n)+q)*R + r. Each layer: rotations
    (in order rots) on every qubit, then the CNOTs in `edges` in order."""
    S, R = K.shape[0], len(rots)
    x = np.zeros((S, n), np.uint8); z = np.zeros((S, n), np.uint8); r = np.zeros(S, np.uint8)
    z[:, m] = 1
    for layer in reversed(range(L)):
        for c, t in reversed(edges):
            _cnot(x, z, r, c, t)
        for q in range(n):
            for ri in reversed(range(R)):
                _rot(x, z, r, q, rots[ri], K[:, (layer * n + q) * R + ri])
    ok = ~x.any(axis=1)
    return np.where(ok, 1.0 - 2.0 * r, 0.0)


def grad_var(n, L, edges, m, j, S, rots=('Y',), seed=0, chunk=20000):
    """Var of dC/d theta_j (j int), or the all-parameter mean variance (j='all').
    Returns (variance, standard error)."""
    rng = np.random.default_rng(seed)
    P = n * L * len(rots)
    vals = []; done = 0
    while done < S:
        s = min(chunk, S - done)
        K = rng.integers(0, 4, size=(s, P))
        J = rng.integers(0, P, size=s) if j == 'all' else np.full(s, j)
        rows = np.arange(s)
        Kp, Km = K.copy(), K.copy()
        Kp[rows, J] = (K[rows, J] + 1) % 4
        Km[rows, J] = (K[rows, J] - 1) % 4
        vals.append(0.5 * (expval_Z(n, L, edges, m, Kp, rots) - expval_Z(n, L, edges, m, Km, rots)))
        done += s
    g = np.concatenate(vals)
    sq = g ** 2
    # mean gradient is zero exactly; use E[g^2] (unbiased) and its SE
    return float(sq.mean()), float(sq.std() / np.sqrt(len(sq)))
