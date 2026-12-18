"""
clifford_v9.py
==============
Clifford sampler used for the v9 analyses (post hoc). Same estimator as clifford_checks.py
(exact 4-point angle quadrature, Monte Carlo over angle assignments, E[g^2] with g the
parameter-shift gradient), generalised to
  * layer-dependent entangling blocks and CZ gates: gates_fn(layer) -> [(kind, a, b)],
    kind 'cx' (control a, target b) or 'cz';
  * any per-layer rotation sequence from {X, Y, Z};
  * optional Pauli-path statistics of the backward-propagated observable (pauli_stats).
Verified against a statevector in test_clifford_v9.py.
"""
import numpy as np
from clifford_checks import TAB, _cnot


def _cz(x, z, r, a, b):
    r ^= x[:, a] & x[:, b] & (z[:, a] ^ z[:, b])
    z[:, a] ^= x[:, b]
    z[:, b] ^= x[:, a]


def _rot(x, z, r, q, axis, k):
    p = x[:, q] + 2 * z[:, q]
    t = TAB[axis][k, p]
    r ^= t[:, 1]
    x[:, q] = t[:, 0] & 1
    z[:, q] = t[:, 0] >> 1


def propagate(n, L, gates_fn, m, K, rots=('Y',), obs='Z', record=False):
    """Backward-propagate obs_m through the circuit for every sample row of K.
    Returns (x, z, r) at the input, and, if record, a list of per-layer support sizes
    (after each layer's entangling block is undone) of shape L x S, outermost layer first."""
    S, R = K.shape[0], len(rots)
    x = np.zeros((S, n), np.uint8); z = np.zeros((S, n), np.uint8); r = np.zeros(S, np.uint8)
    if obs in ('Z', 'Y'): z[:, m] = 1
    if obs in ('X', 'Y'): x[:, m] = 1
    if obs == 'Y': r ^= 0  # Y = (x=1,z=1) in this convention
    rec = []
    for layer in reversed(range(L)):
        for kind, a, b in reversed(gates_fn(layer)):
            (_cnot if kind == 'cx' else _cz)(x, z, r, a, b)
        if record: rec.append((x | z).sum(axis=1).copy())
        for q in range(n):
            for ri in reversed(range(R)):
                _rot(x, z, r, q, rots[ri], K[:, (layer * n + q) * R + ri])
    return x, z, r, rec


def expval(n, L, gates_fn, m, K, rots=('Y',), obs='Z', init='0'):
    x, z, r, _ = propagate(n, L, gates_fn, m, K, rots, obs)
    # <0|P|0> nonzero iff no X/Y; <+|P|+> nonzero iff no Z/Y
    ok = ~x.any(axis=1) if init == '0' else ~z.any(axis=1)
    return np.where(ok, 1.0 - 2.0 * r, 0.0)


def grad_var(n, L, gates_fn, m, j, S, rots=('Y',), seed=0, chunk=20000, obs='Z', init='0'):
    """Var of dC/d theta_j (int j) or all-parameter mean variance (j='all'). (var, se)."""
    rng = np.random.default_rng(seed)
    P = n * L * len(rots); out = []; done = 0
    while done < S:
        s = min(chunk, S - done)
        K = rng.integers(0, 4, size=(s, P))
        J = rng.integers(0, P, size=s) if j == 'all' else np.full(s, j)
        rows = np.arange(s); Kp, Km = K.copy(), K.copy()
        Kp[rows, J] = (K[rows, J] + 1) % 4; Km[rows, J] = (K[rows, J] - 1) % 4
        out.append(0.5 * (expval(n, L, gates_fn, m, Kp, rots, obs, init) - expval(n, L, gates_fn, m, Km, rots, obs, init)))
        done += s
    g2 = np.concatenate(out) ** 2
    return float(g2.mean()), float(g2.std() / np.sqrt(len(g2)))
