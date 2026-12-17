"""
clifford_mc.py
==============
Gradient variance of a hardware-efficient RY + CNOT circuit by exact Clifford sampling
(the principle of Heyraud et al., PRX Quantum 4, 040335 (2023)).

For C = <Z_m> and angles theta drawn uniformly from [0, 2 pi), the squared gradient
(dC/d theta_j)^2 is a trigonometric polynomial of degree <= 2 in every angle. Its uniform
average therefore equals its average over theta in {0, pi/2, pi, 3pi/2} for every angle,
exactly. At those angles every RY is a Clifford gate, and so are the two parameter-shift
points theta_j +- pi/2. Hence

    Var_theta[dC/d theta_j] = E_{k in {0,1,2,3}^p}[(dC/d theta_j)^2] - (E[...])^2,

and each term is the expectation of a Pauli string on |0...0>, computed by propagating
Z_m backwards (Heisenberg picture) through the Clifford circuit. We estimate the average
over the 4^p angle assignments by Monte Carlo over S assignments, vectorised over samples.

Gate conventions (Heisenberg conjugation U^dag P U, verified against PennyLane in
test_clifford_mc.py):
  RY(k pi/2): k=0 identity; k=1: Z -> -X, X -> Z; k=2: X -> -X, Z -> -Z; k=3: Z -> X, X -> -Z;
              Y unchanged in all cases.
  CNOT(c, t): Aaronson-Gottesman update.
"""
import numpy as np


def _cnot(x, z, r, c, t):
    r ^= x[:, c] & z[:, t] & (x[:, t] ^ z[:, c] ^ 1)
    x[:, t] ^= x[:, c]
    z[:, c] ^= z[:, t]


def _ry(x, z, r, q, k):
    """Conjugate qubit q by RY(k pi/2), k an int array over samples."""
    xq, zq = x[:, q].copy(), z[:, q].copy()
    onlyx = xq & (1 - zq)
    onlyz = zq & (1 - xq)
    odd = (k & 1).astype(bool)
    # k = 2: sign flip for X or Z (not Y)
    r ^= np.where(k == 2, onlyx | onlyz, 0).astype(r.dtype)
    # k = 1: Z -> -X (flip if Z), X -> Z ; k = 3: Z -> X, X -> -Z (flip if X)
    r ^= np.where(k == 1, onlyz, 0).astype(r.dtype)
    r ^= np.where(k == 3, onlyx, 0).astype(r.dtype)
    swap = odd & ((onlyx | onlyz).astype(bool))
    x[:, q] = np.where(swap, zq, xq)
    z[:, q] = np.where(swap, xq, zq)


def expval_Z(n, L, edges_fn, m, K):
    """<Z_m> for every sample row of K (shape S x n*L, entries 0..3; index layer*n + q).
    edges_fn(layer) -> list of (control, target) CNOTs applied in that order."""
    S = K.shape[0]
    x = np.zeros((S, n), np.uint8); z = np.zeros((S, n), np.uint8); r = np.zeros(S, np.uint8)
    z[:, m] = 1
    for layer in reversed(range(L)):
        for c, t in reversed(edges_fn(layer)):
            _cnot(x, z, r, c, t)
        for q in range(n):
            _ry(x, z, r, q, K[:, layer * n + q])
    ok = ~x.any(axis=1)
    return np.where(ok, 1.0 - 2.0 * r, 0.0)


def grad_var(n, L, edges_fn, m, j, S, seed=0, chunk=20000):
    """Var over uniform angles of dC/d theta_j, C = <Z_m>, by Clifford sampling.
    Returns (variance, standard error)."""
    rng = np.random.default_rng(seed)
    vals = []
    done = 0
    while done < S:
        s = min(chunk, S - done)
        K = rng.integers(0, 4, size=(s, n * L))
        Kp, Km = K.copy(), K.copy()
        Kp[:, j] = (K[:, j] + 1) % 4
        Km[:, j] = (K[:, j] - 1) % 4
        g = 0.5 * (expval_Z(n, L, edges_fn, m, Kp) - expval_Z(n, L, edges_fn, m, Km))
        vals.append(g)
        done += s
    g = np.concatenate(vals)
    v = g.var()
    se = np.sqrt(np.var((g - g.mean()) ** 2) / len(g))
    return float(v), float(se)
