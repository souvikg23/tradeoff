"""v9 (post hoc, exploratory): Pauli-path statistics for the orientation effect.

In the Clifford sampler each sample gives g = (C(+) - C(-))/2 in {-1, 0, +1}, so
G = P(g != 0). Propagating Z_m backwards, a sample contributes only if the Pauli string
reaching the input is diagonal (I/Z on every qubit) at both shift points. Two things can
prevent that:
  (a) weight: every non-identity site after a random rotation is diagonal only with some
      probability, so heavier strings are less likely to survive;
  (b) Y-trapping (RY layers only): RY(k pi/2) leaves Y unchanged, so a Y created by an
      entangling gate on a qubit that only ever sees RY can never be rotated back to Z.
      With RX-RY-RZ layers no Pauli is trapped.
For each case and each circuit (original / re-oriented) and rotation set, we record per
sample: the support size of the string after the outermost-to-innermost layers, whether it
contains a Y at the input, and g != 0. Predictor: RY: E[1{no Y} 2^-w]; RX-RY-RZ: E[3^-w]. Writes numbers/v9_paths.csv."""
import os, sys, zlib, multiprocessing as mp
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
PAIRS = {'linear_q0': ('linear', 'linear_in0', 0), 'hh_q0': ('heavy_hex_true', 'heavy_hex_true_rev01', 0),
         'hh_q1': ('heavy_hex_true', 'heavy_hex_true_rev01', 1), 'grid_q0': ('grid', 'grid_in0', 0), 'grid_q1': ('grid', 'grid_out1', 1)}
S = 40000
def edges(topo, n):
    import ansatze as A
    e = A.oriented_edges(topo, n) if topo in A.ORIENTED else A.base_edges(topo, n)
    return lambda layer: [('cx', a, b) for a, b in e]
def cell(task):
    case, arm, rots, n, L = task
    import clifford_v9 as V
    b, f, m = PAIRS[case]; topo = b if arm == 'orig' else f
    R = len(rots); j = m * R + (1 if R == 3 else 0)
    rng = np.random.default_rng(zlib.crc32(f'{case}{arm}{rots}'.encode()) % 100000 + 1000 * n + L)
    K = rng.integers(0, 4, size=(S, n * L * R))
    gf = edges(topo, n)
    # string just before the first rotation layer (after undoing everything else), at the + shift
    x, z, r, rec = V.propagate(n, L, gf, m, K, rots, record=True)
    Kp, Km = K.copy(), K.copy(); Kp[:, j] = (K[:, j] + 1) % 4; Km[:, j] = (K[:, j] - 1) % 4
    g = 0.5 * (V.expval(n, L, gf, m, Kp, rots) - V.expval(n, L, gf, m, Km, rots))
    # string just before the first rotation layer: weight and whether it holds a Y
    w = (x | z).sum(axis=1); y = (x & z).any(axis=1)
    # structural predictors: RY maps a random non-identity X/Z site to a diagonal one with prob 1/2
    # and never removes Y; random RX-RY-RZ maps any non-identity site to a diagonal one with prob 1/3
    pred = np.where(y, 0.0, 0.5 ** w) if R == 1 else (1 / 3) ** w
    return dict(case=case, arm=arm, rots=''.join(rots), n_qubits=n, n_layers=L,
                G=float((g != 0).mean()), pred=float(pred.mean()),
                mean_w=float(w.mean()), p_y=float(y.mean()))
if __name__ == '__main__':
    tasks = [(c, a, rots, n, L) for c in PAIRS for a in ('orig', 'flip') for rots in (('Y',), ('X', 'Y', 'Z'))
             for n in range(3, 11) for L in range(1, 9) if PAIRS[c][2] < n]
    with mp.Pool(2) as pool:
        rows = pool.map(cell, tasks, chunksize=8)
    pd.DataFrame(rows).to_csv(os.path.join(H, 'v9_paths.csv'), index=False); print('done', len(rows))
