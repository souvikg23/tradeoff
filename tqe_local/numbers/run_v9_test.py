"""Runs the pre-specified v9 test AFTER prereg_v9.json is committed and public.
G = Var[dC/d theta_{1,m}] (RY) or of the first-layer RY on m (RX-RY-RZ) for every case, arm
and rotation set, n = 3..10, L = 1..8, 1e5 samples per cell, independent stream per cell
(seed offset 700000, different from the predictor's streams); cells with relative SE > 0.05
rerun at min(2e6, 1.3 S (relSE/0.05)^2). Writes numbers/v9_test.csv (resumable)."""
import os, sys, zlib, multiprocessing as mp
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
import prereg_v9 as P
def cell(t):
    case, arm, r, n, L, S = t
    import clifford_v9 as V
    rots = P.ROTS[r]; m = P.NEW[case][1]; e = P.edges(case, arm, n); j = m * len(rots) + (1 if r == 'XYZ' else 0)
    v, se = V.grad_var(n, L, lambda l: [('cx', a, b) for a, b in e], m, j, S, rots,
                       seed=zlib.crc32(f'{case}{arm}{r}'.encode()) % 100000 + 1000 * n + L + 700000)
    return dict(case=case, arm=arm, rots=r, n_qubits=n, n_layers=L, var=v, se=se, samples=S)
if __name__ == '__main__':
    f = os.path.join(H, 'v9_test.csv')
    if not os.path.exists(f):
        tasks = [(c, a, r, n, L, 100000) for c in P.NEW for a in ('orig', 'flip') for r in P.ROTS for n in range(3, 11) for L in range(1, 9)]
        with mp.Pool(2) as pool: pd.DataFrame(pool.map(cell, tasks, chunksize=8)).to_csv(f, index=False)
    d = pd.read_csv(f); rel = d.se / d['var']
    bad = d[(d['var'] == 0) | (rel > 0.05)]
    tasks = [(c, a, r, n, L, 2000000 if v == 0 else int(min(2e6, 1.3 * s * (se / v / 0.05) ** 2)))
             for c, a, r, n, L, v, se, s in zip(bad.case, bad.arm, bad.rots, bad.n_qubits, bad.n_layers, bad['var'], bad.se, bad.samples)]
    print(len(tasks), 'cells to refine', flush=True)
    if tasks:
        with mp.Pool(2) as pool: new = pd.DataFrame(pool.map(cell, tasks))
        key = ['case', 'arm', 'rots', 'n_qubits', 'n_layers']
        d = pd.concat([d.set_index(key).drop(new.set_index(key).index), new.set_index(key)]).reset_index(); d.to_csv(f, index=False)
    print('done', flush=True)
