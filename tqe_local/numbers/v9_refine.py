"""Refines cells of v9_sweep.csv with relative SE > 0.05 (or zero variance): reruns with
S = min(2e6, 1.3 * S * (relSE/0.05)^2) (2e6 for zero-variance cells) on a NEW random stream
(seed + 500000), replacing the cell. Cells in the paper's windows (n<=10, L<=8) go first."""
import os, sys, zlib, multiprocessing as mp
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
import v9_sweep as W
def cell(t):
    case, n, L, S = t
    import clifford_v9 as V, time
    m = W.MQ.get(case, 0); t0 = time.time()
    v, se = V.grad_var(n, L, W.gates_fn(case, n), m, m, S, seed=zlib.crc32(case.encode()) % 100000 + 1000 * n + L + 500000)
    return dict(case=case, n_qubits=n, n_layers=L, var=v, se=se, samples=S, seconds=round(time.time() - t0, 2))
if __name__ == '__main__':
    f = os.path.join(H, 'v9_sweep.csv'); d = pd.read_csv(f)
    rel = d.se / d['var']
    bad = d[(d['var'] == 0) | (rel > 0.05)].copy()
    bad['S'] = [2000000 if v == 0 else int(min(2e6, 1.3 * s * (se / v / 0.05) ** 2)) for v, se, s in zip(bad['var'], bad.se, bad.samples)]
    bad['pri'] = ~((bad.n_qubits <= 10) & (bad.n_layers <= 8))
    bad = bad.sort_values(['pri', 'S'])
    tasks = list(zip(bad.case, bad.n_qubits, bad.n_layers, bad.S)); print(len(tasks), 'cells', flush=True)
    part = os.path.join(H, 'v9_refine_part.csv')
    with mp.Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(cell, tasks), 1):
            pd.DataFrame([r]).to_csv(part, mode='a', header=not os.path.exists(part), index=False)
            if i % 20 == 0: print(i, flush=True)
    new = pd.read_csv(part); key = ['case', 'n_qubits', 'n_layers']
    d = pd.concat([d.set_index(key).drop(new.set_index(key).index), new.set_index(key)]).reset_index()
    d.to_csv(f, index=False); os.remove(part); print('done', flush=True)
