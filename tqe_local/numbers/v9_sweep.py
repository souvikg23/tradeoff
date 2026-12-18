"""v9 (post hoc): Clifford-sampling replication of the main-sweep diagnostic
G = Var[dC/d theta_{1,m}], C = <Z_m>, RY layers, for all 15 cases of the paper
(11 fitted + 3 held-out + ring), n = 2..12, L = 1..12, with an INDEPENDENT random stream
per case and per cell (seed = crc32(case) + 1000 n + L), so estimates of different cases
are statistically independent (unlike the PennyLane sweeps, which share seeds 0-19).
Pass 1: S = 1e5. Pass 2 (refine.py): cells with relative SE > 0.05 rerun with more samples.
Writes numbers/v9_sweep.csv (resumable)."""
import os, sys, zlib, time, multiprocessing as mp
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
CASES = ['brick', 'linear', 'hh_q0', 'chord', 'star', 'all_to_all', 'path_2', 'path_3', 'path_4', 'path_5',
         'hh_q1', 'hh_q2', 'grid_q0', 'grid_q1', 'ring']
MQ = {'hh_q1': 1, 'hh_q2': 2, 'grid_q1': 1}
def gates_fn(t, n):
    from window_robust_gates import gates
    kind = 'cz' if t == 'brick' else 'cx'
    return lambda layer: [(kind, a, b) for a, b in gates(t, n, layer)]
def cell(task, S=100000):
    t, n, L = task
    import clifford_v9 as V
    m = MQ.get(t, 0); t0 = time.time()
    v, se = V.grad_var(n, L, gates_fn(t, n), m, m, S, seed=zlib.crc32(t.encode()) % 100000 + 1000 * n + L)
    return dict(case=t, n_qubits=n, n_layers=L, var=v, se=se, samples=S, seconds=round(time.time() - t0, 2))
if __name__ == '__main__':
    out = os.path.join(H, 'v9_sweep.csv'); done = set()
    if os.path.exists(out): d = pd.read_csv(out); done = set(zip(d.case, d.n_qubits, d.n_layers))
    tasks = [(t, n, L) for t in CASES for n in range(2, 13) for L in range(1, 13)
             if (t, n, L) not in done and MQ.get(t, 0) < n]
    print(len(tasks), 'cells', flush=True)
    with mp.Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(cell, tasks, chunksize=4), 1):
            pd.DataFrame([r]).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
            if i % 200 == 0: print(i, flush=True)
    print('done', flush=True)
