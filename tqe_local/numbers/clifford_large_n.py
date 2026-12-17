"""Large-n extension of the CNOT-direction test by exact Clifford sampling (clifford_mc.py).
Post hoc: run after the pre-specified test of Section 8 was scored. Writes
numbers/clifford_large_n.csv (variance, standard error) for the base and re-oriented circuits:
linear n=3..24, heavy-hex n=3..27 (the whole 27-qubit Falcon map), grid n=3..16 (4x4),
L=1..12, S samples of the 4^p Clifford angle assignments per cell."""
import os, sys, time, multiprocessing as mp
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
sys.path.insert(0, R)
S = int(os.environ.get('CMC_S', 40000))
CASES = [('linear', 0, 24), ('linear_in0', 0, 24), ('heavy_hex_true', 0, 27), ('heavy_hex_true', 1, 27),
         ('heavy_hex_true_rev01', 0, 27), ('heavy_hex_true_rev01', 1, 27),
         ('grid', 0, 16), ('grid', 1, 16), ('grid_in0', 0, 16), ('grid_out1', 1, 16)]

def cell(task):
    topo, m, n, L = task
    import ansatze as A, clifford_mc as C
    e = A.oriented_edges(topo, n) if topo in A.ORIENTED else A.base_edges(topo, n)
    t0 = time.time()
    v, se = C.grad_var(n, L, lambda l: e, m, m, S=S, seed=1000 * n + L)
    return dict(ansatze=topo, measured_qubit=m, n_qubits=n, n_layers=L, var=v, se=se, samples=S, seconds=round(time.time() - t0, 1))

if __name__ == '__main__':
    out = os.path.join(H, 'clifford_large_n.csv')
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out); done = set(zip(d.ansatze, d.measured_qubit, d.n_qubits, d.n_layers))
    tasks = [(t, m, n, L) for t, m, nmax in CASES for n in range(3, nmax + 1) for L in range(1, 13)
             if (t, m, n, L) not in done and m < n]
    tasks.sort(key=lambda x: x[2] * x[3])
    print(len(tasks), 'cells', flush=True)
    with mp.Pool(int(os.environ.get('CMC_PROCS', 2))) as pool:
        for i, r in enumerate(pool.imap_unordered(cell, tasks, chunksize=4), 1):
            pd.DataFrame([r]).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
            if i % 100 == 0: print(i, flush=True)
    print('done', flush=True)
