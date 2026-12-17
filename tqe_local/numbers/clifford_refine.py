"""Re-runs cells of clifford_large_n.csv whose variance estimate is zero or has relative
standard error > 0.15, with S = 1,000,000 samples, and replaces them in place (the row keeps
its sample count). Same seeds scheme plus 1."""
import os, sys, multiprocessing as mp
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H))
S2 = int(os.environ.get('CMC_S2', 1000000))
def cell(t):
    topo, m, n, L = t
    import ansatze as A, clifford_mc as C, time
    e = A.oriented_edges(topo, n) if topo in A.ORIENTED else A.base_edges(topo, n)
    t0 = time.time(); v, se = C.grad_var(n, L, lambda l: e, m, m, S=S2, seed=1000 * n + L + 1)
    return dict(ansatze=topo, measured_qubit=m, n_qubits=n, n_layers=L, var=v, se=se, samples=S2, seconds=round(time.time() - t0, 1))
if __name__ == '__main__':
    p = os.path.join(H, 'clifford_large_n.csv'); d = pd.read_csv(p)
    bad = d[(d['var'] == 0) | (d.se / d['var'].where(d['var'] > 0) > 0.15)]
    tasks = list(zip(bad.ansatze, bad.measured_qubit, bad.n_qubits, bad.n_layers))
    print(len(tasks), 'cells', flush=True)
    with mp.Pool(2) as pool:
        new = pool.map(cell, tasks, chunksize=1)
    k = ['ansatze', 'measured_qubit', 'n_qubits', 'n_layers']
    d = pd.concat([d.set_index(k).drop(index=[tuple(r[c] for c in k) for r in new]).reset_index(), pd.DataFrame(new)], ignore_index=True)
    d.sort_values(k).to_csv(p, index=False); print('done', flush=True)
