"""Round-4 reviewer checks (post hoc), n=3..16, L=1..12, S=40000 Clifford samples per cell.
check xyz : RX-RY-RZ layers, gradient w.r.t. the first-layer RY on the measured qubit   [R1]
check opp : opposite CNOT convention (every gate reversed in both base and re-oriented)  [R3]
check all : all-parameter mean gradient variance, original RY circuits                    [R1,R3]
Writes numbers/clifford_checks.csv (resumable)."""
import os, sys, time, multiprocessing as mp
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H))
S = 40000
PAIRS = [('linear', 'linear_in0', 0), ('heavy_hex_true', 'heavy_hex_true_rev01', 0),
         ('heavy_hex_true', 'heavy_hex_true_rev01', 1), ('grid', 'grid_in0', 0), ('grid', 'grid_out1', 1)]
def edges(topo, n, opp):
    import ansatze as A
    e = A.oriented_edges(topo, n) if topo in A.ORIENTED else A.base_edges(topo, n)
    return [(b, a) for a, b in e] if opp else e
def cell(t):
    chk, topo, m, n, L = t
    import clifford_checks as C
    rots = ('X', 'Y', 'Z') if chk == 'xyz' else ('Y',)
    j = 'all' if chk == 'all' else m * len(rots) + (1 if chk == 'xyz' else 0)
    t0 = time.time()
    v, se = C.grad_var(n, L, edges(topo, n, chk == 'opp'), m, j, S, rots, seed=1000 * n + L)
    return dict(check=chk, ansatze=topo, measured_qubit=m, n_qubits=n, n_layers=L, var=v, se=se, seconds=round(time.time() - t0, 2))
if __name__ == '__main__':
    out = os.path.join(H, 'clifford_checks.csv'); done = set()
    if os.path.exists(out):
        d = pd.read_csv(out); done = set(zip(d.check, d.ansatze, d.measured_qubit, d.n_qubits, d.n_layers))
    series = {(c, t, m) for c in ('xyz', 'opp', 'all') for b, f, m in PAIRS for t in (b, f)}
    tasks = [(c, t, m, n, L) for c, t, m in sorted(series) for n in range(3, 17) for L in range(1, 13) if (c, t, m, n, L) not in done]
    tasks.sort(key=lambda x: x[3] * x[4]); print(len(tasks), 'cells', flush=True)
    with mp.Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(cell, tasks, chunksize=8), 1):
            pd.DataFrame([r]).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
            if i % 500 == 0: print(i, flush=True)
    print('done', flush=True)
