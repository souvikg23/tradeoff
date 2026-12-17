"""Re-estimates cells of clifford_checks.csv with relative SE > THR (or zero variance) at S_NEW
samples (new seed), replacing them in place. Usage: python clifford_checks_refine.py S_NEW THR"""
import os, sys, time, multiprocessing as mp
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.dirname(H))
import clifford_checks_run as R
S_NEW, THR = int(sys.argv[1]), float(sys.argv[2])
def cell(t):
    R.S = S_NEW
    r = R.cell(t); r['samples'] = S_NEW; return r
if __name__ == '__main__':
    f = os.path.join(H, 'clifford_checks.csv'); d = pd.read_csv(f)
    if 'samples' not in d: d['samples'] = 40000
    bad = d[(d['var'] == 0) | (d.se / d['var'] > THR)]
    tasks = list(zip(bad.check, bad.ansatze, bad.measured_qubit, bad.n_qubits, bad.n_layers))
    print(len(tasks), 'cells', flush=True)
    with mp.Pool(2) as pool:
        out = []
        for i, r in enumerate(pool.imap_unordered(cell, tasks), 1):
            out.append(r)
            if i % 100 == 0: print(i, flush=True)
    new = pd.DataFrame(out); key = ['check', 'ansatze', 'measured_qubit', 'n_qubits', 'n_layers']
    d = pd.concat([d.set_index(key).drop(new.set_index(key).index), new.set_index(key)]).reset_index()
    d.to_csv(f, index=False); print('done', flush=True)
