"""Pre-registered predictions for the Nov 2026 held-out tests, written BEFORE the simulations run.
Fits the two predictors on the twelve existing cases (lightcone.json) and predicts d(alpha)/dL and the
regime for three new cases: heavy-hex measured on qubit 2, and a square-grid subgraph measured on qubits 0 and 1.
Writes numbers/prereg_predictions.json (with a UTC timestamp) when run as a script; refuses to
overwrite an existing file unless run with --force. Importing this module (e.g. for grid_subgraph)
has no side effects beyond adding the code directory to sys.path."""
import os, sys, json, datetime
import numpy as np
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
OLD = os.path.join(R, 'code') if os.path.isdir(os.path.join(R, 'code')) else R
sys.path.insert(0, OLD)
from ansatze import _falcon_subgraph

def grid_subgraph(n, side=4):
    """First n nodes of a side x side square grid in BFS order from corner (0,0) (neighbours visited in
    order right, down), relabelled 0..n-1; returns induced edges sorted lexicographically (a<b)."""
    from collections import deque
    order, seen, q = [], {(0, 0)}, deque([(0, 0)])
    while q and len(order) < n:
        r, c = q.popleft(); order.append((r, c))
        for dr, dc in ((0, 1), (1, 0)):
            v = (r + dr, c + dc)
            if v[0] < side and v[1] < side and v not in seen: seen.add(v); q.append(v)
    lab = {v: i for i, v in enumerate(order)}
    E = set()
    for (r, c), i in lab.items():
        for v in ((r, c + 1), (r + 1, c)):
            if v in lab: E.add((min(i, lab[v]), max(i, lab[v])))
    return sorted(E)

def cone(edges_fn, m, n, L):
    S = {m}
    for _ in range(L):
        for a, b in reversed(edges_fn(n)):
            if a in S or b in S: S |= {a, b}
    return len(S)

def degree(E, m): return sum(m in e for e in E)


def main():
    lc = json.load(open(os.path.join(H, 'lightcone.json'))); N = json.load(open(os.path.join(H, 'numbers.json')))
    TOP = [t for t in lc['dadl'] if t != 'ring']
    y = np.array([lc['dadl'][t] for t in TOP])
    xc = np.array([lc['cone'][t]['8,3'] / 8 for t in TOP]); xr = np.array([float(lc['rho'][t] >= 2) for t in TOP])
    fc = stats.linregress(xc, y); fr = stats.linregress(xr, y); cl = N['classifier']
    new = {'hh_q2': (_falcon_subgraph, 2), 'grid_q0': (grid_subgraph, 0), 'grid_q1': (grid_subgraph, 1)}
    out = {'written_utc': datetime.datetime.utcnow().isoformat() + 'Z',
           'fits_on_12_cases': {'cone_n8_L3': [fc.intercept, fc.slope], 'rho_ge2': [fr.intercept, fr.slope],
                                'ratio_vs_rate': [cl['intercept'], cl['slope']]}, 'cases': {}}
    for k, (fn, m) in new.items():
        w3 = cone(fn, m, 8, 3) / 8; rho8 = degree(fn(8), m)
        pc = fc.intercept + fc.slope * w3; pr = fr.intercept + fr.slope * float(rho8 >= 2)
        out['cases'][k] = dict(measured_qubit=m, degree_by_n={n: degree(fn(n), m) for n in range(2, 13) if m < n},
                               w3=w3, pred_rate_cone=pc, pred_rate_partner=pr,
                               pred_ratio_cone=cl['intercept'] + cl['slope'] * pc,
                               pred_regime_cone='width' if cl['intercept'] + cl['slope'] * pc > 1 else 'depth')
    json.dump(out, open(os.path.join(H, 'prereg_predictions.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
    print('grid edges n=8:', grid_subgraph(8))


if __name__ == '__main__':
    out_json = os.path.join(H, 'prereg_predictions.json')
    if os.path.exists(out_json) and '--force' not in sys.argv:
        sys.exit(f'Refusing to overwrite {out_json} (pre-registered predictions). Re-run with --force only if you mean it.')
    main()
