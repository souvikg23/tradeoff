"""Summarises clifford_checks.csv against the original RY single-parameter runs
(clifford_large_n.csv restricted to n<=16). Delta = rate(re-oriented) - rate(base),
rate = d alpha_hat / dL. Windows: paper (n from 3,4,5 to 10; L from 2,3,4 to 8) and
n<=16 (n from 3,4,5 to 16; L from 2,3,4 to 12). Writes clifford_checks_summary.json."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__))
c = pd.read_csv(os.path.join(H, 'clifford_checks.csv'))
o = pd.read_csv(os.path.join(H, 'clifford_large_n.csv')); o['check'] = 'orig'
d = pd.concat([c, o[o.n_qubits <= 16]])
d = d[(d['var'] > 0) & (d.se / d['var'] <= 0.15)]  # drop cells too noisy to use (all at n>=11)
G = {k: {(n, L): v for n, L, v in zip(g.n_qubits, g.n_layers, g['var'])} for k, g in d.groupby(['check', 'ansatze', 'measured_qubit'])}
def _a(g, nr, L):
    ns = [n for n in nr if (n, L) in g]
    return stats.linregress(np.log(ns), np.log([g[(n, L)] for n in ns])).slope
def rate(g, nr, lr):
    return stats.linregress(list(lr), [_a(g, nr, L) for L in lr]).slope
W = {'paper': [(range(a, 11), range(l, 9)) for a in (3, 4, 5) for l in (2, 3, 4)],
     'n16': [(range(a, 17), range(l, 13)) for a in (3, 4, 5) for l in (2, 3, 4)]}
PAIRS = {'linear_q0': ('linear', 'linear_in0', 0), 'hh_q0': ('heavy_hex_true', 'heavy_hex_true_rev01', 0),
         'hh_q1': ('heavy_hex_true', 'heavy_hex_true_rev01', 1), 'grid_q0': ('grid', 'grid_in0', 0), 'grid_q1': ('grid', 'grid_out1', 1)}
res = {}
for chk in ('orig', 'xyz', 'opp', 'all'):
    for name, (b, f, m) in PAIRS.items():
        gb, gf = G[(chk, b, m)], G[(chk, f, m)]
        r = {}
        for wn, ws in W.items():
            dl = [rate(gf, *w) - rate(gb, *w) for w in ws]
            r[wn] = dict(ref=dl[0], pos=int(sum(x > 0 for x in dl)), lo=min(dl), hi=max(dl),
                         base_ref=rate(gb, *ws[0]), flip_ref=rate(gf, *ws[0]))
        r['ratio_n10_L8'] = gf[(10, 8)] / gb[(10, 8)]
        r['n16_cells_dropped'] = int(sum(1 for w in [(n, L) for n in range(3, 17) for L in range(2, 13)] for g in (gb, gf) if w not in g))
        res[f'{chk}:{name}'] = r
json.dump(res, open(os.path.join(H, 'clifford_checks_summary.json'), 'w'), indent=1, default=float)
for k, r in res.items():
    print(f"{k:16s} paper {r['paper']['ref']:+.3f} ({r['paper']['pos']}/9 >0) | n<=16 {r['n16']['ref']:+.3f} ({r['n16']['pos']}/9 >0, [{r['n16']['lo']:+.3f},{r['n16']['hi']:+.3f}]) "
          f"base {r['n16']['base_ref']:+.3f} | ratio n10L8 {r['ratio_n10_L8']:.2f} dropped {r['n16_cells_dropped']}")
