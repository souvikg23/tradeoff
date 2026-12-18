"""v9 statistics (post hoc) on numbers/v9_sweep.csv (independent Clifford estimates).
1. Growth rate d(alpha_hat)/dL for every case in (a) the paper's nine overlapping windows,
   (b) three disjoint windows: small (n 3-6, L 2-5), large-n (n 7-12, L 2-5), deep (n 3-12, L 6-12)
   -- the three share no (n, L) cell.
2. Parametric bootstrap (B=2000) that redraws every cell from N(var, se) independently.
   Because every case and cell has its own random stream, this is a valid joint bootstrap
   (the PennyLane sweeps share seeds 0-19 across cases, so their per-case intervals are not).
   Reported: P(partner ordering holds), interval of rate(hh_q1) - rate(hh_q0),
   rate(grid_q1) - rate(grid_q0), and agreement with the PennyLane reference-window rates.
Writes numbers/v9_stats.json."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(H, 'v9_sweep.csv'))
CASES = sorted(d.case.unique())
RHO = json.load(open(os.path.join(H, 'window_robust.json')))['rho']
HIGH = [c for c in CASES if RHO[c] >= 2 and c != 'ring']; LOW = [c for c in CASES if RHO[c] <= 1]
V = {c: {(n, L): (v, s) for n, L, v, s in zip(g.n_qubits, g.n_layers, g['var'], g.se)} for c, g in d.groupby('case')}
def rate(g, nr, lr):
    al = [stats.linregress(np.log(list(nr)), np.log([max(g[(n, L)], 1e-12) for n in nr])).slope for L in lr]
    return stats.linregress(list(lr), al).slope
PAPER = {f'n{a}-10,L{b}-8': (range(a, 11), range(b, 9)) for a in (3, 4, 5) for b in (2, 3, 4)}
DISJ = {'small n3-6,L2-5': (range(3, 7), range(2, 6)), 'large-n n7-12,L2-5': (range(7, 13), range(2, 6)),
        'deep n3-12,L6-12': (range(3, 13), range(6, 13))}
W = {**PAPER, **DISJ}
pt = {c: {k: v for k, (v, s) in V[c].items()} for c in CASES}
rates = {w: {c: rate(pt[c], *W[w]) for c in CASES} for w in W}
rng = np.random.default_rng(9); B = 2000
boot = {w: {c: [] for c in CASES} for w in W}
for _ in range(B):
    dr = {c: {k: max(v + rng.normal(0, s), 1e-12) for k, (v, s) in V[c].items()} for c in CASES}
    for w in W:
        for c in CASES: boot[w][c].append(rate(dr[c], *W[w]))
res = {'high': HIGH, 'low': LOW, 'windows': {}}
for w in W:
    bw = {c: np.array(boot[w][c]) for c in CASES}
    order = np.max([bw[c] for c in HIGH], axis=0) < np.min([bw[c] for c in LOW], axis=0)
    diffs = {}
    for a, b in [('hh_q1', 'hh_q0'), ('grid_q1', 'grid_q0'), ('hh_q1', 'hh_q2')]:
        x = bw[a] - bw[b]; diffs[f'{a}-{b}'] = [rates[w][a] - rates[w][b], float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    res['windows'][w] = dict(rates=rates[w], ci={c: [float(np.percentile(bw[c], 2.5)), float(np.percentile(bw[c], 97.5))] for c in CASES},
                             ordering_point=bool(max(rates[w][c] for c in HIGH) < min(rates[w][c] for c in LOW)),
                             ordering_prob=float(order.mean()),
                             margin=min(rates[w][c] for c in LOW) - max(rates[w][c] for c in HIGH), diffs=diffs)
PL = json.load(open(os.path.join(H, 'window_robust.json')))['rates']['n3-10,L2-8']
res['pennylane_vs_clifford_ref'] = {c: [PL.get(c), rates['n3-10,L2-8'][c]] for c in CASES}
json.dump(res, open(os.path.join(H, 'v9_stats.json'), 'w'), indent=1, default=float)
for w, r in res['windows'].items():
    print(f"{w:20s} order {r['ordering_point']!s:5} P={r['ordering_prob']:.3f} margin {r['margin']:+.3f} | " +
          ' '.join(f"{k} {v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]" for k, v in r['diffs'].items()))
print({c: (round(a, 3) if a is not None else None, round(b, 3)) for c, (a, b) in res['pennylane_vs_clifford_ref'].items()})
