"""Summarises numbers/clifford_large_n.csv: (A) direction deltas in the paper's nine windows
(cross-check of the Kaggle run), (B) deltas in nine extended windows (n from 3,4,5 to the
largest n of each map; L from 2,3,4 to 12) with a 95% parametric-bootstrap interval in the
first, (C) variance ratios re-oriented/original at the largest n. Writes clifford_large_n_summary.json."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(H, 'clifford_large_n.csv'))
G = {(a, m): {(n, L): (v, s) for n, L, v, s in zip(g.n_qubits, g.n_layers, g['var'], g.se)} for (a, m), g in d.groupby(['ansatze', 'measured_qubit'])}
def rate(g, nr, lr):
    al = [stats.linregress(np.log(list(nr)), np.log([g[(n, L)][0] for n in nr])).slope for L in lr]
    return stats.linregress(list(lr), al).slope
def boot(gf, gb, nr, lr, B=1000, seed=3):
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        f = {k: (max(v + rng.normal(0, s), 1e-12), s) for k, (v, s) in gf.items()}
        b = {k: (max(v + rng.normal(0, s), 1e-12), s) for k, (v, s) in gb.items()}
        out.append(rate(f, nr, lr) - rate(b, nr, lr))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
P = json.load(open(os.path.join(H, 'prereg_direction.json')))['cases']
K = json.load(open(os.path.join(H, 'direction_score.json')))['cases']
NMAX = {'linear': 24, 'heavy_hex_true': 27, 'grid': 16}
res = {}
for k, c in P.items():
    f, b, m, sg = (c['flipped_topology'], c['measured_qubit']), (c['base_topology'], c['measured_qubit']), c['measured_qubit'], c['predicted_sign']
    nmax = NMAX[c['base_topology']]
    Wp = [(range(a, 11), range(l, 9)) for a in (3, 4, 5) for l in (2, 3, 4)]
    We = [(range(a, nmax + 1), range(l, 13)) for a in (3, 4, 5) for l in (2, 3, 4)]
    dp = [rate(G[f], *w) - rate(G[b], *w) for w in Wp]
    de = [rate(G[f], *w) - rate(G[b], *w) for w in We]
    res[k] = dict(predicted_sign=sg, kaggle_delta=list(K[k]['G']['delta'].values()), paper_windows_delta=dp,
                  paper_windows_sign=int(sum(np.sign(x) == sg for x in dp)),
                  nmax=nmax, extended_delta=de, extended_ref_ci95=boot(G[f], G[b], *We[0]),
                  extended_sign=int(sum(np.sign(x) == sg for x in de)),
                  extended_base_ref=rate(G[b], *We[0]), extended_flip_ref=rate(G[f], *We[0]),
                  ratio_nmax_L8=G[f][(nmax, 8)][0] / G[b][(nmax, 8)][0], ratio_nmax_L12=G[f][(nmax, 12)][0] / G[b][(nmax, 12)][0])
json.dump(res, open(os.path.join(H, 'clifford_large_n_summary.json'), 'w'), indent=1, default=float)
for k, r in res.items():
    print(f"{k:9s} paper windows: clif ref {r['paper_windows_delta'][0]:+.3f} (Kaggle {r['kaggle_delta'][0]:+.3f}), sign {r['paper_windows_sign']}/9 | "
          f"extended n<={r['nmax']}, L<=12: base {r['extended_base_ref']:+.3f} flip {r['extended_flip_ref']:+.3f} delta {r['extended_delta'][0]:+.3f} "
          f"[{r['extended_ref_ci95'][0]:+.3f},{r['extended_ref_ci95'][1]:+.3f}] range [{min(r['extended_delta']):+.3f},{max(r['extended_delta']):+.3f}] "
          f"predicted sign {r['extended_sign']}/9 | var ratio n={r['nmax']}: L8 {r['ratio_nmax_L8']:.2f} L12 {r['ratio_nmax_L12']:.2f}")
