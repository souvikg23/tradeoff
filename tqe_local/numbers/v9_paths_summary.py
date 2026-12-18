"""Does the structural predictor (RY: E[1{no Y} 2^-w]; XYZ: E[3^-w]) reproduce the sign of the
orientation effect Delta = rate(flip) - rate(orig)? Same nine paper windows (n<=10, L<=8).
Also correlation of log pred with log G over all cells. Writes numbers/v9_paths_summary.json."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(H, 'v9_paths.csv'))
def rate(s, col, nr, lr):
    g = {(n, L): v for n, L, v in zip(s.n_qubits, s.n_layers, s[col])}
    return stats.linregress(list(lr), [stats.linregress(np.log(list(nr)), np.log([max(g[(n, L)], 1e-9) for n in nr])).slope for L in lr]).slope
W = [(range(a, 11), range(b, 9)) for a in (3, 4, 5) for b in (2, 3, 4)]
res = {}
for (c, r), s in d.groupby(['case', 'rots']):
    o, f = s[s.arm == 'orig'], s[s.arm == 'flip']
    dG = [rate(f, 'G', *w) - rate(o, 'G', *w) for w in W]
    dP = [rate(f, 'pred', *w) - rate(o, 'pred', *w) for w in W]
    res[f'{r}:{c}'] = dict(dG_ref=dG[0], dP_ref=dP[0], sign_agree=int(sum(np.sign(a) == np.sign(b) for a, b in zip(dG, dP))),
                           py_orig=float(o[(o.n_qubits == 8) & (o.n_layers == 4)].p_y.iloc[0]), py_flip=float(f[(f.n_qubits == 8) & (f.n_layers == 4)].p_y.iloc[0]))
x = d[(d.G > 0) & (d.pred > 0)]
for r in ('Y', 'XYZ'):
    s = x[x.rots == r]; res[f'corr_logG_logpred_{r}'] = float(np.corrcoef(np.log(s.G), np.log(s.pred))[0, 1])
json.dump(res, open(os.path.join(H, 'v9_paths_summary.json'), 'w'), indent=1, default=float)
for k, v in res.items(): print(k, v if not isinstance(v, dict) else {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
