"""Scores the pre-specified v9 test (rule in prereg_v9.py / prereg_v9.json) from v9_test.csv.
Writes numbers/score_v9.json."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__))
pre = json.load(open(os.path.join(H, 'prereg_v9.json')))['cases']
d = pd.read_csv(os.path.join(H, 'v9_test.csv'))
def rate(g, nr, lr):
    return stats.linregress(list(lr), [stats.linregress(np.log(list(nr)), np.log([max(g[(n, L)], 1e-12) for n in nr])).slope for L in lr]).slope
WIN = [(range(a, 11), range(b, 9)) for a in (3, 4, 5) for b in (2, 3, 4)]
G = {k: {(n, L): v for n, L, v in zip(g.n_qubits, g.n_layers, g['var'])} for k, g in d.groupby(['case', 'arm', 'rots'])}
res = {}; npass = 0
for key, p in pre.items():
    r, c = key.split(':')
    dl = [rate(G[(c, 'flip', r)], *w) - rate(G[(c, 'orig', r)], *w) for w in WIN]
    if p['predicted'] == 'no clear change':
        ok = abs(dl[0]) < 0.05; nsign = None
    else:
        sg = 1 if p['predicted'] == 'slower' else -1
        nsign = int(sum(np.sign(x) == sg for x in dl)); ok = nsign >= 8 and abs(dl[0]) >= 0.03
    npass += ok
    res[key] = dict(predicted=p['predicted'], delta_pred_ref=p['delta_pred_ref'], delta_ref=dl[0], delta_windows=dl, sign_windows=nsign, passed=bool(ok))
verdict = 'supported' if npass >= 12 else 'partly supported' if npass >= 8 else 'not supported'
json.dump({'n_pass': npass, 'n_cases': len(pre), 'verdict': verdict, 'cases': res}, open(os.path.join(H, 'score_v9.json'), 'w'), indent=1, default=float)
for k, v in res.items(): print(f"{k:18s} {v['predicted']:16s} pred {v['delta_pred_ref']:+.3f} obs {v['delta_ref']:+.3f} sign {v['sign_windows']} {'PASS' if v['passed'] else 'fail'}")
print(npass, '/', len(pre), verdict)
