"""PRE-SPECIFIED TEST v9 (written before any G is computed for these circuits).

Hypothesis (from the Pauli-path analysis of Section 8.3, found post hoc on the five cases of
Section 8): the change of the growth rate when only the CNOTs on the measured qubit are
re-oriented follows a structural path predictor that ignores everything but the Pauli string
reaching the first rotation layer:
    RY layers:       P = E[ 1{string has no Y} * 2^(-weight) ]   (RY never removes a Y)
    RX-RY-RZ layers: P = E[ 3^(-weight) ]
Prediction for each new case and rotation set: sign of Delta_pred = rate(flip) - rate(orig)
of P in the reference window (n 3-10, L 2-8), where rate = d alpha_hat / dL as in the paper.

New cases (none used in developing the predictor): measured qubit m, all CNOTs touching m made
m-target ('in') or m-control ('out'), coupling graph and gate order unchanged:
  hh_q2_in, hh_q2_out, linear_q1_in, linear_q1_out, grid_q2_in, grid_q2_out, grid_q1_in, star_q0_in.
Each in RY and RX-RY-RZ layers: 16 predictions.

Pass rule (fixed now): if |Delta_pred| >= 0.03, the case passes when Delta of G has the
predicted sign in >= 8 of the 9 paper windows and |Delta| >= 0.03 in the reference window.
If |Delta_pred| < 0.03 ("no clear change"), it passes when |Delta| < 0.05 in the reference
window. Verdict: supported if >= 12 of 16 pass; partly supported if 8-11; not supported if <= 7.
G is then computed by Clifford sampling (clifford_v9.py), 1e5 samples per cell, refined to
relative SE <= 0.05 as in v9_refine.py, independent stream per cell. Scoring: score_v9.py.
This file writes numbers/prereg_v9.json; its SHA-256 goes in prereg_v9.sha256."""
import os, sys, zlib, json, hashlib, multiprocessing as mp
import numpy as np
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
NEW = {'hh_q2_in': ('heavy_hex_true', 2, 'in'), 'hh_q2_out': ('heavy_hex_true', 2, 'out'),
       'linear_q1_in': ('linear', 1, 'in'), 'linear_q1_out': ('linear', 1, 'out'),
       'grid_q2_in': ('grid', 2, 'in'), 'grid_q2_out': ('grid', 2, 'out'),
       'grid_q1_in': ('grid', 1, 'in'), 'star_q0_in': ('star', 0, 'in')}
ROTS = {'Y': ('Y',), 'XYZ': ('X', 'Y', 'Z')}
S_PRED = 20000
def base(name, n):
    if name == 'star': return [(0, j) for j in range(1, n)]
    import ansatze as A
    return A.base_edges(name, n)
def edges(case, arm, n):
    b, m, mode = NEW[case]; out = []
    for a, t in base(b, n):
        if arm == 'flip' and ((mode == 'in' and a == m) or (mode == 'out' and t == m)): a, t = t, a
        out.append((a, t))
    return out
def pred_cell(task):
    case, arm, r, n, L = task
    import clifford_v9 as V
    rots = ROTS[r]; m = NEW[case][1]; e = edges(case, arm, n)
    rng = np.random.default_rng(zlib.crc32(f'pred{case}{arm}{r}'.encode()) % 100000 + 1000 * n + L)
    K = rng.integers(0, 4, size=(S_PRED, n * L * len(rots)))
    x, z, _, _ = V.propagate(n, L, lambda l: [('cx', a, b) for a, b in e], m, K, rots)
    w = (x | z).sum(axis=1); y = (x & z).any(axis=1)
    p = np.where(y, 0.0, 0.5 ** w) if r == 'Y' else (1 / 3) ** w
    return (case, arm, r, n, L, float(p.mean()))
def rate(g, nr, lr):
    return stats.linregress(list(lr), [stats.linregress(np.log(list(nr)), np.log([max(g[(n, L)], 1e-12) for n in nr])).slope for L in lr]).slope
WIN = [(range(a, 11), range(b, 9)) for a in (3, 4, 5) for b in (2, 3, 4)]
if __name__ == '__main__':
    tasks = [(c, a, r, n, L) for c in NEW for a in ('orig', 'flip') for r in ROTS for n in range(3, 11) for L in range(1, 9)]
    with mp.Pool(2) as pool: rows = pool.map(pred_cell, tasks, chunksize=16)
    P = {}
    for c, a, r, n, L, v in rows: P.setdefault((c, a, r), {})[(n, L)] = v
    out = {'hypothesis': 'sign of Delta(G) follows sign of Delta(path predictor)', 'pass_rule': __doc__.split('Pass rule (fixed now): ')[1].split(' G is then')[0],
           'cases': {}}
    for c in NEW:
        for r in ROTS:
            dp = [rate(P[(c, 'flip', r)], *w) - rate(P[(c, 'orig', r)], *w) for w in WIN]
            out['cases'][f'{r}:{c}'] = dict(base=NEW[c][0], measured_qubit=NEW[c][1], mode=NEW[c][2], rots=r,
                                            delta_pred_ref=round(dp[0], 4), delta_pred_windows=[round(x, 4) for x in dp],
                                            predicted=('slower' if dp[0] >= 0.03 else 'faster' if dp[0] <= -0.03 else 'no clear change'))
    f = os.path.join(H, 'prereg_v9.json'); json.dump(out, open(f, 'w'), indent=1)
    h = hashlib.sha256(open(f, 'rb').read()).hexdigest(); open(os.path.join(H, 'prereg_v9.sha256'), 'w').write(h + '  prereg_v9.json\n')
    for k, v in out['cases'].items(): print(f"{k:18s} pred {v['delta_pred_ref']:+.3f} -> {v['predicted']}")
    print('sha256', h)
