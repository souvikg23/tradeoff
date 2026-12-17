"""Window-robust analysis requested in review round 2 (all post hoc with respect to the
pre-specified test; no new simulations).

1. Growth rate d(alpha)/dL over a family of nine fit windows:
   n from {3,4,5} to 10 crossed with L from {2,3,4} to 8.
2. Direction-aware light cone: the last entangling block is propagated exactly for a Z string
   (Z on a CNOT control is unchanged, Z on a target picks up Z on the control, CZ commutes with Z);
   earlier blocks use the support rule, because the rotation layers in between turn Z into
   a generic Pauli.
3. Per window: partner ordering, measured-qubit contrasts, fits of three predictors on the
   fitted cases and their errors on the three held-out cases, a group-mean baseline,
   and nested leave-one-out over the predictor choice.
Writes numbers/window_robust.json.
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
OLD = os.path.join(R, 'code') if os.path.isdir(os.path.join(R, 'code')) else R
DATA = os.path.join(R, 'data')
sys.path.insert(0, OLD)
from ansatze import _falcon_subgraph, _heavy_hex_gates, _grid_subgraph

# ---------------------------------------------------------------- gate lists (control, target) in applied order
def gates(t, n, layer):
    if t == 'linear': return [(q, q + 1) for q in range(n - 1)]
    if t == 'ring': return [(q, q + 1) for q in range(n - 1)] + ([(n - 1, 0)] if n > 1 else [])
    if t == 'brick': return [(q, q + 1) for q in range(0 if layer % 2 == 0 else 1, n - 1, 2)]
    if t == 'all_to_all': return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if t == 'star': return [(0, j) for j in range(1, n)]
    if t == 'chord': return _heavy_hex_gates(n)
    if t.startswith('hh'): return _falcon_subgraph(n)
    if t.startswith('grid'): return _grid_subgraph(n)
    if t.startswith('path_'):
        k = int(t[5:]); k = max(2, min(k, n - 1))
        return [(q, q + 1) for q in range(n - 1)] + ([(0, k)] if k < n else [])
    raise ValueError(t)
CZ = {'brick'}
MQ = {'hh_q1': 1, 'hh_q2': 2, 'grid_q1': 1}

def cone(t, n, L, directed):
    m = MQ.get(t, 0); S = {m}
    for layer in reversed(range(L)):
        g = gates(t, n, layer)
        if directed and layer == L - 1:
            for c, tg in reversed(g):           # exact Z-string conjugation through the last block
                if t in CZ: continue
                if tg in S: S ^= {c}
            continue
        for a, b in reversed(g):
            if a in S or b in S: S |= {a, b}
    return len(S)

def partners(t, n=8):
    m = MQ.get(t, 0); p = set()
    for layer in ((0, 1) if t == 'brick' else (0,)):
        for a, b in gates(t, n, layer):
            if a == m: p.add(b)
            if b == m: p.add(a)
    return len(p) / (2 if t == 'brick' else 1)

# ---------------------------------------------------------------- data (all 20 runs x 50 samples)
def tab(d, a, m):
    s = d[(d.ansatz == a) & (d.metric == m)]
    assert not s.duplicated(['n_qubits', 'n_layers']).any(), (a, m)
    return {(n, L): v for n, L, v in zip(s.n_qubits, s.n_layers, s['mean'])}
NL = pd.read_csv(os.path.join(DATA, 'cells_noiseless.csv'))
GQ = pd.read_csv(os.path.join(OLD, 'outputs_reviewer_checks/grad_measured_qubit.csv')); GQ = GQ[GQ.n_runs == 20]
HO = pd.read_csv(os.path.join(OLD, 'outputs_heldout/heldout_cells.csv'))
PK = pd.read_csv(os.path.join(OLD, 'outputs_heldout/pathk_cells.csv'))
G = {t: tab(NL, a, 'grad_var_theta0') for t, a in
     [('brick', 'brick'), ('linear', 'linear'), ('hh_q0', 'heavy_hex_true'), ('chord', 'heavy_hex'),
      ('star', 'star'), ('all_to_all', 'all_to_all'), ('ring', 'ring')]}
G['hh_q1'] = tab(GQ, 'heavy_hex_true', 'G_q1')
for k in (2, 3, 4, 5): G[f'path_{k}'] = tab(PK, f'path_{k}', 'G_q0')
G['hh_q2'] = tab(HO, 'heavy_hex_true', 'G_q2'); G['grid_q0'] = tab(HO, 'grid', 'G_q0'); G['grid_q1'] = tab(HO, 'grid', 'G_q1')
FIT = ['brick', 'linear', 'hh_q0', 'chord', 'star', 'all_to_all', 'path_2', 'path_3', 'path_4', 'path_5', 'hh_q1']
NEW = ['hh_q2', 'grid_q0', 'grid_q1']
ALL = FIT + NEW

def rate(g, nr, lr):
    sl = lambda L: stats.linregress(np.log(list(nr)), np.log([g[(n, L)] for n in nr])).slope
    return stats.linregress(list(lr), [sl(L) for L in lr]).slope

WIN = [(range(a, 11), range(b, 9)) for a in (3, 4, 5) for b in (2, 3, 4)]
wname = lambda nr, lr: f'n{nr.start}-10,L{lr.start}-8'

out = {'windows': [wname(*w) for w in WIN], 'cases': ALL, 'fitted': FIT, 'new': NEW}
rho = {t: partners(t) for t in ALL + ['ring']}
pred = {'cone': {t: cone(t, 8, 3, False) / 8 for t in ALL + ['ring']},
        'cone_dir': {t: cone(t, 8, 3, True) / 8 for t in ALL + ['ring']},
        'rho_ge2': {t: float(rho[t] >= 2) for t in ALL + ['ring']}}
for L in (1, 2, 4): pred[f'cone_dir_L{L}'] = {t: cone(t, 8, L, True) / 8 for t in ALL + ['ring']}
for L in (1, 2, 4): pred[f'cone_L{L}'] = {t: cone(t, 8, L, False) / 8 for t in ALL + ['ring']}
out['rho'] = rho; out['predictors'] = pred
# ring sanity: directed cone at L=1 excludes qubit 0 (Theorem 1)
S = {0}
for c, tg in reversed(gates('ring', 8, 0)):
    if tg in S: S ^= {c}
out['ring_last_block_support_n8'] = sorted(S)

rates = {}
for nr, lr in WIN:
    rates[wname(nr, lr)] = {t: rate(G[t], nr, lr) for t in ALL + ['ring']}
out['rates'] = rates

def loo_err(x, y):
    e = []
    for i in range(len(x)):
        k = np.arange(len(x)) != i; f = stats.linregress(x[k], y[k]); e.append(y[i] - (f.intercept + f.slope * x[i]))
    return np.array(e)
def r2loo(x, y): e = loo_err(x, y); return 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)
def pint(x, y, x0):
    n = len(x); f = stats.linregress(x, y); r = y - (f.intercept + f.slope * x); s = np.sqrt(np.sum(r ** 2) / (n - 2))
    h = s * np.sqrt(1 + 1 / n + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)) * stats.t.ppf(0.975, n - 2)
    yh = f.intercept + f.slope * x0; return yh, yh - h, yh + h
CAND = ['rho_ge2', 'cone', 'cone_L1', 'cone_L2', 'cone_L4', 'cone_dir', 'cone_dir_L1', 'cone_dir_L2', 'cone_dir_L4']
def nested_loo(y_d):
    e = []
    for i, ti in enumerate(FIT):
        tr = [t for t in FIT if t != ti]; yt = np.array([y_d[t] for t in tr])
        best = max(CAND, key=lambda k: r2loo(np.array([pred[k][t] for t in tr]), yt) if np.ptp([pred[k][t] for t in tr]) > 0 else -9)
        f = stats.linregress([pred[best][t] for t in tr], yt); e.append(y_d[ti] - (f.intercept + f.slope * pred[best][ti]))
    y = np.array([y_d[t] for t in FIT]); return 1 - np.sum(np.square(e)) / np.sum((y - y.mean()) ** 2)

summ = {}
for w, y_d in rates.items():
    one = [y_d[t] for t in ALL if rho[t] < 2]; multi = [y_d[t] for t in ALL if rho[t] >= 2]
    s = dict(partner_ordering=max(multi) < min(one),
             gap_multi_one=min(one) - max(multi),
             hh_q1_minus_q0=y_d['hh_q1'] - y_d['hh_q0'], hh_q2_minus_q0=y_d['hh_q2'] - y_d['hh_q0'],
             grid_q1_minus_q0=y_d['grid_q1'] - y_d['grid_q0'],
             spread_ratio_excl_brick=min(y_d[t] for t in ALL) / max(y_d[t] for t in ALL if t != 'brick'))
    yF = np.array([y_d[t] for t in FIT])
    s['fits'] = {}
    for k in ('rho_ge2', 'cone', 'cone_dir'):
        x = np.array([pred[k][t] for t in FIT]); f = stats.linregress(x, yF)
        new = {}
        for t in NEW:
            yh, lo, hi = pint(x, yF, pred[k][t]); new[t] = dict(pred=yh, pi=[lo, hi], obs=y_d[t], inside=bool(lo <= y_d[t] <= hi))
        s['fits'][k] = dict(r2=f.rvalue ** 2, loo=r2loo(x, yF), mae_new=float(np.mean([abs(v['obs'] - v['pred']) for v in new.values()])),
                            spearman_all=stats.spearmanr([pred[k][t] for t in ALL], [y_d[t] for t in ALL]).correlation,
                            new=new)
    multi_fit = [y_d[t] for t in FIT if rho[t] >= 2]
    s['baseline_mae_new'] = dict(mean_all=float(np.mean([abs(y_d[t] - yF.mean()) for t in NEW])),
                                 mean_multi=float(np.mean([abs(y_d[t] - np.mean(multi_fit)) for t in NEW])))
    s['nested_loo'] = nested_loo(y_d)
    summ[w] = s
out['summary'] = summ
# all-parameter variance for the measured-qubit cases (recorded in the same runs)
GA = {'hh_q0': tab(HO, 'heavy_hex_true', 'Gall_q0'), 'hh_q1': tab(HO, 'heavy_hex_true', 'Gall_q1'), 'hh_q2': tab(HO, 'heavy_hex_true', 'Gall_q2'),
      'grid_q0': tab(HO, 'grid', 'Gall_q0'), 'grid_q1': tab(HO, 'grid', 'Gall_q1')}
out['allparam_rates'] = {wname(nr, lr): {t: rate(g, nr, lr) for t, g in GA.items()} for nr, lr in WIN}
json.dump(out, open(os.path.join(H, 'window_robust.json'), 'w'), indent=1, default=float)

# ---------------------------------------------------------------- report
print('rho(n=8):', {t: rho[t] for t in ALL})
print('cone w3 / directed w3 (n=8):', {t: (pred['cone'][t], pred['cone_dir'][t]) for t in ALL + ['ring']})
print('ring: support of Z_0 after the last block (n=8):', out['ring_last_block_support_n8'])
print('\nrates per window:')
print('case'.ljust(11) + ''.join(w.ljust(14) for w in rates))
for t in ALL + ['ring']: print(t.ljust(11) + ''.join(f'{rates[w][t]:<14.3f}' for w in rates))
print('\nper-window summary:')
for w, s in summ.items():
    f = s['fits']
    print(f"{w:13s} order={s['partner_ordering']} gap={s['gap_multi_one']:.3f} hh(q1-q0)={s['hh_q1_minus_q0']:.3f} hh(q2-q0)={s['hh_q2_minus_q0']:.3f} grid(q1-q0)={s['grid_q1_minus_q0']:.3f} | "
          + ' '.join(f"{k}: R2 {f[k]['r2']:.2f} LOO {f[k]['loo']:.2f} MAEnew {f[k]['mae_new']:.3f} rhoS {f[k]['spearman_all']:.2f} in {sum(v['inside'] for v in f[k]['new'].values())}/3;" for k in f)
          + f" base(all) {s['baseline_mae_new']['mean_all']:.3f} base(multi) {s['baseline_mae_new']['mean_multi']:.3f} nestedLOO {s['nested_loo']:.2f}")
