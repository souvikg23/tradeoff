"""Does the backward light cone of the measured observable explain the width-exponent growth rate?

No simulation: light cones follow from the gate order alone. For each topology, n and L we
propagate the support of Z_m backwards through L entangling layers (a two-qubit gate that
touches the support adds both of its qubits; single-qubit rotations do not change support).
We then ask whether light-cone width predicts the observed gradient variance, and whether it
predicts d(alpha)/dL as well as the measured qubit's partner count rho does.
Writes numbers/lightcone.json.
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
OLD = os.path.join(R, 'code') if os.path.isdir(os.path.join(R, 'code')) else R
sys.path.insert(0, OLD)
from ansatze import _falcon_subgraph, _heavy_hex_gates  # same gate lists as the simulations

def gates(t, n, layer):
    if t == 'linear': return [(q, q + 1) for q in range(n - 1)]
    if t == 'ring': return [(q, q + 1) for q in range(n - 1)] + ([(n - 1, 0)] if n > 1 else [])
    if t == 'brick': return [(q, q + 1) for q in range(0 if layer % 2 == 0 else 1, n - 1, 2)]
    if t == 'all_to_all': return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if t == 'star': return [(0, j) for j in range(1, n)]
    if t == 'heavy_hex': return _heavy_hex_gates(n)
    if t in ('heavy_hex_true', 'hh_q1'): return _falcon_subgraph(n)
    if t.startswith('path_'):
        lab = t[5:]; k = n // 2 if lab == 'half' else int(lab); k = max(2, min(k, n - 1))
        g = [(q, q + 1) for q in range(n - 1)]
        return g + ([(0, k)] if k < n else [])
    raise ValueError(t)

def cone(t, n, L):
    """Backward light-cone width of Z_m after L layers; also whether the first-layer
    parameter on qubit m lies inside it."""
    m = 1 if t == 'hh_q1' else 0
    S = {m}
    for layer in reversed(range(L)):
        for a, b in reversed(gates(t, n, layer)):
            if a in S or b in S: S |= {a, b}
    return len(S)

def partners(t, n, m=0):
    """Distinct direct two-qubit partners of the measured qubit in one layer (layer 0 and 1 for brick)."""
    p = set()
    for layer in (0, 1) if t == 'brick' else (0,):
        for a, b in gates(t, n, layer):
            if a == m: p.add(b)
            if b == m: p.add(a)
    return len(p)

def tab(df, metric):
    d = df[df.metric == metric]; return {(a, n, L): v for a, n, L, v in zip(d.ansatz, d.n_qubits, d.n_layers, d['mean'])}
def slope(x, y): r = stats.linregress(np.log(x), np.log(y)); return r.slope
def exps(g, t, nr=range(3, 11)):
    al = [slope(list(nr), [g[(t, n, L)] for n in nr]) for L in range(1, 9)]
    return stats.linregress(range(2, 9), al[1:]).slope, al

NL = pd.read_csv(f'{R}/data/cells_noiseless.csv'); PK = pd.read_csv(f'{OLD}/outputs_f4/pathk_cells.csv')
GQ = pd.read_csv(f'{OLD}/outputs_reviewer_checks/grad_measured_qubit.csv'); GQ = GQ[GQ.n_runs == 20]
g = tab(NL, 'grad_var_theta0'); g.update(tab(PK, 'grad_var'))
for n, L, v in zip(GQ[GQ.metric == 'G_q1'].n_qubits, GQ[GQ.metric == 'G_q1'].n_layers, GQ[GQ.metric == 'G_q1']['mean']):
    g[('hh_q1', n, L)] = v
TOP = ['brick', 'linear', 'heavy_hex_true', 'heavy_hex', 'star', 'all_to_all',
       'path_2', 'path_3', 'path_4', 'path_5', 'path_half', 'hh_q1']  # ring excluded (Theorem 1)
NR = range(3, 11)

out = {'cone': {}, 'rho': {}, 'dadl': {}}
for t in TOP + ['ring']:
    out['cone'][t] = {f'{n},{L}': cone(t, n, L) for n in NR for L in range(1, 9)}
    out['rho'][t] = partners(t, 8, 1 if t == 'hh_q1' else 0)
    out['dadl'][t] = exps(g, t)[0]

# (1) Pooled light-cone model: log G = a + b * w  over all cells of the 12 cases
rows = [(t, n, L, cone(t, n, L), np.log(g[(t, n, L)])) for t in TOP for n in NR for L in range(1, 9)]
W = np.array([r[3] for r in rows], float); Y = np.array([r[4] for r in rows])
fit = stats.linregress(W, Y)
out['pooled_logG_vs_cone'] = dict(slope=fit.slope, intercept=fit.intercept, r2=fit.rvalue ** 2, n_cells=len(rows))
# predicted dadl per topology from the pooled cone model
pred = {}
for t in TOP:
    gp = {(t, n, L): np.exp(fit.intercept + fit.slope * cone(t, n, L)) for n in NR for L in range(1, 9)}
    pred[t] = exps(gp, t)[0]
out['dadl_pred_cone'] = pred
obs = np.array([out['dadl'][t] for t in TOP]); pc = np.array([pred[t] for t in TOP])
rho = np.array([out['rho'][t] for t in TOP], float)
out['dadl_vs_cone_pred'] = dict(pearson_r2=stats.pearsonr(pc, obs)[0] ** 2, spearman=stats.spearmanr(pc, obs).correlation)
out['dadl_vs_rho_ge2'] = dict(spearman=stats.spearmanr((rho >= 2).astype(float), obs).correlation,
                              pearson_r2=stats.pearsonr((rho >= 2).astype(float), obs)[0] ** 2)
# (2) cone width summaries that a light-cone argument would use
w8 = {t: cone(t, 8, 1) for t in TOP + ['ring']}; w8L2 = {t: cone(t, 8, 2) for t in TOP + ['ring']}
out['cone_n8_L1'] = w8; out['cone_n8_L2'] = w8L2
out['dadl_vs_cone_n8_L1_spearman'] = stats.spearmanr([w8[t] for t in TOP], obs).correlation
out['dadl_vs_cone_n8_L2_spearman'] = stats.spearmanr([w8L2[t] for t in TOP], obs).correlation
json.dump(out, open(os.path.join(HERE, 'lightcone.json'), 'w'), indent=1, default=float)

print(f"{'case':16s} rho cone(8,1) cone(8,2) cone(8,3)  dadl_obs  dadl_cone_pred")
for t in TOP + ['ring']:
    print(f"{t:16s} {out['rho'][t]:3d} {cone(t,8,1):9d} {cone(t,8,2):9d} {cone(t,8,3):9d}  {out['dadl'][t]:8.3f}  {pred.get(t, float('nan')):8.3f}")
print('pooled logG ~ cone width:', {k: round(v, 3) if isinstance(v, float) else v for k, v in out['pooled_logG_vs_cone'].items()})
print('dadl: cone-model prediction vs observed', out['dadl_vs_cone_pred'])
print('dadl: rho>=2 indicator vs observed', out['dadl_vs_rho_ge2'])
print('spearman dadl vs cone(8,1):', round(out['dadl_vs_cone_n8_L1_spearman'], 3), ' vs cone(8,2):', round(out['dadl_vs_cone_n8_L2_spearman'], 3))

# (3) Strongest cone-only model: log G = a(L) + b(L) * w, one slope per depth shared by all topologies
predL = {t: {} for t in TOP}; fitsL = {}
for L in range(1, 9):
    sub = [r for r in rows if r[2] == L]
    f = stats.linregress([r[3] for r in sub], [r[4] for r in sub]); fitsL[L] = f
    for t in TOP:
        for n in NR: predL[t][(t, n, L)] = np.exp(f.intercept + f.slope * cone(t, n, L))
resid = [r[4] - (fitsL[r[2]].intercept + fitsL[r[2]].slope * r[3]) for r in rows]
r2L = 1 - np.var(resid) / np.var(Y)
pred2 = {t: exps(predL[t], t)[0] for t in TOP}
pc2 = np.array([pred2[t] for t in TOP])
out['depthwise_cone_model'] = dict(r2_logG=r2L, slopes={L: fitsL[L].slope for L in fitsL},
                                   dadl_pred=pred2, pearson_r2=stats.pearsonr(pc2, obs)[0] ** 2,
                                   spearman=stats.spearmanr(pc2, obs).correlation,
                                   mae=float(np.mean(np.abs(pc2 - obs))))
# (4) rho-only model for comparison: dadl = c0 + c1 * 1[rho>=2]
f = stats.linregress((rho >= 2).astype(float), obs)
out['rho_model'] = dict(mae=float(np.mean(np.abs(f.intercept + f.slope * (rho >= 2) - obs))), r2=f.rvalue ** 2)
json.dump(out, open(os.path.join(HERE, 'lightcone.json'), 'w'), indent=1, default=float)
print('\ndepthwise cone model: R2(logG) =', round(r2L, 3), ' slopes b(L):', [round(fitsL[L].slope, 3) for L in range(1, 9)])
for t in TOP: print(f'  {t:16s} obs {out["dadl"][t]:7.3f}  depthwise-cone pred {pred2[t]:7.3f}')
print('depthwise cone pred vs obs: r2 %.3f spearman %.3f MAE %.3f' % (out['depthwise_cone_model']['pearson_r2'], out['depthwise_cone_model']['spearman'], out['depthwise_cone_model']['mae']))
print('rho>=2 indicator model: r2 %.3f MAE %.3f' % (out['rho_model']['r2'], out['rho_model']['mae']))

# (5) Fair comparison: every predictor fitted DIRECTLY to d(alpha)/dL across the 12 cases,
#     with leave-one-out R^2, and an out-of-sample test (fit on 11 qubit-0 cases, predict qubit 1).
def loo_r2(x, y):
    e = []
    for i in range(len(x)):
        k = np.arange(len(x)) != i; f = stats.linregress(x[k], y[k]); e.append(y[i] - (f.intercept + f.slope * x[i]))
    return 1 - np.sum(np.square(e)) / np.sum((y - y.mean()) ** 2)
preds = {'rho_ge2': (rho >= 2).astype(float)}
for L in (1, 2, 3, 4):
    for nn in (8, 10):
        preds[f'cone_n{nn}_L{L}_frac'] = np.array([cone(t, nn, L) / nn for t in TOP], float)
direct = {}
q = TOP.index('hh_q1'); tr = np.arange(len(TOP)) != q
for k, x in preds.items():
    f = stats.linregress(x, obs); f11 = stats.linregress(x[tr], obs[tr])
    direct[k] = dict(r2=f.rvalue ** 2, loo_r2=loo_r2(x, obs), slope=f.slope, intercept=f.intercept,
                     q1_pred_from11=f11.intercept + f11.slope * x[q], q1_obs=obs[q])
out['direct_fits'] = direct
# (6) Parametric bootstrap of d(alpha)/dL: each cell mean drawn from a log-normal with the run-level standard error
GQ2 = GQ[GQ.metric == 'G_q1']
se = {}
d = NL[NL.metric == 'grad_var_theta0']   # std = spread of the variance estimate across 20 runs
se.update({(a, n, L): s / np.sqrt(r) for a, n, L, s, r in zip(d.ansatz, d.n_qubits, d.n_layers, d['std'], d.n_runs)})
# path-k: one variance estimate from n_runs (=30) gradient samples; standard error of a sample variance
d = PK[PK.metric == 'grad_var']
se.update({(a, n, L): v * np.sqrt(2.0 / (r - 1)) for a, n, L, v, r in zip(d.ansatz, d.n_qubits, d.n_layers, d['mean'], d.n_runs)})
se.update({('hh_q1', n, L): s / np.sqrt(r) for n, L, s, r in zip(GQ2.n_qubits, GQ2.n_layers, GQ2['std'], GQ2.n_runs)})
rng = np.random.default_rng(1); B = 2000
boot = {t: [] for t in TOP + ['ring']}
for b in range(B):
    for t in TOP + ['ring']:
        gb = {(t, n, L): g[(t, n, L)] * np.exp(rng.normal(0, se[(t, n, L)] / g[(t, n, L)])) for n in NR for L in range(1, 9)}
        boot[t].append(exps(gb, t)[0])
out['dadl_ci95'] = {t: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for t, v in boot.items()}
# R^2 of each predictor across bootstrap replicates
r2b = {k: [] for k in ('rho_ge2', 'cone_n8_L3_frac', 'cone_n8_L2_frac')}
for b in range(B):
    yb = np.array([boot[t][b] for t in TOP])
    for k in r2b: r2b[k].append(stats.linregress(preds[k], yb).rvalue ** 2)
out['r2_boot_ci95'] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in r2b.items()}
json.dump(out, open(os.path.join(HERE, 'lightcone.json'), 'w'), indent=1, default=float)
print('\nDIRECT FITS of d(alpha)/dL (12 cases):')
for k, v in direct.items(): print(f"  {k:20s} R2 {v['r2']:.2f}  LOO {v['loo_r2']:.2f}  q1 pred(from 11) {v['q1_pred_from11']:.3f} obs {v['q1_obs']:.3f}")
print('dadl 95% CI:', {t: [round(a, 3) for a in v] for t, v in out['dadl_ci95'].items()})
print('R2 bootstrap 95% CI:', {k: [round(a, 2) for a in v] for k, v in out['r2_boot_ci95'].items()})
