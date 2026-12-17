"""Score the Kaggle held-out run against the frozen pre-registered predictions, and refit the
predictors with the re-run path-k data (20 runs x 50 samples). Writes numbers/heldout_score.json.

Order of operations matters: (A) is the pre-registered test and uses prereg_predictions.json
unchanged. (B) and (C) are post-hoc and are labelled as such.
"""
import os, sys, json, hashlib
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
import lightcone as LC  # noqa: E402
OLD = LC.OLD  # 'code/' in the handover layout, the repo folder itself in the repo layout  # reuses gates/cone/exps and the 12-case table g (runs on import)

PRE = os.path.join(HERE, 'prereg_predictions.json')
sha = hashlib.sha256(open(PRE, 'rb').read()).hexdigest()
assert sha == open(PRE.replace('.json', '.sha256')).read().split()[0], 'pre-registration file changed'
P = json.load(open(PRE))

HO = pd.read_csv(os.path.join(OLD, 'outputs_heldout/heldout_cells.csv'))
PKN = pd.read_csv(os.path.join(OLD, 'outputs_heldout/pathk_cells.csv'))
for d in (HO, PKN):
    assert (d.n_runs == 20).all() and (d.n_samples == 50).all() and (d.code_version == 'heldout-v1').all()
NR, LS = range(3, 11), range(1, 9)

def table(d, ans, metric):
    s = d[(d.ansatz == ans) & (d.metric == metric)]
    assert not s.duplicated(['n_qubits', 'n_layers']).any()
    return {(n, L): (v, sd / np.sqrt(r)) for n, L, v, sd, r in zip(s.n_qubits, s.n_layers, s['mean'], s['std'], s.n_runs)}

def dadl(tab):
    tab = {k: (v[0] if isinstance(v, tuple) else v) for k, v in tab.items()}
    al = [LC.slope(list(NR), [tab[(n, L)] for n in NR]) for L in LS]
    rate = stats.linregress(range(2, 9), al[1:]).slope
    beta = LC.slope(list(range(2, 9)), [tab[(8, L)] for L in range(2, 9)])
    return rate, al, abs(al[-1] / beta)

def boot(tab, B=2000, seed=1):
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        tb = {k: v * np.exp(rng.normal(0, se / v)) for k, (v, se) in tab.items()}
        out.append(dadl(tb)[0])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

CASES = {'hh_q2': ('heavy_hex_true', 'G_q2'), 'grid_q0': ('grid', 'G_q0'), 'grid_q1': ('grid', 'G_q1')}
CHECKS = {'hh_q0_repeat': ('heavy_hex_true', 'G_q0'), 'hh_q1_repeat': ('heavy_hex_true', 'G_q1')}
res = {'prereg_sha256': sha, 'prereg_written_utc': P['written_utc'], 'cases': {}, 'repeat_checks': {}}

# (A) pre-registered test
for c, (a, m) in CASES.items():
    t = table(HO, a, m); rate, al, ratio = dadl(t); ci = boot(t); p = P['cases'][c]
    res['cases'][c] = dict(obs_rate=rate, obs_ci95=ci, obs_ratio=ratio, obs_regime='width' if ratio > 1 else 'depth',
                           alpha=al, w3=p['w3'], pred_cone=p['pred_rate_cone'], pred_partner=p['pred_rate_partner'],
                           err_cone=rate - p['pred_rate_cone'], err_partner=rate - p['pred_rate_partner'],
                           cone_in_ci=ci[0] <= p['pred_rate_cone'] <= ci[1],
                           partner_in_ci=ci[0] <= p['pred_rate_partner'] <= ci[1],
                           pred_ratio_cone=p['pred_ratio_cone'], pred_regime_cone=p['pred_regime_cone'])
for c, (a, m) in CHECKS.items():
    t = table(HO, a, m); rate, _, _ = dadl(t)
    res['repeat_checks'][c] = dict(new=rate, new_ci95=boot(t),
                                   old=LC.out['dadl']['heavy_hex_true' if c == 'hh_q0_repeat' else 'hh_q1'],
                                   old_ci95=LC.out['dadl_ci95']['heavy_hex_true' if c == 'hh_q0_repeat' else 'hh_q1'])
mae = lambda k: float(np.mean([abs(v[k]) for v in res['cases'].values()]))
res['mae'] = dict(cone=mae('err_cone'), partner=mae('err_partner'))
res['regime_hits_cone'] = sum(v['obs_regime'] == v['pred_regime_cone'] for v in res['cases'].values())

# (B) path-k rerun vs old single-run data
pk = {}
for t in ['path_2', 'path_3', 'path_4', 'path_5', 'path_half']:
    tb = table(PKN, t, 'G_q0'); r, _, _ = dadl(tb)
    pk[t] = dict(new=r, new_ci95=boot(tb), old=LC.out['dadl'][t], old_ci95=LC.out['dadl_ci95'][t])
res['pathk_rerun'] = pk

# (C) refit the 12-case predictors with the new path-k rates (post hoc), then 15-case pooled fit
obs12 = {t: LC.out['dadl'][t] for t in LC.TOP}
for t in pk: obs12[t] = pk[t]['new']
x_cone = {t: LC.cone(t, 8, 3) / 8 for t in LC.TOP}
x_rho = {t: float(LC.out['rho'][t] >= 2) for t in LC.TOP}
def fit(xd, yd, keys):
    x = np.array([xd[k] for k in keys]); y = np.array([yd[k] for k in keys])
    f = stats.linregress(x, y); return f, LC.loo_r2(x, y)
refit = {}
for name, xd in (('cone_n8_L3', x_cone), ('rho_ge2', x_rho)):
    f, loo = fit(xd, obs12, LC.TOP)
    refit[name] = dict(r2=f.rvalue ** 2, loo_r2=loo, slope=f.slope, intercept=f.intercept,
                       heldout_pred={c: f.intercept + f.slope * (P['cases'][c]['w3'] if name == 'cone_n8_L3' else 1.0) for c in CASES})
res['refit_12_newpathk'] = refit
all15 = dict(obs12); xc15 = dict(x_cone); xr15 = dict(x_rho)
for c in CASES:
    all15[c] = res['cases'][c]['obs_rate']; xc15[c] = P['cases'][c]['w3']; xr15[c] = 1.0
keys15 = list(LC.TOP) + list(CASES)
res['fit_15'] = {}
for name, xd in (('cone_n8_L3', xc15), ('rho_ge2', xr15)):
    f, loo = fit(xd, all15, keys15); res['fit_15'][name] = dict(r2=f.rvalue ** 2, loo_r2=loo)
json.dump(res, open(os.path.join(HERE, 'heldout_score.json'), 'w'), indent=1, default=float)

print('PRE-REGISTERED TEST (frozen predictions, sha ok)')
for c, v in res['cases'].items():
    print(f"  {c:8s} obs {v['obs_rate']:.3f} CI [{v['obs_ci95'][0]:.3f},{v['obs_ci95'][1]:.3f}] ratio {v['obs_ratio']:.2f} ({v['obs_regime']})"
          f" | cone {v['pred_cone']:.3f} err {v['err_cone']:+.3f} in_ci={v['cone_in_ci']} regime_pred={v['pred_regime_cone']}"
          f" | partner {v['pred_partner']:.3f} err {v['err_partner']:+.3f} in_ci={v['partner_in_ci']}")
print('  MAE', res['mae'], ' cone regime hits', res['regime_hits_cone'], '/3')
print('REPEATS'); [print(' ', k, {a: (round(b, 3) if isinstance(b, float) else [round(x, 3) for x in b]) for a, b in v.items()}) for k, v in res['repeat_checks'].items()]
print('PATH-K RERUN'); [print(f"  {k:10s} new {v['new']:.3f} [{v['new_ci95'][0]:.3f},{v['new_ci95'][1]:.3f}]  old {v['old']:.3f} [{v['old_ci95'][0]:.3f},{v['old_ci95'][1]:.3f}]") for k, v in pk.items()]
print('REFIT 12 (new path-k):', {k: {a: (round(b, 3) if isinstance(b, float) else {c: round(d, 3) for c, d in b.items()}) for a, b in v.items()} for k, v in refit.items()})
print('FIT 15:', {k: {a: round(b, 3) for a, b in v.items()} for k, v in res['fit_15'].items()})

# (D) Proper yardstick: 95% regression prediction intervals for the frozen fits (12 cases, original
#     path data, exactly as at pre-registration), and leave-one-out errors on those 12 cases.
def pred_interval(x, y, x0):
    n = len(x); f = stats.linregress(x, y); r = y - (f.intercept + f.slope * x)
    s = np.sqrt(np.sum(r ** 2) / (n - 2)); sxx = np.sum((x - x.mean()) ** 2)
    h = s * np.sqrt(1 + 1 / n + (x0 - x.mean()) ** 2 / sxx) * stats.t.ppf(0.975, n - 2)
    yh = f.intercept + f.slope * x0
    return yh, yh - h, yh + h, s
def loo_err(x, y):
    e = []
    for i in range(len(x)):
        k = np.arange(len(x)) != i; f = stats.linregress(x[k], y[k]); e.append(y[i] - (f.intercept + f.slope * x[i]))
    return np.array(e)
y_old = np.array([LC.out['dadl'][t] for t in LC.TOP])
X = {'cone_n8_L3': (np.array([x_cone[t] for t in LC.TOP]), {c: P['cases'][c]['w3'] for c in CASES}),
     'rho_ge2': (np.array([x_rho[t] for t in LC.TOP]), {c: 1.0 for c in CASES})}
pi = {}
for name, (x, x0s) in X.items():
    e = loo_err(x, y_old)
    pi[name] = dict(loo_abs_max=float(np.abs(e).max()), loo_abs_mean=float(np.abs(e).mean()), cases={})
    for c, x0 in x0s.items():
        yh, lo, hi, s = pred_interval(x, y_old, x0); o = res['cases'][c]['obs_rate']
        pi[name]['resid_sd'] = float(s)
        pi[name]['cases'][c] = dict(pred=float(yh), pi95=[float(lo), float(hi)], obs=o, inside=bool(lo <= o <= hi))
res['prediction_intervals'] = pi
# (E) without path_half (full duplicate of another path variant at every n)
keys11 = [t for t in LC.TOP if t != 'path_half']
for name, xd in (('cone_n8_L3', x_cone), ('rho_ge2', x_rho)):
    f, loo = fit(xd, obs12, keys11); res.setdefault('fit_11_no_pathhalf_newpathk', {})[name] = dict(r2=f.rvalue ** 2, loo_r2=loo)
    keys14 = keys11 + list(CASES); f, loo = fit(xc15 if name == 'cone_n8_L3' else xr15, all15, keys14)
    res.setdefault('fit_14_no_pathhalf', {})[name] = dict(r2=f.rvalue ** 2, loo_r2=loo)
json.dump(res, open(os.path.join(HERE, 'heldout_score.json'), 'w'), indent=1, default=float)
print('PREDICTION INTERVALS (frozen 12-case fits):')
for k, v in pi.items():
    print(f"  {k}: resid sd {v['resid_sd']:.3f}, LOO |err| max {v['loo_abs_max']:.3f} mean {v['loo_abs_mean']:.3f}")
    for c, d in v['cases'].items(): print(f"     {c:8s} pred {d['pred']:.3f} PI [{d['pi95'][0]:.3f},{d['pi95'][1]:.3f}] obs {d['obs']:.3f} inside={d['inside']}")
print('no path_half, 11 cases new path data:', res['fit_11_no_pathhalf_newpathk']); print('14 cases:', res['fit_14_no_pathhalf'])

# (F) Numbers quoted in the paper that are not stored elsewhere.
# 7-case fit: drop all five path variants (original data).
k7 = [t for t in LC.TOP if not t.startswith('path_')]
x7 = np.array([x_cone[t] for t in k7]); y7 = np.array([LC.out['dadl'][t] for t in k7]); f7 = stats.linregress(x7, y7)
res['fit_7_no_path'] = dict(r2=f7.rvalue ** 2, loo_r2=LC.loo_r2(x7, y7))
# ratio-rate line on the 11 qubit-0 cases, with the original and with the repeated path data
N = json.load(open(os.path.join(HERE, 'numbers.json')))
q0 = [t for t in LC.TOP if t != 'hh_q1']
def ratio_rate(path_source):
    xs, ys = [], []
    for t in q0:
        if t.startswith('path_') and path_source == 'new':
            tb = table(PKN, t, 'G_q0'); r, _, ratio = dadl(tb)
        else:
            src = N['pathk'][t] if t.startswith('path_') else N['main'][t]; r, ratio = src['dadl'], src['ratio']
        xs.append(r); ys.append(ratio)
    f = stats.linregress(xs, ys); return dict(intercept=f.intercept, slope=f.slope, r2=f.rvalue ** 2)
res['ratio_rate_line'] = {'original_path': ratio_rate('old'), 'repeated_path': ratio_rate('new')}
# in-sample light-cone prediction for heavy-hex qubit 0 from the 11-case fit (qubit 1 excluded)
k11 = [t for t in LC.TOP if t != 'hh_q1']
f11 = stats.linregress([x_cone[t] for t in k11], [LC.out['dadl'][t] for t in k11])
res['hh_q0_pred_from_11'] = f11.intercept + f11.slope * x_cone['heavy_hex_true']
json.dump(res, open(os.path.join(HERE, 'heldout_score.json'), 'w'), indent=1, default=float)
print('7-case fit:', res['fit_7_no_path']); print('ratio-rate lines:', res['ratio_rate_line']); print('hh q0 pred (11-case fit):', res['hh_q0_pred_from_11'])
