"""Scores the CNOT-direction run against numbers/prereg_direction.json, using exactly its
pass rule. Written before the run. Reads outputs_direction/direction_cells.csv (flipped
circuits and the linear baseline) and outputs_heldout/heldout_cells.csv (heavy-hex and grid
baselines). Writes numbers/direction_score.json.
Usage: python numbers/direction_score.py [--root TQE_LOCAL_DIR] [--direction-dir DIR]
(--root is needed only when this file is run from a copy outside tqe_local/numbers)"""
import os, sys, json, hashlib, argparse
import numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=None); ap.add_argument('--direction-dir', default=None); a = ap.parse_args()
if a.root: R = os.path.abspath(a.root)
OLD = os.path.join(R, 'code') if os.path.isdir(os.path.join(R, 'code')) else R
if a.direction_dir is None: a.direction_dir = os.path.join(OLD, 'outputs_direction')

PJ = os.path.join(H, 'prereg_direction.json')
h = hashlib.sha256(open(PJ, 'rb').read()).hexdigest()
assert h == open(os.path.join(H, 'prereg_direction.sha256')).read().split()[0], 'prediction file changed'
P = json.load(open(PJ))

D = pd.read_csv(os.path.join(a.direction_dir, 'direction_cells.csv'))
D = D[(D.code_version == 'direction-v1') & (D.n_runs == 20) & (D.n_samples == 50)]
HO = pd.read_csv(os.path.join(OLD, 'outputs_heldout', 'heldout_cells.csv'))
HO = HO[(HO.code_version == 'heldout-v1') & (HO.n_runs == 20) & (HO.n_samples == 50)]

def tab(d, topo, metric):
    s = d[(d.ansatz == topo) & (d.metric == metric)]
    assert not s.duplicated(['n_qubits', 'n_layers']).any()
    return {(int(n), int(L)): (v, sd / np.sqrt(r)) for n, L, v, sd, r in zip(s.n_qubits, s.n_layers, s['mean'], s['std'], s.n_runs)}

def series(topo, metric):
    # heavy-hex and grid baselines come from the held-out run; everything else from this run
    return tab(HO if topo in ('heavy_hex_true', 'grid') else D, topo, metric)

def rate(g, nr, lr):
    sl = lambda L: stats.linregress(np.log(list(nr)), np.log([g[(n, L)][0] for n in nr])).slope
    return stats.linregress(list(lr), [sl(L) for L in lr]).slope

def boot_delta(gf, gb, nr, lr, B=2000, seed=1):
    """95% interval of rate(flip) - rate(base); flip and base cells redrawn independently."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        df = {k: (v * np.exp(rng.normal(0, se / v)), se) for k, (v, se) in gf.items()}
        db = {k: (v * np.exp(rng.normal(0, se / v)), se) for k, (v, se) in gb.items()}
        out.append(rate(df, nr, lr) - rate(db, nr, lr))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

WIN = [(range(n0, 11), range(l0, 9)) for n0 in (3, 4, 5) for l0 in (2, 3, 4)]
wn = lambda nr, lr: f'n{nr.start}-10,L{lr.start}-8'
REF = P['protocol']['reference_window']; assert wn(*WIN[0]) == REF

res = {'prereg_sha256': h, 'cases': {}}
for name, c in P['cases'].items():
    m = c['measured_qubit']; sign = c['predicted_sign']; r = {}
    for kind in ('G', 'Gall'):
        met = f'{kind}_q{m}'
        gf, gb = series(c['flipped_topology'], met), series(c['base_topology'], met)
        deltas = {wn(nr, lr): rate(gf, nr, lr) - rate(gb, nr, lr) for nr, lr in WIN}
        n_sign = sum(np.sign(v) == sign for v in deltas.values())
        r[kind] = dict(rate_base_ref=rate(gb, *WIN[0]), rate_flip_ref=rate(gf, *WIN[0]), delta=deltas,
                       windows_with_predicted_sign=int(n_sign), delta_ref=deltas[REF],
                       delta_ref_ci95=boot_delta(gf, gb, *WIN[0]))
    g = r['G']
    g['passes'] = bool(g['windows_with_predicted_sign'] >= 8 and abs(g['delta_ref']) > 0.03)
    pf = c['cone_dir_fit_pred_flip']
    g['cone_dir_pred_flip'] = pf; g['flip_inside_cone_dir_pi'] = bool(pf[1] <= g['rate_flip_ref'] <= pf[2])
    res['cases'][name] = r
k = sum(v['G']['passes'] for v in res['cases'].values())
res['n_pass'] = k
res['verdict'] = 'supported' if k >= 4 else ('partly supported' if k >= 2 else 'not supported')
res['secondary_Gall_cases_with_8of9_sign'] = sum(v['Gall']['windows_with_predicted_sign'] >= 8 for v in res['cases'].values())
json.dump(res, open(os.path.join(H, 'direction_score.json'), 'w'), indent=1, default=float)

print(f"prediction file sha256 ok ({h[:12]}...)")
for name, v in res['cases'].items():
    g, ga = v['G'], v['Gall']
    print(f"{name:10s} pred {P['cases'][name]['predicted']:7s} | G: base {g['rate_base_ref']:.3f} flip {g['rate_flip_ref']:.3f} "
          f"delta {g['delta_ref']:+.3f} [{g['delta_ref_ci95'][0]:+.3f},{g['delta_ref_ci95'][1]:+.3f}] sign {g['windows_with_predicted_sign']}/9 "
          f"-> {'PASS' if g['passes'] else 'fail'} | Gall: delta {ga['delta_ref']:+.3f} sign {ga['windows_with_predicted_sign']}/9")
print(f"\n{k} of 5 cases pass -> hypothesis {res['verdict']}; all-parameter: {res['secondary_Gall_cases_with_8of9_sign']}/5 cases with 8/9 signs")
