"""Pre-specified predictions for the CNOT-direction test (written before any simulation
of the re-oriented circuits). Writes numbers/prereg_direction.json and its SHA-256 in
numbers/prereg_direction.sha256. Refuses to overwrite either file unless --force.

Hypothesis (from Section 7 of the manuscript): a measured qubit that is a CNOT target in
the last entangling block spreads Z_m onto its partner at once, so its width sensitivity
grows faster with depth than when it is a control. Re-orienting only the CNOTs on the
measured qubit keeps the coupling graph, the gate order, the partner count rho and the
undirected light cone unchanged; only the direction-aware light cone changes. The
undirected light cone and the partner rule therefore predict no change.
"""
import os, sys, json, hashlib, datetime, argparse
import numpy as np
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
sys.path.insert(0, os.path.join(R, 'code') if os.path.isdir(os.path.join(R, 'code')) else R)
import ansatze as A

ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true'); args = ap.parse_args()
OUT = os.path.join(H, 'prereg_direction.json'); SHA = os.path.join(H, 'prereg_direction.sha256')
if (os.path.exists(OUT) or os.path.exists(SHA)) and not args.force:
    sys.exit(f'{OUT} exists; refusing to overwrite (use --force only before any simulation)')

def edges(topo, n):
    return A.oriented_edges(topo, n) if topo in A.ORIENTED else A.base_edges(topo, n)

def cone(topo, n, L, m, directed):
    S = {m}
    for layer in reversed(range(L)):
        g = edges(topo, n)
        if directed and layer == L - 1:
            for c, t in reversed(g):
                if t in S: S ^= {c}
            continue
        for a, b in reversed(g):
            if a in S or b in S: S |= {a, b}
    return S

# (case, flipped topology, base topology, measured qubit, predicted sign of rate(flip) - rate(base))
CASES = [
    ('linear_q0', 'linear_in0', 'linear', 0, -1),
    ('hh_q0', 'heavy_hex_true_rev01', 'heavy_hex_true', 0, -1),
    ('hh_q1', 'heavy_hex_true_rev01', 'heavy_hex_true', 1, +1),
    ('grid_q0', 'grid_in0', 'grid', 0, -1),
    ('grid_q1', 'grid_out1', 'grid', 1, +1),
]

# direction-aware coverage fit from the window analysis (reference window, eleven fitted cases)
W = json.load(open(os.path.join(H, 'window_robust.json')))
ref = W['windows'][0]; FIT = W['fitted']
x = np.array([W['predictors']['cone_dir'][t] for t in FIT]); y = np.array([W['rates'][ref][t] for t in FIT])
f = stats.linregress(x, y); r = y - (f.intercept + f.slope * x); s = np.sqrt(np.sum(r ** 2) / (len(x) - 2))
def pint(x0):
    h = s * np.sqrt(1 + 1 / len(x) + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)) * stats.t.ppf(0.975, len(x) - 2)
    yh = f.intercept + f.slope * x0; return [yh, yh - h, yh + h]

cases = {}
for name, flip, base, m, sign in CASES:
    removed = [n for n in range(3, 13) if m not in cone(flip, n, 1, m, True)]
    wb, wf = len(cone(base, 8, 3, m, True)) / 8, len(cone(flip, 8, 3, m, True)) / 8
    ub, uf = len(cone(base, 8, 3, m, False)) / 8, len(cone(flip, 8, 3, m, False)) / 8
    pb, pf = pint(wb), pint(wf)
    cases[name] = dict(flipped_topology=flip, base_topology=base, measured_qubit=m,
                       predicted_sign=sign, predicted='faster' if sign < 0 else 'slower',
                       edges_n8_base=edges(base, 8), edges_n8_flip=edges(flip, 8),
                       cone_dir_w3_base=wb, cone_dir_w3_flip=wf, cone_w3_base=ub, cone_w3_flip=uf,
                       last_block_removes_m_for_n=removed,
                       cone_dir_fit_pred_base=pb, cone_dir_fit_pred_flip=pf,
                       cone_dir_fit_pred_delta=pf[0] - pb[0])

out = dict(
    written_utc=datetime.datetime.now(datetime.UTC).isoformat().replace('+00:00', 'Z'),
    hypothesis='A measured qubit that is a CNOT target in the last block has a faster-growing width sensitivity than when it is a control (first-parameter variance).',
    competing_predictions='Undirected light cone and partner rule: no change (they are identical for base and flipped circuits).',
    protocol=dict(n_qubits='2..12', n_layers='1..8', runs=20, samples=50, seeds='0..19',
                  metrics=['G_q{m} (first-layer angle on m)', 'Gall_q{m} (all parameters)'],
                  baselines='heavy_hex_true and grid: outputs_heldout/heldout_cells.csv (code_version heldout-v1, same seeds and grad_run); linear: re-run in the same job as the flipped circuits',
                  windows=[f'n{a}-10,L{b}-8' for a in (3, 4, 5) for b in (2, 3, 4)], reference_window='n3-10,L2-8',
                  rate='slope over L of the log-log width exponent fitted over the window, as in numbers/window_robust.py'),
    pass_rule=dict(
        per_case='delta = rate(flipped) - rate(base) for G_q{m}. A case passes if delta has the predicted sign in at least 8 of the 9 windows AND |delta| > 0.03 in the reference window.',
        overall='Hypothesis supported if at least 4 of the 5 cases pass; partly supported if 2 or 3 pass; not supported if 0 or 1 pass.',
        secondary='Reported but not scored: the same sign count for Gall_q{m}; the numeric prediction of the direction-aware coverage fit with its 95% prediction interval (reference window).'),
    cone_dir_fit=dict(window=ref, cases=FIT, intercept=f.intercept, slope=f.slope, resid_sd=s),
    cases=cases)
txt = json.dumps(out, indent=1, default=float)
open(OUT, 'w').write(txt)
h = hashlib.sha256(txt.encode()).hexdigest()
open(SHA, 'w').write(f'{h}  prereg_direction.json\n')
print(txt); print('sha256', h)
