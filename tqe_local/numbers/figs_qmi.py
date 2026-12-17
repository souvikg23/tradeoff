"""Figures new to the QMI version: light cone vs partner count, and classifier with the qubit-1 test.
Reads numbers.json and lightcone.json only. Writes to $FIG_DIR or ../paper_qmi/figures."""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
FD = os.environ.get('FIG_DIR') or os.path.join(R, 'paper_qmi', 'figures'); os.makedirs(FD, exist_ok=True)
N = json.load(open(os.path.join(H, 'numbers.json'))); LC = json.load(open(os.path.join(H, 'lightcone.json')))
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#555', 'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444',
                     'pdf.fonttype': 42})
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'   # rho=1, rho>=2, qubit-1 test (validated palette)
NAME = {'brick': 'brick', 'linear': 'linear', 'heavy_hex_true': 'heavy-hex (q0)', 'heavy_hex': 'chord-chain',
        'star': 'star', 'all_to_all': 'all-to-all', 'path_2': 'path-2', 'path_3': 'path-3', 'path_4': 'path-4',
        'path_5': 'path-5', 'path_half': 'path-n/2', 'hh_q1': 'heavy-hex (q1)'}
TOP = list(NAME)
obs = {t: LC['dadl'][t] for t in TOP}; pred = LC['depthwise_cone_model']['dadl_pred']; rho = LC['rho']
def style(t):
    if t == 'hh_q1': return C3, 'D'
    return (C1, 'o') if rho[t] == 1 else (C2, 's')

fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
ci = LC['dadl_ci95']; err = lambda t: [[obs[t] - ci[t][0]], [ci[t][1] - obs[t]]]
DF = LC['direct_fits']
# (a) early light-cone coverage (n=8, L=3) vs observed rate
a = ax[0]; lo, hi = -0.65, 0.05
xc = {t: LC['cone'][t]['8,3'] / 8 for t in TOP}
fa = DF['cone_n8_L3_frac']; xx = np.linspace(0.45, 1.05, 20)
a.plot(xx, fa['intercept'] + fa['slope'] * xx, color='#999', lw=1.2, zorder=1)
rng = np.random.default_rng(3)
for t in TOP:
    c, m = style(t); xj = xc[t] + (rng.uniform(-0.015, 0.015) if t not in ('hh_q1',) else 0)
    a.errorbar(xj, obs[t], yerr=err(t), fmt='none', ecolor=c, elinewidth=1, capsize=0, zorder=2)
    a.scatter(xj, obs[t], s=34, c=c, marker=m, edgecolor='white', linewidth=1.1, zorder=3)
for t, dx, dy in (('brick', 10, 8), ('linear', 12, -16), ('heavy_hex_true', -14, -22), ('hh_q1', -72, -3)):
    a.annotate(NAME[t], (xc[t], obs[t]), xytext=(dx, dy), textcoords='offset points', fontsize=7.5, color='#333',
               arrowprops=None if t == 'hh_q1' else dict(arrowstyle='-', color='#999', lw=0.6), ha='left' if dx > 0 else 'right')
a.text(0.985, -0.30, 'seven cases\nat full coverage', fontsize=7, color='#555', ha='right')
a.set_xlim(0.42, 1.08); a.set_ylim(lo, hi)
a.set_xlabel('fraction of 8 qubits in the light cone after 3 layers'); a.set_ylabel(r'observed $d\hat\alpha/dL$')
a.set_title(f"(a) early light cone: $R^2$ = {fa['r2']:.2f} (LOO {fa['loo_r2']:.2f})", fontsize=9, loc='left')
# (b) partner count
b = ax[1]; fb = DF['rho_ge2']
for t in TOP:
    c, m = style(t); x = {1: 1, 2: 2, 3: 3}.get(rho[t], 4) + rng.uniform(-0.12, 0.12)
    b.errorbar(x, obs[t], yerr=err(t), fmt='none', ecolor=c, elinewidth=1, capsize=0, zorder=2)
    b.scatter(x, obs[t], s=34, c=c, marker=m, edgecolor='white', linewidth=1.1, zorder=3)
    if t in ('brick', 'linear', 'heavy_hex_true', 'hh_q1', 'star'):
        b.annotate('star, all-to-all' if t == 'star' else NAME[t], (x, obs[t]), xytext=(6, -3), textcoords='offset points', fontsize=7.5, color='#333')
b.set_xticks([1, 2, 3, 4]); b.set_xticklabels([r'$\leq 1$', '2', '3', r'$n{-}1$'])
b.set_xlim(0.5, 5.3); b.set_ylim(lo, hi)
b.set_xlabel(r'direct partners $\rho$ of the measured qubit per layer'); b.set_ylabel(r'observed $d\hat\alpha/dL$')
b.set_title(f"(b) partner rule: $R^2$ = {fb['r2']:.2f} (LOO {fb['loo_r2']:.2f})", fontsize=9, loc='left')
h = [plt.Line2D([], [], ls='', marker='o', color=C1, label=r'$\rho\leq 1$'),
     plt.Line2D([], [], ls='', marker='s', color=C2, label=r'$\rho\geq2$'),
     plt.Line2D([], [], ls='', marker='D', color=C3, label='heavy-hex, qubit 1')]
b.legend(handles=h, frameon=False, fontsize=7.5, loc='upper right')
fig.savefig(os.path.join(FD, 'fig_lightcone.pdf')); plt.close(fig)

# classifier with qubit-1 point
c = N['classifier']; q = N['q1_classifier']
fig, a = plt.subplots(figsize=(3.4, 2.9), constrained_layout=True)
xs = np.array(c['x']); ys = np.array(c['y']); xx = np.linspace(-0.65, 0.0, 50)
a.plot(xx, c['intercept'] + c['slope'] * xx, color='#888', lw=1.5, zorder=1)
a.axhline(1, color='#ccc', lw=0.8, ls='--', zorder=0)
a.axvspan(-0.65, q['train_x_min'], color='#f2f2f0', zorder=0)
for x, y, nm in zip(xs, ys, c['names']):
    t = nm if nm in rho else nm
    col, m = (C1, 'o') if rho.get(t, 2) == 1 else (C2, 's')
    a.scatter(x, y, s=32, c=col, marker=m, edgecolor='white', linewidth=1.2, zorder=3)
a.scatter(q1x := N['q1check']['G_q1']['dadl'], q['obs'], s=46, c=C3, marker='D', edgecolor='white', linewidth=1.2, zorder=4)
a.annotate(f"qubit 1 (not fitted)\nobserved {q['obs']:.2f}", (q1x, q['obs']), xytext=(-6, -75), textcoords='offset points', fontsize=7.5, color='#333')
a.text(-0.64, 0.12, 'outside fitted range', fontsize=7, color='#777')
a.set_xlim(-0.65, 0.0); a.set_xlabel(r'$d\hat\alpha/dL$'); a.set_ylabel(r'asymmetry ratio $|\hat\alpha/\hat\beta|$')
a.set_title(f"fit on 11 qubit-0 cases, $R^2$ = {c['r2']:.2f}", fontsize=8.5, loc='left')
fig.savefig(os.path.join(FD, 'fig_classifier_q1.pdf')); plt.close(fig)
print('wrote', FD)
