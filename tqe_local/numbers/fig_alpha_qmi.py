"""Fig. 1 of the QMI manuscript: width exponent vs depth and its growth rate (qubit-0 topologies).
Ring at L=1 is omitted: its first-parameter variance is exactly zero there (Theorem 1)."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(f'{H}/numbers.json'))
FD = os.path.join(os.path.dirname(H), 'paper_qmi', 'figures')
T = ['brick', 'linear', 'heavy_hex_true', 'heavy_hex', 'star', 'all_to_all', 'ring']
LAB = {'brick': 'Brick', 'linear': 'Linear', 'heavy_hex': 'Chord-chain', 'heavy_hex_true': 'Heavy-hex (q0)',
       'star': 'Star', 'all_to_all': 'All-to-all', 'ring': 'Ring'}
COL = {'brick': '#1b9e77', 'linear': '#d95f02', 'heavy_hex': '#7570b3', 'heavy_hex_true': '#000000',
       'star': '#e7298a', 'all_to_all': '#66a61e', 'ring': '#e6ab02'}
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={'width_ratios': [1.25, 1]})
for t in T:
    a = np.array(J['main'][t]['alpha_L'], float); L = np.arange(1, 9)
    if t == 'ring': a, L = a[1:], L[1:]
    ax[0].plot(L, a, 'o-', ms=3, lw=1.2, color=COL[t], label=LAB[t])
ax[0].set_xlabel('Depth $L$'); ax[0].set_ylabel(r'$\hat\alpha(L)$'); ax[0].set_title('(a) Width exponent vs depth')
x = np.arange(len(T)); ax[1].bar(x, [J['main'][t]['dadl'] for t in T], color=[COL[t] for t in T])
ax[1].set_xticks(x); ax[1].set_xticklabels([LAB[t] for t in T], rotation=40, ha='right')
ax[1].set_ylabel(r'$d\hat\alpha/dL$ ($L=2$ to 8)'); ax[1].set_title('(b) Growth rate of the width exponent')
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=1.5, columnspacing=0.9)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f'{FD}/fig_alpha_vs_depth.pdf'); print('ok')

# Fig. 4: robustness across diagnostics (legend below the panels)
LAB2 = dict(LAB, heavy_hex_true='Heavy-hex (q0)')
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0)); x = np.arange(len(T)); w = 0.27
for j, (k, lab) in enumerate([('main', r'first parameter, $\langle Z_0\rangle$'), ('robust_grad_var_z0_all', r'all parameters, $\langle Z_0\rangle$'),
                              ('robust_grad_var_local_all', r'all parameters, $\frac{1}{n}\sum_i\langle Z_i\rangle$')]):
    ax[0].bar(x + (j - 1) * w, [J[k][t]['ratio'] for t in T], w, label=lab); ax[1].bar(x + (j - 1) * w, [J[k][t]['dadl'] for t in T], w)
for a, tt in zip(ax, [r'(a) Asymmetry ratio $|\hat\alpha/\hat\beta|$', r'(b) Growth rate $d\hat\alpha/dL$']):
    a.set_xticks(x); a.set_xticklabels([LAB2[t] for t in T], rotation=40, ha='right'); a.set_title(tt)
ax[0].set_yscale('log'); ax[0].axhline(1, ls='--', c='gray', lw=1)
from matplotlib.ticker import FixedLocator, FixedFormatter
ax[0].set_ylim(0.1, 20); ax[0].yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10, 20]))
ax[0].yaxis.set_major_formatter(FixedFormatter(['0.1', '0.2', '0.5', '1', '2', '5', '10', '20'])); ax[0].yaxis.set_minor_locator(FixedLocator([]))
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f'{FD}/fig_diagnostic_robustness.pdf'); print('fig4 ok')
