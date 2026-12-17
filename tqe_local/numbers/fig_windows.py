"""Growth rate of every case over the nine fit windows (QMI manuscript). Reads window_robust.json."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
FD = os.environ.get('FIG_DIR') or os.path.join(R, 'paper_qmi', 'figures')
W = json.load(open(os.path.join(H, 'window_robust.json')))
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
NAME = {'brick': 'brick', 'linear': 'linear', 'hh_q0': 'heavy-hex q0', 'chord': 'chord-chain', 'star': 'star',
        'all_to_all': 'all-to-all', 'path_2': 'path-2', 'path_3': 'path-3', 'path_4': 'path-4', 'path_5': 'path-5',
        'hh_q1': 'heavy-hex q1', 'hh_q2': 'heavy-hex q2*', 'grid_q0': 'grid q0*', 'grid_q1': 'grid q1*', 'ring': 'ring'}
cases = W['cases'] + ['ring']; ref = W['windows'][0]
rates = {t: [W['rates'][w][t] for w in W['windows']] for t in cases}
order = sorted(cases, key=lambda t: W['rates'][ref][t], reverse=True)
C1, C2, C3 = '#2a78d6', '#eb6834', '#999999'
fig, ax = plt.subplots(figsize=(7.0, 3.3))
for i, t in enumerate(order):
    rho = W['rho'].get(t, 2); col = C3 if t == 'ring' else (C1 if rho < 2 else C2)
    lo, hi = min(rates[t]), max(rates[t])
    ax.plot([i, i], [lo, hi], color=col, lw=4, alpha=0.35, solid_capstyle='round')
    ax.scatter([i] * len(rates[t]), rates[t], s=6, color=col, alpha=0.7, zorder=2)
    ax.scatter(i, W['rates'][ref][t], s=30, color=col, marker='D' if t in W['new'] else 'o', edgecolor='k', linewidth=0.5, zorder=3)
ax.set_xticks(range(len(order))); ax.set_xticklabels([NAME[t] for t in order], rotation=45, ha='right')
ax.set_ylabel(r'$d\hat\alpha/dL$'); ax.axhline(0, color='#ccc', lw=0.8)
h = [plt.Line2D([], [], ls='', marker='o', color=C1, label=r'$\rho\leq1$'), plt.Line2D([], [], ls='', marker='o', color=C2, label=r'$\rho\geq2$'),
     plt.Line2D([], [], ls='', marker='o', color=C3, label='ring'),
     plt.Line2D([], [], ls='', marker='o', mfc='white', mec='k', label=r'$n=3$–10, $L=2$–8'),
     plt.Line2D([], [], ls='', marker='D', mfc='white', mec='k', label='pre-specified case')]
ax.legend(handles=h, frameon=False, fontsize=7, ncol=5, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(FD, 'fig_windows.pdf')); print('ok')
