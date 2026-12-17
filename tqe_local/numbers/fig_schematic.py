"""Schematic of the entangling topologies at n=8 (QMI manuscript, Fig. 1).
Arrows run from CNOT control to target; brick uses CZ (no arrow) and shows layer-1 gates solid,
layer-2 gates dashed. Filled markers are the measured qubits studied in the paper."""
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
sys.path.insert(0, os.path.join(R, 'code') if os.path.isdir(os.path.join(R, 'code')) else R)
from ansatze import _falcon_subgraph, _grid_subgraph, _heavy_hex_gates
FD = os.environ.get('FIG_DIR') or os.path.join(R, 'paper_qmi', 'figures')
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
n = 8
line = {i: (i, 0) for i in range(n)}
circ = {i: (np.cos(np.pi / 2 - 2 * np.pi * i / n), np.sin(np.pi / 2 - 2 * np.pi * i / n)) for i in range(n)}
starp = {0: (0, 0), **{j: (np.cos(2 * np.pi * (j - 1) / 7), np.sin(2 * np.pi * (j - 1) / 7)) for j in range(1, n)}}
hhp = {0: (0, 0), 1: (1, 0), 2: (2, 0), 4: (3, 0), 6: (4, 0), 3: (1, -1), 5: (1, -2), 7: (2, -2)}
gridrc = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (0, 2), 4: (1, 1), 5: (2, 0), 6: (0, 3), 7: (1, 2)}
gridp = {k: (c, -r) for k, (r, c) in gridrc.items()}
PANELS = [
    ('Linear', line, [(q, q + 1) for q in range(n - 1)], {0: 'q0'}, None),
    ('Ring', circ, [(q, q + 1) for q in range(n - 1)] + [(n - 1, 0)], {0: 'q0'}, None),
    ('Brick (CZ; layer 1 solid, layer 2 dashed)', line, None, {0: 'q0'}, 'brick'),
    ('Star', starp, [(0, j) for j in range(1, n)], {0: 'q0'}, None),
    ('Chord-chain', line, _heavy_hex_gates(n), {0: 'q0'}, None),
    ('Path-3', line, [(q, q + 1) for q in range(n - 1)] + [(0, 3)], {0: 'q0'}, None),
    ('Heavy-hex (Falcon subgraph)', hhp, _falcon_subgraph(n), {0: 'q0', 1: 'q1', 2: 'q2'}, None),
    ('Grid (4x4 subgraph)', gridp, _grid_subgraph(n), {0: 'q0', 1: 'q1'}, None),
]
COLM = {'q0': '#2a78d6', 'q1': '#1baf7a', 'q2': '#eb6834'}
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.6))
for ax, (title, pos, edges, meas, kind) in zip(axs.ravel(), PANELS):
    curved = title in ('Chord-chain', 'Path-3')
    if kind == 'brick':
        for layer, ls in ((0, '-'), (1, '--')):
            for q in range(layer, n - 1, 2):
                (x1, y1), (x2, y2) = pos[q], pos[q + 1]
                off = 0.32 if layer == 0 else -0.32
                ax.plot([x1, x1, x2, x2], [y1, y1 + off, y2 + off, y2], ls=ls, color='#666', lw=1.0, zorder=1)
    else:
        for c, t in edges:
            p1, p2 = pos[c], pos[t]
            rad = 0.45 if curved and abs(c - t) > 1 else 0.0
            ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=7, color='#666', lw=0.9,
                                         shrinkA=6, shrinkB=6, connectionstyle=f'arc3,rad={rad}', zorder=1))
    for q, (x, y) in pos.items():
        if q in meas:
            ax.scatter(x, y, s=95, color=COLM[meas[q]], edgecolor='k', linewidth=0.6, zorder=3)
            ax.text(x, y, str(q), ha='center', va='center', fontsize=6.5, color='white', fontweight='bold', zorder=4)
        else:
            ax.scatter(x, y, s=80, color='white', edgecolor='#444', linewidth=0.7, zorder=3)
            ax.text(x, y, str(q), ha='center', va='center', fontsize=6.5, color='#222', zorder=4)
    ax.set_title(title, fontsize=7.5); ax.set_aspect('equal'); ax.axis('off')
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6); ax.set_ylim(min(ys) - 0.9, max(ys) + 0.9)
h = [plt.Line2D([], [], ls='', marker='o', ms=7, mfc=COLM[k], mec='k', label=f'measured qubit {k[1]}') for k in ('q0', 'q1', 'q2')]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FD, 'fig_schematic.pdf')); print('ok')
