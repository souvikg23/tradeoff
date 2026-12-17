"""Effective dimension at n=8, L=8 for the seven main topologies (Appendix B).
Uses metrics.qfim_metrics with its defaults: one run, seed 0, 15 parameter samples,
block-diagonal QFI, M=1000. Writes numbers/effdim_n8L8.json (eff_dim / p, p = 64)."""
import os, sys, json
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
sys.path.insert(0, os.path.join(R, 'code') if os.path.isdir(os.path.join(R, 'code')) else R)
from metrics import qfim_metrics
out = {t: qfim_metrics(t, 8, 8, seed=0)['eff_dim'] / 64
       for t in ['brick', 'linear', 'heavy_hex_true', 'heavy_hex', 'star', 'all_to_all', 'ring']}
json.dump(out, open(os.path.join(H, 'effdim_n8L8.json'), 'w'), indent=1); print(out)
