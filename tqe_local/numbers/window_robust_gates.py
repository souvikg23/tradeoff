"""gates() of window_robust.py, importable without running the analysis (identical code)."""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H))
from ansatze import _falcon_subgraph, _heavy_hex_gates, _grid_subgraph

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
