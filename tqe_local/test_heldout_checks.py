"""
test_heldout_checks.py
======================
Independent tests for run_heldout_checks.py and the `grid` topology in
ansatze.py, written from the brief (kaggle_v3/BRIEF.md), not from the code.

Run from the code directory:   python3 test_heldout_checks.py
Prints PASS/FAIL per test, ends with 'ALL TESTS PASSED' and exits 0 only if
every test passes (exit 1 otherwise). Target runtime < 3 min on 2 CPUs.
"""

import argparse
import ast
import contextlib
import io
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from collections import deque

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import numpy as np
import pandas as pd
import pennylane as qml

import ansatze
import run_heldout_checks as H

LABELS = ["2", "3", "4", "5", "half"]
TWO_PI = 2 * np.pi

# ---------------------------------------------------------------------------
# Reference material (independent of the code under test)
# ---------------------------------------------------------------------------
# Falcon-27 coupling map as in the ORIGINAL ansatze.py (pre-Nov-2026).
FALCON27_REF = [
    (0, 1), (1, 2), (1, 4), (2, 3), (3, 5), (4, 7), (5, 8), (6, 7),
    (7, 10), (8, 9), (8, 11), (10, 12), (11, 14), (12, 13), (12, 15),
    (13, 14), (14, 16), (15, 18), (16, 19), (17, 18), (18, 21), (19, 20),
    (19, 22), (21, 23), (22, 25), (23, 24), (24, 25), (25, 26),
]


def ref_falcon_subgraph(n, root=0):
    adj = {}
    for a, b in FALCON27_REF:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    order, seen, q = [], {root}, deque([root])
    while q and len(order) < n:
        v = q.popleft()
        order.append(v)
        for w in sorted(adj[v]):
            if w not in seen:
                seen.add(w)
                q.append(w)
    lab = {v: i for i, v in enumerate(order)}
    return [(lab[a], lab[b]) for a, b in FALCON27_REF if a in lab and b in lab]


def ref_legacy_heavy_hex(n):
    gates = [(i, i + 1) for i in range(n - 1)]
    gates += [(i, i + 2) for i in range(0, n - 2, 3) if i + 2 < n]
    seen, out = set(), []
    for g in gates:
        k = (min(g), max(g))
        if k not in seen:
            seen.add(k)
            out.append(g)
    return out


def ref_entangle_gates(name, n, layer):
    """Original (pre-Nov-2026) entangling blocks as (gate, wires) lists."""
    if name == "linear":
        return [("CNOT", (q, q + 1)) for q in range(n - 1)]
    if name == "ring":
        return [("CNOT", (q, q + 1)) for q in range(n - 1)] + ([("CNOT", (n - 1, 0))] if n > 1 else [])
    if name == "brick":
        return [("CZ", (q, q + 1)) for q in range(0 if layer % 2 == 0 else 1, n - 1, 2)]
    if name == "all_to_all":
        return [("CNOT", (i, j)) for i in range(n) for j in range(i + 1, n)]
    if name == "star":
        return [("CNOT", (0, j)) for j in range(1, n)]
    if name == "heavy_hex":
        return [("CNOT", g) for g in ref_legacy_heavy_hex(n)]
    if name == "heavy_hex_true":
        return [("CNOT", g) for g in ref_falcon_subgraph(n)]
    raise ValueError(name)


def ref_circuit_ops(entangle, n, L, params):
    ops = []
    idx = 0
    for layer in range(L):
        for q in range(n):
            ops.append(("RY", (q,), (float(params[idx]),)))
            idx += 1
        for g, w in entangle(n, layer):
            ops.append((g, tuple(w), ()))
    return ops


_PREREG_SRC_FALLBACK = '''
def grid_subgraph(n, side=4):
    from collections import deque
    order, seen, q = [], {(0, 0)}, deque([(0, 0)])
    while q and len(order) < n:
        r, c = q.popleft(); order.append((r, c))
        for dr, dc in ((0, 1), (1, 0)):
            v = (r + dr, c + dc)
            if v[0] < side and v[1] < side and v not in seen: seen.add(v); q.append(v)
    lab = {v: i for i, v in enumerate(order)}
    E = set()
    for (r, c), i in lab.items():
        for v in ((r, c + 1), (r + 1, c)):
            if v in lab: E.add((min(i, lab[v]), max(i, lab[v])))
    return sorted(E)
'''


def load_prereg_grid_subgraph():
    """grid_subgraph extracted (via ast, NOT imported: importing rewrites the
    pre-registration json) from numbers/prereg_predictions.py. Falls back to an
    embedded verbatim copy when the numbers/ folder is absent (Kaggle)."""
    path = os.path.join(os.path.dirname(HERE), "numbers", "prereg_predictions.py")
    src, origin = _PREREG_SRC_FALLBACK, "embedded copy"
    if os.path.exists(path):
        tree = ast.parse(open(path).read())
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "grid_subgraph"]
        assert fn, "grid_subgraph not found in prereg_predictions.py"
        src, origin = ast.get_source_segment(open(path).read(), fn[0]), path
    ns = {}
    exec(src, ns)
    return ns["grid_subgraph"], origin


# Expected values copied from outputs_reviewer_checks/grad_measured_qubit.csv
# (used when that csv is not shipped, e.g. on Kaggle).
REG_EXPECTED = {
    (2, 1): {"G_q0": 0.47718891634203925, "G_q1": 0.2548013166151708,
             "Gall_q0": 0.23859445817101962, "Gall_q1": 0.24869502619387082},
    (3, 2): {"G_q0": 0.35801159616541495, "G_q1": 0.15943937681744563,
             "Gall_q0": 0.14287312325340298, "Gall_q1": 0.12934384835930107},
}


def ops_of(fn, *args):
    with qml.queuing.AnnotatedQueue() as q:
        fn(*args)
    tape = qml.tape.QuantumScript.from_queue(q)
    return [(op.name, tuple(int(w) for w in op.wires), tuple(float(p) for p in op.parameters))
            for op in tape.operations]


def distinct_params(n_p):
    return np.array([0.013 + 0.071 * i for i in range(n_p)])


def capture_f4_circuit(label, n, L):
    """The raw circuit function of run_f4_pathk.run_one_cell, captured by
    swapping qml.qnode/qml.grad for stubs (the reference script is executed
    unmodified)."""
    tmp = tempfile.mkdtemp()
    cwd = os.getcwd()
    os.chdir(tmp)  # run_f4_pathk creates outputs_f4/ at import
    try:
        import run_f4_pathk as f4
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)
    cap = {}
    o_qnode, o_grad = qml.qnode, qml.grad

    def fake_qnode(dev, **kw):
        def deco(f):
            cap["f"] = f
            return f
        return deco

    def fake_grad(f, argnums=0):
        def g(p):
            raise RuntimeError("capture only")
        return g

    qml.qnode, qml.grad = fake_qnode, fake_grad
    try:
        res = f4.run_one_cell((label if label == "half" else int(label), n, L, 1, 0))
    finally:
        qml.qnode, qml.grad = o_qnode, o_grad
    assert res is None and "f" in cap, "could not capture run_f4_pathk circuit"
    return cap["f"]


# --- independent numpy statevector oracle ---------------------------------
def _apply_ry(psi, q, th):
    c, s = math.cos(th / 2), math.sin(th / 2)
    psi = np.moveaxis(psi, q, 0)
    a, b = psi[0].copy(), psi[1].copy()
    psi[0], psi[1] = c * a - s * b, s * a + c * b
    return np.moveaxis(psi, 0, q)


def _apply_cnot(psi, c, t):
    psi = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[c] = 1
    sub = psi[tuple(idx)]
    tt = t if t < c else t - 1
    psi[tuple(idx)] = np.flip(sub, axis=tt)
    return psi


def oracle_z(gates, n, L, p):
    psi = np.zeros((2,) * n)
    psi[(0,) * n] = 1.0
    idx = 0
    for _ in range(L):
        for q in range(n):
            psi = _apply_ry(psi, q, p[idx])
            idx += 1
        for c, t in gates:
            psi = _apply_cnot(psi, c, t)
    pr = psi ** 2
    return np.array([pr.take(0, axis=q).sum() - pr.take(1, axis=q).sum() for q in range(n)])


def oracle_jac(gates, n, L, p):
    J = np.empty((n, n * L))
    for k in range(n * L):
        pp, pm = p.copy(), p.copy()
        pp[k] += np.pi / 2
        pm[k] -= np.pi / 2
        J[:, k] = (oracle_z(gates, n, L, pp) - oracle_z(gates, n, L, pm)) / 2
    return J


def ref_pathk_gates(label, n):
    k = n // 2 if label == "half" else int(label)
    k = max(2, min(k, n - 1))
    g = [(q, q + 1) for q in range(n - 1)]
    if k < n:
        g.append((0, k))
    return g


def oracle_run(gates, n, L, n_samples, seed, qubits):
    rng = np.random.default_rng(seed)
    Js = np.array([oracle_jac(gates, n, L, rng.uniform(0, TWO_PI, n * L)) for _ in range(n_samples)])
    out = {}
    for m in qubits:
        if m < n:
            v = Js[:, m, :].var(axis=0)
            out[f"G_q{m}"] = v[m]
            out[f"Gall_q{m}"] = v.mean()
    return out


def make_args(out, **kw):
    a = argparse.Namespace(part="heldout", out=out, procs=2, nmax=10, nmax_heldout=12,
                           runs=20, samples=50, quick=False, max_hours=0, resume_from=[],
                           analyze=False)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def quiet_run(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = H.run(args)
    return rc, buf.getvalue()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_1_pathk_gate_for_gate():
    """Path-k circuits identical (names, wires, order, parameter indexing) to run_f4_pathk.py."""
    n_checked = 0
    for label in LABELS:
        for n in range(2, 13):
            for L in (1, 2, 3):
                p = distinct_params(n * L)
                ref = ops_of(capture_f4_circuit(label, n, L), p)
                got = ops_of(H.circuit_fn(f"path_{label}"), p, n, L)
                assert got == ref, f"path_{label} n={n} L={L}: ops differ\n got={got}\n ref={ref}"
                n_checked += 1
        # k recorded in rows must be the clamped k
        for n in range(2, 13):
            k = max(2, min(n // 2 if label == "half" else int(label), n - 1))
            assert H.pathk_k(label, n) == k, (label, n)
    return f"{n_checked} (label, n, L) circuits identical"


def test_2_grid_edges_and_circuit():
    """grid edges == prereg grid_subgraph (n=2..12); RY layer then those CNOTs in order every layer."""
    gs, origin = load_prereg_grid_subgraph()
    assert gs(8) == [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (3, 7), (4, 7)], gs(8)
    for n in range(2, 13):
        assert ansatze._grid_subgraph(n) == gs(n), f"n={n}: {ansatze._grid_subgraph(n)} != {gs(n)}"
        for L in (1, 2, 4):
            p = distinct_params(n * L)
            ref = ref_circuit_ops(lambda nn, layer: [("CNOT", e) for e in gs(nn)], n, L, p)
            got = ops_of(ansatze.ANSATZE["grid"], p, n, L)
            assert got == ref, f"grid n={n} L={L}: circuit differs"
            # runner uses the same circuit
            assert ops_of(H.circuit_fn("grid"), p, n, L) == ref
    assert "grid" not in ansatze.TOPOLOGIES, "grid must not enter the paper topology loops"
    return f"reference from {origin}"


def test_3a_paper_topologies_unchanged():
    """ANSATZE entries for paper topologies equal the original definitions (ops and state)."""
    assert ansatze.TOPOLOGIES == ["linear", "ring", "brick", "all_to_all", "star", "heavy_hex",
                                  "heavy_hex_true"], ansatze.TOPOLOGIES
    for t in ansatze.TOPOLOGIES:
        for n in range(2, 13):
            for L in (1, 2, 3):
                p = distinct_params(n * L)
                ref = ref_circuit_ops(lambda nn, layer, t=t: ref_entangle_gates(t, nn, layer), n, L, p)
                assert ops_of(ansatze.ANSATZE[t], p, n, L) == ref, f"{t} n={n} L={L} changed"
        # state check at fixed params, n=5, L=3
        n, L = 5, 3
        p = np.random.default_rng(7).uniform(0, TWO_PI, n * L)
        dev = qml.device("default.qubit", wires=n)

        @qml.qnode(dev)
        def st(pp):
            ansatze.ANSATZE[t](pp, n, L)
            return qml.state()

        @qml.qnode(dev)
        def st_ref(pp):
            for name, w, par in ref_circuit_ops(lambda nn, layer: ref_entangle_gates(t, nn, layer), n, L, pp):
                getattr(qml, name)(*par, wires=list(w))
            return qml.state()

        assert np.allclose(st(p), st_ref(p), atol=1e-12), f"{t}: state differs"
    # heavy_hex_true from ansatze must equal the original Falcon subgraph
    for n in range(2, 13):
        assert ansatze._falcon_subgraph(n) == ref_falcon_subgraph(n), n
    return "7 topologies x n=2..12 x L=1..3 identical"


def test_3b_regression_grad_measured_qubit():
    """heldout heavy_hex_true G_q0/G_q1 reproduce grad_measured_qubit.csv exactly (n,L)=(2,1),(3,2)."""
    csv = os.path.join(HERE, "outputs_reviewer_checks", "grad_measured_qubit.csv")
    expected = {k: dict(v) for k, v in REG_EXPECTED.items()}
    src = "embedded values"
    if os.path.exists(csv):
        d = pd.read_csv(csv, float_precision="round_trip")
        d = d[(d.ansatz == "heavy_hex_true") & (d.n_runs == 20) & (d.n_samples == 50)]
        for (n, L) in expected:
            for met in expected[(n, L)]:
                v = d[(d.n_qubits == n) & (d.n_layers == L) & (d.metric == met)]["mean"]
                assert len(v) == 1, (n, L, met)
                assert float(v.iloc[0]) == expected[(n, L)][met], "embedded values out of date"
        src = csv
    import multiprocessing as mp
    tasks = [("heldout", "heavy_hex_true", n, L, 20, 50) for (n, L) in expected]
    with mp.Pool(2) as pool:
        res = pool.map(H.cell_task, tasks)
    for task, rows, err in res:
        assert err is None, f"{task} failed: {err}"
        n, L = task[2], task[3]
        got = {r["metric"]: r["mean"] for r in rows}
        for met, v in expected[(n, L)].items():
            assert got[met] == v, f"n={n} L={L} {met}: {got[met]!r} != {v!r} (not exact)"
        for r in rows:
            assert r["seeds"] == "0-19" and r["n_runs"] == 20 and r["n_samples"] == 50, r
    return f"exact match vs {src}"


def test_4a_known_answer_n2_L1():
    """n=2,L=1 path cells: d<Z0>/dtheta0 = -sin(theta0), Var -> 1/2 within sampling error."""
    # (i) many-sample estimate with all labels (all reduce to RY RY CNOT(0,1) at n=2)
    N = 2000
    for label in LABELS:
        assert H.pathk_gates(label, 2) == [(0, 1)], H.pathk_gates(label, 2)
    out = H.grad_run("path_2", 2, 1, N, seed=123, qubits=(0,), all_z=False)
    # Var[sin^2] = 1/8 -> sd of the variance estimate = sqrt(1/8/N); bias -1/(2N)
    sd = math.sqrt(0.125 / N)
    assert abs(out["G_q0"] - 0.5) < 4 * sd + 0.5 / N, f"G_q0={out['G_q0']} vs 0.5 (tol {4*sd:.4f})"
    # (ii) per-sample exactness against -sin(theta0) for the same draws
    rng = np.random.default_rng(123)
    th0 = np.array([rng.uniform(0, TWO_PI, 2)[0] for _ in range(N)])
    assert abs(out["G_q0"] - np.var(-np.sin(th0))) < 1e-12, (out["G_q0"], np.var(-np.sin(th0)))
    # (iii) full cell protocol (20 runs x 50) for every label: E = 0.5*49/50, sd = sqrt(1/8/1000)
    import multiprocessing as mp
    with mp.Pool(2) as pool:
        res = pool.map(H.cell_task, [("pathk", f"path_{l}", 2, 1, 20, 50) for l in LABELS])
    vals = []
    for task, rows, err in res:
        assert err is None, err
        assert len(rows) == 1 and rows[0]["metric"] == "G_q0", rows
        vals.append(rows[0]["mean"])
        assert abs(rows[0]["mean"] - 0.49) < 4 * math.sqrt(0.125 / 1000), rows[0]["mean"]
    assert max(vals) == min(vals), f"identical n=2 circuits gave different G: {vals}"
    return f"N={N}: G={out['G_q0']:.4f}; cell G={vals[0]:.4f}"


def test_4b_theta_index_analytic():
    """theta_m = parameter index m = layer-0 RY on qubit m (analytic derivative)."""
    for topo in ("grid", "heavy_hex_true", "path_half"):
        n, L = 2, 3
        f = H.circuit_fn(topo)
        dev = qml.device("default.qubit", wires=n)

        @qml.qnode(dev, interface="autograd")
        def z1(p):
            f(p, n, L)
            return qml.expval(qml.PauliZ(1))

        # layers 1..L-1 zero: CNOT(0,1) applied L=3 times = one CNOT -> <Z1> = cos t0 cos t1
        t0, t1 = 0.7, 1.9
        p = qml.numpy.array([t0, t1] + [0.0] * (n * (L - 1)), requires_grad=True)
        g = qml.grad(z1)(p)
        assert abs(g[1] - (-math.cos(t0) * math.sin(t1))) < 1e-10, (topo, g)
        assert abs(g[0] - (-math.sin(t0) * math.cos(t1))) < 1e-10, (topo, g)
    # grad_run picks v[m] for theta_m and Gall = mean over all params: compare with numpy oracle
    cases = [("grid", 5, 2, (0, 1), True, ansatze._grid_subgraph(5)),
             ("heavy_hex_true", 4, 2, (0, 1, 2), True, ref_falcon_subgraph(4)),
             ("path_half", 6, 2, (0,), False, ref_pathk_gates("half", 6)),
             ("path_3", 5, 3, (0,), False, ref_pathk_gates("3", 5))]
    for topo, n, L, qs, allz, gates, in cases:
        got = H.grad_run(topo, n, L, 6, seed=3, qubits=qs, all_z=allz)
        ref = oracle_run(gates, n, L, 6, 3, qs)
        assert set(got) == set(ref), (topo, set(got), set(ref))
        for k in ref:
            assert abs(got[k] - ref[k]) < 1e-10, f"{topo} {k}: {got[k]} vs oracle {ref[k]}"
    return "analytic + numpy-oracle agreement"


def test_5_degree_column():
    """degree for heavy-hex qubit 2 and grid qubits 0/1 matches the graph."""
    gs, _ = load_prereg_grid_subgraph()

    def deg(E, m):
        return len({b for a, b in E if a == m} | {a for a, b in E if b == m})

    for n in range(2, 13):
        if n >= 3:
            assert H.degree("heavy_hex_true", n, 2) == deg(ref_falcon_subgraph(n), 2), n
        for m in (0, 1):
            assert H.degree("grid", n, m) == deg(gs(n), m), (n, m)
            assert H.degree("heavy_hex_true", n, m) == deg(ref_falcon_subgraph(n), m), (n, m)
    # spot values: grid q0 has 2 neighbours from n=3, grid q1 3 from n=5 (4x4 lattice: (0,1)->(0,0),(0,2),(1,1))
    assert H.degree("grid", 2, 0) == 1 and H.degree("grid", 3, 0) == 2
    assert H.degree("grid", 4, 1) == 1 + 1 and H.degree("grid", 12, 1) == 3
    # rows carry it
    t, rows, err = H.cell_task(("heldout", "heavy_hex_true", 5, 1, 2, 3))
    assert err is None, err
    for r in rows:
        assert r["degree"] == deg(ref_falcon_subgraph(5), r["measured_qubit"]), r
        assert r["measured_qubit"] == int(r["metric"].split("_q")[1])
    assert {r["metric"] for r in rows} == {"G_q0", "G_q1", "G_q2", "Gall_q0", "Gall_q1", "Gall_q2"}
    t, rows, err = H.cell_task(("heldout", "grid", 6, 1, 2, 3))
    assert err is None, err
    assert {r["metric"] for r in rows} == {"G_q0", "G_q1", "Gall_q0", "Gall_q1"}
    for r in rows:
        assert r["degree"] == deg(gs(6), r["measured_qubit"]), r
    return "ok"


def test_6a_defaults_protocol():
    """Default task grid: pathk n=2..10 (nmax<=12), heldout n=2..12, L=1..8, 20x50."""
    a = make_args("x", part="all")
    tasks = H.build_tasks(a)
    pk = {(t[1], t[2], t[3]) for t in tasks if t[0] == "pathk"}
    ho = {(t[1], t[2], t[3]) for t in tasks if t[0] == "heldout"}
    assert pk == {(f"path_{l}", n, L) for l in LABELS for n in range(2, 11) for L in range(1, 9)}
    assert ho == {(t, n, L) for t in ("heavy_hex_true", "grid") for n in range(2, 13) for L in range(1, 9)}
    assert all(t[4] == 20 and t[5] == 50 for t in tasks)
    a = make_args("x", part="pathk", nmax=12)
    assert max(t[2] for t in H.build_tasks(a)) == 12
    return f"{len(tasks)} tasks"


def test_6b_resume_dedup():
    """Rerun skips finished cells, no duplicate rows; n_samples/measured qubit not merged."""
    tmp = tempfile.mkdtemp()
    try:
        with patched(H, "LAYERS", [1]):
            a = make_args(tmp, part="all", nmax=3, nmax_heldout=3, runs=2, samples=3)
            rc, log1 = quiet_run(a)
            assert rc == 0, log1
            files = {p: os.path.join(tmp, p) for p in (H.PATHK_FILE, H.HELDOUT_FILE)}
            d1 = {p: pd.read_csv(f) for p, f in files.items()}
            assert len(d1[H.PATHK_FILE]) == 5 * 2, len(d1[H.PATHK_FILE])
            # heavy_hex_true: n=2 -> q0,q1 ; n=3 -> q0,q1,q2 (x2 metrics); grid: q0,q1 x2 at n=2,3
            assert len(d1[H.HELDOUT_FILE]) == (4 + 6) + (4 + 4), len(d1[H.HELDOUT_FILE])
            rc, log2 = quiet_run(a)
            assert rc == 0 and "Nothing to do" in log2, log2
            for p, f in files.items():
                d2 = pd.read_csv(f)
                assert len(d2) == len(d1[p]), f"{p}: rows changed on rerun ({len(d1[p])} -> {len(d2)})"
                assert not d2.duplicated(subset=H.KEYS).any()
            # different n_samples: new rows, old ones kept
            b = make_args(tmp, part="heldout", nmax_heldout=2, runs=2, samples=4)
            rc, log3 = quiet_run(b)
            assert rc == 0, log3
            d3 = pd.read_csv(files[H.HELDOUT_FILE])
            assert set(d3.n_samples) == {3, 4}, set(d3.n_samples)
            assert len(d3) == len(d1[H.HELDOUT_FILE]) + 8, len(d3)
            # merge pass (resume) must keep both n_samples and all measured qubits
            rc, _ = quiet_run(b)
            d4 = pd.read_csv(files[H.HELDOUT_FILE])
            assert len(d4) == len(d3), (len(d4), len(d3))
            c = d4[(d4.ansatz == "heavy_hex_true") & (d4.n_qubits == 3) & (d4.metric.str.startswith("G_"))]
            assert sorted(c.measured_qubit) == [0, 1, 2], c
            # --resume-from another directory: cells found there are skipped, rows imported
            tmp2 = tempfile.mkdtemp()
            try:
                c2 = make_args(tmp2, part="all", nmax=3, nmax_heldout=3, runs=2, samples=3,
                               resume_from=[tmp])
                rc, log5 = quiet_run(c2)
                assert rc == 0 and "Nothing to do" in log5, log5
                for p in files:
                    e = pd.read_csv(os.path.join(tmp2, p))
                    assert len(e) == len(pd.read_csv(files[p])), p
            finally:
                shutil.rmtree(tmp2, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "ok"


def test_6c_partial_cell_no_duplicates():
    """A cell with only some of its metrics on disk is rerun, and the file ends without duplicate keys."""
    tmp = tempfile.mkdtemp()
    try:
        with patched(H, "LAYERS", [1]):
            a = make_args(tmp, part="heldout", nmax_heldout=3, runs=2, samples=3)
            rc, log = quiet_run(a)
            assert rc == 0, log
            f = os.path.join(tmp, H.HELDOUT_FILE)
            d = pd.read_csv(f)
            full = len(d)
            # drop G_q2 of heavy_hex_true n=3 -> cell incomplete
            d = d[~((d.ansatz == "heavy_hex_true") & (d.n_qubits == 3) & (d.metric == "G_q2"))]
            d.to_csv(f, index=False)
            rc, log = quiet_run(a)
            assert rc == 0 and "held-out cells to do: 1" in log, log
            d2 = pd.read_csv(f)
            dup = d2[d2.duplicated(subset=H.KEYS, keep=False)]
            assert len(dup) == 0, f"duplicate key rows after partial-cell rerun:\n{dup[H.KEYS]}"
            assert len(d2) == full, (len(d2), full)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "ok"


def test_7_failures_recorded():
    """A raising cell is written to failures.csv, run() returns 1, other cells kept; rerun retries."""
    tmp = tempfile.mkdtemp()
    real = H.grad_run

    def flaky(topo, n, L, *a, **k):
        if topo == "grid" and n == 3:
            raise RuntimeError("injected failure")
        return real(topo, n, L, *a, **k)

    try:
        with patched(H, "LAYERS", [1]):
            a = make_args(tmp, part="heldout", nmax_heldout=3, runs=2, samples=3)
            with patched(H, "grad_run", flaky):
                rc, log = quiet_run(a)
            assert rc == 1, f"run() returned {rc} despite a failed cell"
            ff = os.path.join(tmp, H.FAIL_FILE)
            assert os.path.exists(ff), "failures.csv not written"
            fl = pd.read_csv(ff)
            assert len(fl) == 1 and "grid" in fl.task.iloc[0] and "injected failure" in fl.error.iloc[0], fl
            assert "FAILED" in log, log
            d = pd.read_csv(os.path.join(tmp, H.HELDOUT_FILE))
            assert not ((d.ansatz == "grid") & (d.n_qubits == 3)).any()
            assert len(d) == 4 + 6 + 4, len(d)
            rc, log = quiet_run(a)  # unpatched: retries the failed cell only
            assert rc == 0 and "held-out cells to do: 1" in log, log
            d = pd.read_csv(os.path.join(tmp, H.HELDOUT_FILE))
            assert ((d.ansatz == "grid") & (d.n_qubits == 3)).sum() == 4
        # non-finite Jacobian must raise, not be silently averaged
        def nan_circuit(topo):
            def f(p, n, L):
                for q in range(n):
                    qml.RY(p[q] * np.nan, wires=q)
            return f
        with patched(H, "circuit_fn", nan_circuit):
            t, rows, err = H.cell_task(("heldout", "grid", 2, 1, 1, 2))
        assert rows is None and err is not None, (rows, err)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # exit status of the CLI equals run()'s return value
    src = open(os.path.join(HERE, "run_heldout_checks.py")).read()
    assert "sys.exit(run(" in src, "CLI does not exit with run()'s status"
    return "ok"


def ref_exps(g, topo, nrange=range(3, 11), nb=8):
    """Verbatim logic of numbers/compute_numbers.py::exps."""
    from scipy import stats

    def slope(x, y):
        r = stats.linregress(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)))
        return r.slope, r.rvalue ** 2
    al = [slope(list(nrange), [g[(topo, n, L)] for n in nrange])[0] for L in range(1, 9)]
    a8, ra = slope(list(nrange), [g[(topo, n, 8)] for n in nrange])
    b8, rb = slope(list(range(2, 9)), [g[(topo, nb, L)] for L in range(2, 9)])
    r = stats.linregress(range(2, 9), al[1:])
    return dict(alpha=a8, alpha_r2=ra, beta=b8, beta_r2=rb, ratio=abs(a8 / b8), dadl=r.slope,
                dadl_r2=r.rvalue ** 2, alpha_L=al)


def test_8_analyze():
    """--analyze on synthetic output: finite exponents, equal to compute_numbers.exps, known slopes."""
    tmp = tempfile.mkdtemp()
    try:
        rng = np.random.default_rng(0)
        rows = []
        truth = {}
        for a, met, file in (("path_2", "G_q0", H.PATHK_FILE), ("grid", "G_q1", H.HELDOUT_FILE),
                             ("heavy_hex_true", "G_q2", H.HELDOUT_FILE)):
            c = rng.uniform(0.1, 0.4)
            for n in range(2, 13):
                for L in range(1, 9):
                    v = 0.5 * n ** (-(0.3 + c * L)) * L ** -0.7 * (1 + 0.01 * rng.standard_normal())
                    truth[(a + met, n, L)] = v
                    rows.append((file, dict(ansatz=a, part="x", k_value="", n_qubits=n, n_layers=L,
                                            metric=met, measured_qubit=int(met[-1]), degree=1,
                                            mean=v, lo=v, hi=v, std=0.0, n_runs=20, n_samples=50,
                                            seeds="0-19", seconds=0.0)))
            # exps of the runner equals compute_numbers.exps
            g = {(n, L): truth[(a + met, n, L)] for n in range(2, 13) for L in range(1, 9)}
            e, r = H.exps(g), ref_exps(truth, a + met)
            for k in ("alpha", "beta", "ratio", "dadl", "alpha_r2", "beta_r2", "dadl_r2"):
                assert abs(e[k] - r[k]) < 1e-12 and np.isfinite(e[k]), (a, k, e[k], r[k])
            assert abs(e["dadl"] - (-c)) < 0.02, (e["dadl"], -c)
        # a row from another protocol must not contaminate the default analysis
        rows.append((H.PATHK_FILE, dict(rows[0][1], n_samples=10, mean=1e-9)))
        for file in (H.PATHK_FILE, H.HELDOUT_FILE):
            pd.DataFrame([r for f, r in rows if f == file]).to_csv(os.path.join(tmp, file), index=False)
        p = subprocess.run([sys.executable, os.path.join(HERE, "run_heldout_checks.py"), "--analyze",
                            "--out", tmp], capture_output=True, text=True, timeout=120, cwd=HERE)
        assert p.returncode == 0, p.stderr[-2000:]
        lines = {}
        for ln in p.stdout.splitlines():
            parts = ln.split()
            if len(parts) >= 6 and parts[0] in ("path_2", "grid", "heavy_hex_true"):
                lines[(parts[0], parts[1])] = parts
        for a, met in (("path_2", "G_q0"), ("grid", "G_q1"), ("heavy_hex_true", "G_q2")):
            assert (a, met) in lines, f"no analyze line for {a} {met}:\n{p.stdout}"
            nums = [float(x) for x in lines[(a, met)][2:6]]
            assert all(np.isfinite(nums)), nums
            r = ref_exps(truth, a + met)
            assert abs(nums[0] - r["dadl"]) < 1e-3 and abs(nums[1] - r["alpha"]) < 1e-2, (nums, r)
            assert abs(nums[2] - r["beta"]) < 1e-2 and abs(nums[3] - r["ratio"]) < 1e-2, (nums, r)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "ok"


TESTS = [test_1_pathk_gate_for_gate, test_2_grid_edges_and_circuit, test_3a_paper_topologies_unchanged,
         test_3b_regression_grad_measured_qubit, test_4a_known_answer_n2_L1, test_4b_theta_index_analytic,
         test_5_degree_column, test_6a_defaults_protocol, test_6b_resume_dedup,
         test_6c_partial_cell_no_duplicates, test_7_failures_recorded, test_8_analyze]


def main():
    t_all = time.time()
    failed = []
    for t in TESTS:
        t0 = time.time()
        try:
            msg = t()
            print(f"PASS  {t.__name__}  ({time.time() - t0:.1f}s)  {msg or ''}", flush=True)
        except Exception as exc:
            failed.append(t.__name__)
            print(f"FAIL  {t.__name__}  ({time.time() - t0:.1f}s)  {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc(limit=3)
    print(f"\nTotal {time.time() - t_all:.1f}s")
    if failed:
        print(f"{len(failed)} TEST(S) FAILED: {', '.join(failed)}")
        sys.exit(1)
    print("ALL TESTS PASSED")
    sys.exit(0)


if __name__ == "__main__":
    main()
