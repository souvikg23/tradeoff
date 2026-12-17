"""Tests for the CNOT-direction test (run_direction_checks.py and ansatze.ORIENTED).
Run: python test_direction_checks.py   (prints ALL TESTS PASSED, exit code 0)."""
import hashlib
import os
import shutil
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd

import ansatze as A
import run_direction_checks as RD
from run_heldout_checks import grad_run

RESULTS = []


def test(fn):
    t0 = time.time()
    try:
        msg = fn() or "ok"
        RESULTS.append((True, fn.__name__, time.time() - t0, msg))
    except Exception:
        RESULTS.append((False, fn.__name__, time.time() - t0, traceback.format_exc(limit=3)))
    return fn


@test
def test_1_orientation_only_on_measured_qubit():
    for name, (base, m, mode) in A.ORIENTED.items():
        for n in range(2, 13):
            be, fe = A.base_edges(base, n), A.oriented_edges(name, n)
            assert len(be) == len(fe)
            for (a, b), (c, t) in zip(be, fe):
                assert {a, b} == {c, t}, "same pair, same position"
                if m in (a, b):
                    assert (t == m) if mode == "in" else (c == m)
                else:
                    assert (a, b) == (c, t), "gates away from m unchanged"
    assert A.TOPOLOGIES == ["linear", "ring", "brick", "all_to_all", "star", "heavy_hex", "heavy_hex_true"]
    return f"{len(A.ORIENTED)} oriented topologies, n=2..12"


@test
def test_2_circuit_gates_match_edges():
    import pennylane as qml
    for name in A.ORIENTED:
        n, L = 6, 2
        tape = qml.tape.make_qscript(lambda p: A.ANSATZE[name](p, n, L))(np.zeros(n * L))
        cn = [tuple(op.wires) for op in tape.operations if op.name == "CNOT"]
        assert cn == A.oriented_edges(name, n) * L, name
    return "CNOT lists equal oriented_edges per layer"


@test
def test_3_known_answers_n2_L1():
    # linear: <Z0> = cos a  -> Var(sin a) = 1/2 ; linear_in0 (CNOT(1,0)): <Z0> = cos a cos b -> 1/4
    # heavy_hex_true_rev01 at n=2 is CNOT(1,0): q0 -> 1/4, q1 (control) -> <Z1> = cos b -> 1/2
    N = 4000
    g = lambda t, q: grad_run(t, 2, 1, N, seed=0, qubits=q, all_z=False)
    vals = {"linear q0": (g("linear", (0,))["G_q0"], 0.5), "linear_in0 q0": (g("linear_in0", (0,))["G_q0"], 0.25)}
    hh = g("heavy_hex_true_rev01", (0, 1))
    vals["hh_rev01 q0"] = (hh["G_q0"], 0.25); vals["hh_rev01 q1"] = (hh["G_q1"], 0.5)
    for k, (v, exact) in vals.items():
        assert abs(v - exact) < 0.03, (k, v, exact)
    return ", ".join(f"{k} {v:.3f} (exact {e})" for k, (v, e) in vals.items())


@test
def test_4_grid_baseline_matches_heldout_run():
    p = os.path.join(HERE, "outputs_heldout", "heldout_cells.csv")
    if not os.path.exists(p):
        return "SKIPPED (no outputs_heldout)"
    d = pd.read_csv(p)
    ref = d[(d.ansatz == "grid") & (d.metric == "G_q0") & (d.n_qubits == 3) & (d.n_layers == 2)]["mean"].iloc[0]
    from analysis import bootstrap_ci
    m, _, _ = bootstrap_ci(np.array([grad_run("grid", 3, 2, 50, seed=r, qubits=(0,), all_z=False)["G_q0"] for r in range(20)]), n_boot=1000, seed=0)
    assert abs(m - ref) < 1e-12, (m, ref)
    return f"grid n=3 L=2 G_q0 {m:.6f} equals heldout-v1 value"


@test
def test_5_resume_and_no_duplicates():
    tmp = tempfile.mkdtemp()
    try:
        class Args: pass
        a = Args(); a.out = tmp; a.procs = 2; a.nmax = 3; a.quick = True; a.max_hours = 0; a.resume_from = []
        assert RD.run(a) == 0
        d1 = pd.read_csv(os.path.join(tmp, RD.OUT_FILE))
        assert RD.run(a) == 0
        d2 = pd.read_csv(os.path.join(tmp, RD.OUT_FILE))
        assert len(d1) == len(d2) and not d2.duplicated(subset=RD.KEYS).any()
        exp = sum(len(RD.expected(t, n)) for t in RD.CASES for n in range(2, 6)) * 3
        assert len(d2) == exp, (len(d2), exp)
        return f"{len(d2)} rows, second run did nothing"
    finally:
        shutil.rmtree(tmp)


@test
def test_6_failures_are_reported():
    task, rows, err = RD.cell_task(("no_such_topology", 2, 1, 1, 2))
    assert rows is None and err is not None
    return "error returned, not swallowed"


@test
def test_7_prereg_file_unchanged():
    nd = os.path.join(HERE, "numbers")
    h = hashlib.sha256(open(os.path.join(nd, "prereg_direction.json"), "rb").read()).hexdigest()
    assert h == open(os.path.join(nd, "prereg_direction.sha256")).read().split()[0]
    return h[:12] + "..."


if __name__ == "__main__":
    t0 = time.time()
    for ok, name, sec, msg in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({sec:.1f}s)  {msg}")
    print(f"\nTotal {time.time() - t0 + sum(r[2] for r in RESULTS):.1f}s")
    if all(r[0] for r in RESULTS):
        print("ALL TESTS PASSED")
        sys.exit(0)
    print("SOME TESTS FAILED")
    sys.exit(1)
