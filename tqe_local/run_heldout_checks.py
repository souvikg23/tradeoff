"""
run_heldout_checks.py
=====================
Held-out tests and the path-k rerun for the topology paper (Nov 2026).
Noiseless, default.qubit. Every cell uses the main-sweep protocol of
run_fixed_rerun.py: n_runs runs with seeds 0..n_runs-1 (default 20), each run
draws n_samples parameter vectors (default 50) uniformly in [0, 2*pi) from
np.random.default_rng(seed); the per-run variance is averaged over runs with
analysis.bootstrap_ci(n_boot=1000, seed=0). The same seeds are used for every
topology, measured qubit, n and L.

Part "pathk"
    The five path-k topologies of run_f4_pathk.py (path_2, path_3, path_4,
    path_5, path_half), n = 2..nmax (default 10), L = 1..8. The circuit is
    gate-for-gate the one in run_f4_pathk.py: per layer an RY on every qubit
    (parameter index layer*n + q), the CNOT chain (q, q+1) for q = 0..n-2, then
    CNOT(0, k) with k = n//2 (path_half) or int(label), clamped to
    k = max(2, min(k, n-1)); the extra CNOT is applied only if k < n.
    Records G_q0 = Var[d<Z_0>/d theta_0] from the gradient of <Z_0>.
    (run_f4_pathk.py used 30 single gradient samples per cell instead.)

Part "heldout"
    From ONE Jacobian of all <Z_i> per parameter vector (as
    run_reviewer_checks.grad_run), n = 2..nmax_heldout (default 12), L = 1..8:
      heavy_hex_true (ansatze._falcon_subgraph): measured qubits 0, 1, 2
      grid (ansatze._grid_subgraph, 4x4 lattice):  measured qubits 0, 1
    For measured qubit m (only m < n) it records
      G_q{m}    = Var[d<Z_m>/d theta_m]
      Gall_q{m} = mean over parameters k of Var[d<Z_m>/d theta_k]
    theta_m is the layer-0 RY on qubit m (parameter index m). Each row also
    stores measured_qubit and its degree in the entangling graph at that n.
    heavy_hex_true G_q0 / G_q1 reproduce run_reviewer_checks.py exactly.

Usage
-----
  python run_heldout_checks.py --part all             # both parts, resumes
  python run_heldout_checks.py --part pathk --nmax 12
  python run_heldout_checks.py --part heldout --procs 4
  python run_heldout_checks.py --quick                # small preview grid
  python run_heldout_checks.py --analyze              # exponents for every new case
  python run_heldout_checks.py --part all --resume-from /kaggle/input
Rerunning skips finished cells. A cell is finished when all its expected rows
are present for the same (ansatz, metric, measured_qubit, n_qubits, n_layers,
n_runs, n_samples, code_version); only rows with code_version == CODE_VERSION
count. Result files without all of these columns (e.g. the old
outputs_f4/pathk_cells.csv) are skipped with a warning, never merged.
Failed cells are written to failures.csv and printed; they are never silently
dropped. At the start of a run an existing failures.csv is renamed to
failures_prev_<time>.csv; failures carried over from it and from --resume-from
sources are listed in the report (resolved if the cell is now finished). The
exit code is 1 if any cell failed in this run or a carried failure is unresolved.
"""

import argparse
import ast
import glob
import multiprocessing as mp
import os
import sys
import time
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per process

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# Only known deprecation noise is hidden; e.g. numpy's ComplexWarning stays visible.
for _c in (DeprecationWarning, PendingDeprecationWarning, FutureWarning):
    warnings.filterwarnings("ignore", category=_c)

import numpy as np
import pandas as pd

N_RUNS = 20
N_SAMPLES = 50
LAYERS = range(1, 9)
PATHK_LABELS = ["2", "3", "4", "5", "half"]
PATHK_TOPOS = [f"path_{k}" for k in PATHK_LABELS]
HELDOUT_QUBITS = {"heavy_hex_true": (0, 1, 2), "grid": (0, 1)}

PATHK_FILE = "pathk_cells.csv"
HELDOUT_FILE = "heldout_cells.csv"
FAIL_FILE = "failures.csv"
CODE_VERSION = "heldout-v1"   # bump when the computation changes; stale rows are then not reused
KEYS = ["ansatz", "metric", "measured_qubit", "n_qubits", "n_layers", "n_runs", "n_samples", "code_version"]
FAIL_COLS = ["part", "task", "error", "code_version", "origin"]
INT_KEYS = ["measured_qubit", "n_qubits", "n_layers", "n_runs", "n_samples"]


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------
def pathk_k(label, n):
    """k for path_{label} at n qubits, exactly as run_f4_pathk.run_one_cell."""
    k = n // 2 if label == "half" else int(label)
    return max(2, min(k, n - 1))


def pathk_gates(label, n):
    """Entangling CNOTs of one path-k layer, in application order."""
    k = pathk_k(label, n)
    gates = [(q, q + 1) for q in range(n - 1)]
    if k < n:
        gates.append((0, k))
    return gates


def pathk_ansatz(label):
    """Path-k circuit body of run_f4_pathk.py: per layer RY(params[idx]) on
    q = 0..n-1 (idx = layer*n + q), then the gates of pathk_gates(label, n)."""
    def ansatz(params, n_qubits, n_layers):
        import pennylane as qml
        gates = pathk_gates(label, n_qubits)
        idx = 0
        for _ in range(n_layers):
            for q in range(n_qubits):
                qml.RY(params[idx], wires=q)
                idx += 1
            for c, t in gates:
                qml.CNOT(wires=[c, t])
    ansatz.__name__ = f"ansatz_path_{label}"
    return ansatz


def circuit_fn(topo):
    """Callable (params, n, L) that queues the circuit of `topo`."""
    if topo in PATHK_TOPOS:
        return pathk_ansatz(topo[len("path_"):])
    from ansatze import ANSATZE
    return ANSATZE[topo]


def edges(topo, n):
    """Undirected two-qubit gate pairs of one layer (used for degrees)."""
    from ansatze import _falcon_subgraph, _grid_subgraph
    if topo in PATHK_TOPOS:
        return pathk_gates(topo[len("path_"):], n)
    if topo == "heavy_hex_true":
        return _falcon_subgraph(n)
    if topo == "grid":
        return _grid_subgraph(n)
    raise ValueError(topo)


def degree(topo, n, m):
    """Number of distinct graph neighbours of qubit m at n qubits."""
    nb = {b for a, b in edges(topo, n) if a == m} | {a for a, b in edges(topo, n) if b == m}
    return len(nb)


# ---------------------------------------------------------------------------
# One run: n_samples parameter vectors from one seed
# ---------------------------------------------------------------------------
def grad_run(topo, n, L, n_samples, seed, qubits, all_z):
    """Per-run gradient variances for the measured qubits `qubits`.

    all_z=True : one Jacobian of all <Z_0..Z_{n-1}> per parameter vector
                 (identical to run_reviewer_checks.grad_run).
    all_z=False: Jacobian of [<Z_m> for m in qubits] only (cheaper; used for
                 path-k, where qubits == (0,)).
    Returns {"G_q{m}": Var_s[J[s, m, m]], "Gall_q{m}": mean_k Var_s[J[s, m, k]]}
    for every m in qubits with m < n. Raises if any Jacobian entry is not finite.
    """
    import pennylane as qml
    from pennylane import numpy as pnp
    from pennylane.exceptions import PennyLaneDeprecationWarning
    warnings.filterwarnings("ignore", category=PennyLaneDeprecationWarning)

    ansatz = circuit_fn(topo)
    obs = list(range(n)) if all_z else [m for m in qubits if m < n]
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="autograd")
    def circ(p):
        ansatz(p, n, L)
        return [qml.expval(qml.PauliZ(q)) for q in obs]

    jac = qml.jacobian(lambda p: pnp.stack(circ(p)))
    rng = np.random.default_rng(seed)
    n_p = n * L
    Jm = np.empty((n_samples, len(obs), n_p))
    for s in range(n_samples):
        p = pnp.array(rng.uniform(0, 2 * np.pi, n_p), requires_grad=True)
        Jm[s] = np.array(jac(p), dtype=float).reshape(len(obs), n_p)
    if not np.all(np.isfinite(Jm)):
        raise FloatingPointError(f"non-finite Jacobian entries ({topo}, n={n}, L={L}, seed={seed})")
    out = {}
    for m in qubits:
        if m >= n:
            continue
        v = Jm[:, obs.index(m), :].var(axis=0)
        out[f"G_q{m}"] = float(v[m])
        out[f"Gall_q{m}"] = float(v.mean())
    return out


def expected_metrics(part, topo, n):
    """Metrics a finished cell must contain (used for resume)."""
    if part == "pathk":
        return {"G_q0"}
    return {f"{p}_q{m}" for m in HELDOUT_QUBITS[topo] if m < n for p in ("G", "Gall")}


def cell_task(task):
    """One (part, topo, n, L, n_runs, n_samples) cell over seeds 0..n_runs-1."""
    part, topo, n, L, n_runs, n_samples = task
    from analysis import bootstrap_ci
    t0 = time.time()
    try:
        qubits = (0,) if part == "pathk" else HELDOUT_QUBITS[topo]
        per = {}
        for r in range(n_runs):
            res = grad_run(topo, n, L, n_samples, seed=r, qubits=qubits, all_z=(part == "heldout"))
            for k, v in res.items():
                per.setdefault(k, []).append(v)
        if part == "pathk":
            per = {"G_q0": per["G_q0"]}
        rows = []
        for metric, vals in per.items():
            arr = np.asarray(vals, float)
            mean, lo, hi = bootstrap_ci(arr, n_boot=1000, seed=0)
            m = int(metric.split("_q")[1])
            rows.append({"ansatz": topo, "part": part,
                         "k_value": pathk_k(topo[len("path_"):], n) if part == "pathk" else "",
                         "n_qubits": n, "n_layers": L, "metric": metric,
                         "measured_qubit": m, "degree": degree(topo, n, m),
                         "mean": mean, "lo": lo, "hi": hi,
                         "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                         "n_runs": n_runs, "n_samples": n_samples, "seeds": f"0-{n_runs - 1}",
                         "code_version": CODE_VERSION, "seconds": round(time.time() - t0, 1)})
        return task, rows, None
    except Exception as exc:  # reported in failures.csv, never dropped silently
        return task, None, repr(exc)


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------
def _sources(out, name, extra):
    paths = [os.path.join(out, name)]
    for src in extra or []:
        paths += glob.glob(os.path.join(src, "**", name), recursive=True) if os.path.isdir(src) else [src]
    seen, keep = set(), []
    for p in paths:
        if os.path.exists(p) and os.path.basename(p) == name and os.path.realpath(p) not in seen:
            seen.add(os.path.realpath(p))
            keep.append(p)
    return keep


def _valid_rows(path):
    """Rows of a result file usable for resume, or None if the file is not in this
    script's format. Requires every KEYS column; keeps only rows of CODE_VERSION
    with no missing key; casts the integer keys to int."""
    d = pd.read_csv(path)
    missing = [k for k in KEYS if k not in d.columns]
    if missing:
        print(f"WARNING: skipping {path}: not a {CODE_VERSION} result file (missing columns {missing})",
              flush=True)
        return None
    ok = (d.code_version == CODE_VERSION) & d[KEYS].notna().all(axis=1)
    if (~ok).any():
        print(f"WARNING: {path}: ignoring {int((~ok).sum())} rows (other code_version or missing keys)",
              flush=True)
    d = d[ok].copy()
    d[INT_KEYS] = d[INT_KEYS].astype(int)
    return d


def _merge_previous(out, extra):
    """Copy valid rows from --resume-from into the working files (dedup on KEYS).
    A working file in `out` with skipped rows (or not in this format) is first
    kept as <file>.stale, so nothing is deleted."""
    import shutil
    for name in (PATHK_FILE, HELDOUT_FILE):
        frames = []
        for p in _sources(out, name, extra):
            d = _valid_rows(p)
            local = os.path.dirname(os.path.abspath(p)) == os.path.abspath(out)
            if local and (d is None or len(d) < len(pd.read_csv(p))):
                shutil.copyfile(p, p + ".stale")
                print(f"WARNING: kept a copy of {p} as {p}.stale", flush=True)
                if d is None:
                    os.remove(p)
            if d is not None:
                frames.append(d)
        if frames:
            d = pd.concat(frames, ignore_index=True).drop_duplicates(subset=KEYS, keep="first")
            d.to_csv(os.path.join(out, name), index=False)


def _done_cells(path):
    """{(ansatz, n, L, n_runs, n_samples): set of metrics} of CODE_VERSION rows on disk."""
    if not os.path.exists(path):
        return {}
    d = _valid_rows(path)
    done = {}
    for a, n, L, r, s, met in zip(d.ansatz, d.n_qubits, d.n_layers, d.n_runs, d.n_samples, d.metric):
        done.setdefault((a, n, L, r, s), set()).add(met)
    return done


def _carried_failures(out, extra):
    """Failure rows of CODE_VERSION from the previous failures.csv in `out` (renamed
    to failures_prev_<time>.csv here, so this run starts a clean file) and from
    --resume-from sources."""
    ff = os.path.join(out, FAIL_FILE)
    paths = [p for p in _sources(out, FAIL_FILE, extra) if os.path.realpath(p) != os.path.realpath(ff)]
    if os.path.exists(ff):
        prev = os.path.join(out, f"failures_prev_{time.strftime('%Y%m%d-%H%M%S')}.csv")
        os.replace(ff, prev)
        paths.append(prev)
    rows = []
    for p in paths:
        d = pd.read_csv(p)
        if "code_version" not in d.columns:
            print(f"WARNING: skipping {p}: no code_version column", flush=True)
            continue
        for r in d[d.code_version == CODE_VERSION].to_dict("records"):
            r["origin"] = p
            rows.append(r)
    return rows


def build_tasks(args):
    runs, samples = (3, 10) if args.quick else (args.runs, args.samples)
    Ls = [1, 4, 8] if args.quick else LAYERS
    tasks = []
    if args.part in ("pathk", "all"):
        ns = range(2, (6 if args.quick else args.nmax) + 1)
        tasks += [("pathk", t, n, L, runs, samples) for t in PATHK_TOPOS for n in ns for L in Ls]
    if args.part in ("heldout", "all"):
        ns = range(2, (6 if args.quick else args.nmax_heldout) + 1)
        tasks += [("heldout", t, n, L, runs, samples) for t in HELDOUT_QUBITS for n in ns for L in Ls]
    return tasks


def _file(out, part):
    return os.path.join(out, PATHK_FILE if part == "pathk" else HELDOUT_FILE)


def run(args):
    out = args.out
    os.makedirs(out, exist_ok=True)
    carried = _carried_failures(out, args.resume_from)
    _merge_previous(out, args.resume_from)
    tasks = build_tasks(args)
    done = {p: _done_cells(_file(out, p)) for p in ("pathk", "heldout")}
    tasks = [t for t in tasks
             if not expected_metrics(t[0], t[1], t[2]) <= done[t[0]].get((t[1], t[2], t[3], t[4], t[5]), set())]
    # cheapest first; statevector cost ~ 2^n * L, the all-Z Jacobian adds a factor n
    tasks.sort(key=lambda t: 2 ** t[2] * t[3] * (t[2] if t[0] == "heldout" else 1))
    n_pk = sum(t[0] == "pathk" for t in tasks)
    print(f"path-k cells to do: {n_pk}, held-out cells to do: {len(tasks) - n_pk}, "
          f"{args.procs} processes", flush=True)
    fails, t0 = [], time.time()
    ff = os.path.join(out, FAIL_FILE)
    with mp.Pool(args.procs) if tasks else _NoPool() as pool:
        for i, (task, rows, err) in enumerate(pool.imap_unordered(cell_task, tasks, chunksize=1), 1):
            if err is not None:
                fails.append({"part": task[0], "task": str(task), "error": err,
                              "code_version": CODE_VERSION, "origin": "this run"})
                pd.DataFrame([fails[-1]], columns=FAIL_COLS).to_csv(ff, mode="a", header=not os.path.exists(ff), index=False)
            else:
                have = done[task[0]].get((task[1], task[2], task[3], task[4], task[5]), set())
                _append_rows(_file(out, task[0]), [r for r in rows if r["metric"] not in have])
            el = time.time() - t0
            if i % 10 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] {el/60:.1f} min elapsed, eta {el/i*(len(tasks)-i)/60:.1f} min",
                      flush=True)
            if args.max_hours and el > args.max_hours * 3600:
                print("Time budget reached; results so far are saved. Rerun to continue.", flush=True)
                pool.terminate()
                break
    if not tasks:
        print("Nothing to do.")
    done = {p: _done_cells(_file(out, p)) for p in ("pathk", "heldout")}
    unresolved = []
    if carried:
        print(f"\n{len(carried)} failure(s) carried over from earlier runs:")
        for f in carried:
            ok = False
            try:
                part, topo, n, L, r, smp = ast.literal_eval(f["task"])
                ok = expected_metrics(part, topo, n) <= done[part].get((topo, n, L, r, smp), set())
            except (ValueError, SyntaxError, TypeError, KeyError):
                pass  # unparseable task: counted as unresolved below
            print(f"   {'resolved  ' if ok else 'UNRESOLVED'} {f['task']}  ({f['origin']})")
            if not ok:
                unresolved.append(f)
        if unresolved:  # keep them in the current failures.csv so the next run sees them
            pd.DataFrame(unresolved).reindex(columns=FAIL_COLS).to_csv(ff, mode="a", header=not os.path.exists(ff), index=False)
    if fails:
        print(f"\n{len(fails)} FAILED cells in this run (see {FAIL_FILE}); rerun to retry:")
        for f in fails:
            print("  ", f)
    if fails or unresolved:
        return 1
    print("\nAll cells in this batch finished.", flush=True)
    return 0


def _append_rows(path, rows):
    """Append rows, then rewrite the file deduplicated on KEYS (keep first), so a
    partial cell that is recomputed never leaves duplicate key rows on disk."""
    if not rows:
        return
    new = pd.DataFrame(rows)
    d = pd.concat([pd.read_csv(path), new], ignore_index=True) if os.path.exists(path) else new
    d.drop_duplicates(subset=KEYS, keep="first").to_csv(path, index=False)


class _NoPool:
    """Stand-in for mp.Pool when there is nothing to run."""
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap_unordered(self, fn, tasks, chunksize=1):
        return iter(())


# ---------------------------------------------------------------------------
# Analysis (same fits as numbers/compute_numbers.py::exps)
# ---------------------------------------------------------------------------
def _slope(x, y):
    from scipy import stats
    r = stats.linregress(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)))
    return r.slope, r.rvalue ** 2


def exps(g, nrange=range(3, 11), nb=8):
    """compute_numbers.exps for one case; g maps (n, L) -> mean G.
    alpha(L): log-log slope over n in nrange; dadl: slope of alpha(L) over L=2..8;
    beta: log-log slope over L=2..8 at n=nb; ratio = |alpha(L=8) / beta|."""
    from scipy import stats
    al = [_slope(list(nrange), [g[(n, L)] for n in nrange])[0] for L in range(1, 9)]
    a8, ra = _slope(list(nrange), [g[(n, 8)] for n in nrange])
    b8, rb = _slope(list(range(2, 9)), [g[(nb, L)] for L in range(2, 9)])
    r = stats.linregress(range(2, 9), al[1:])
    return dict(alpha=a8, alpha_r2=ra, beta=b8, beta_r2=rb, ratio=abs(a8 / b8),
                dadl=r.slope, dadl_r2=r.rvalue ** 2, alpha_L=al)


def analyze(out, quick=False, runs=N_RUNS, samples=N_SAMPLES):
    import json
    frames = [pd.read_csv(p) for p in (os.path.join(out, PATHK_FILE), os.path.join(out, HELDOUT_FILE))
              if os.path.exists(p)]
    if not frames:
        print(f"No results in {out}")
        return
    d = pd.concat(frames, ignore_index=True)
    if "code_version" in d.columns:
        d = d[d.code_version == CODE_VERSION]
    if not quick:
        d = d[(d.n_runs == runs) & (d.n_samples == samples)]
    keys = [k for k in KEYS if k in d.columns]
    nd = int(d.duplicated(subset=keys, keep="first").sum())
    if nd:
        print(f"WARNING: dropped {nd} duplicate rows (same {keys}); kept the first of each", flush=True)
        d = d.drop_duplicates(subset=keys, keep="first")
    print(f"=== Width/depth exponents (alpha fit n=3..10, dadl over L=2..8, beta at n=8) ===")
    print(f"{'case':>24} {'d(alpha)/dL':>11} {'alpha(L=8)':>10} {'beta(n=8)':>9} {'ratio':>6}  alpha(L=1..8)")
    for (a, met), s in d.groupby(["ansatz", "metric"], sort=True):
        g = {(int(n), int(L)): v for n, L, v in zip(s.n_qubits, s.n_layers, s["mean"])}
        try:
            e = exps(g)
            print(f"{a + ' ' + met:>24} {e['dadl']:11.3f} {e['alpha']:10.2f} {e['beta']:9.2f} "
                  f"{e['ratio']:6.2f}  [{', '.join(f'{x:.2f}' for x in e['alpha_L'])}]")
        except KeyError as exc:
            print(f"{a + ' ' + met:>24}: sweep incomplete, missing cell {exc}")
    pj = os.path.join(os.path.dirname(HERE), "numbers", "prereg_predictions.json")
    if os.path.exists(pj):
        pre = json.load(open(pj))["cases"]
        print("\nPre-registered d(alpha)/dL (numbers/prereg_predictions.json):")
        for k, c in pre.items():
            print(f"  {k:8s} cone {c['pred_rate_cone']:.3f}  partner {c['pred_rate_partner']:.3f}  "
                  f"ratio(cone) {c['pred_ratio_cone']:.2f}  regime {c['pred_regime_cone']}")
        print("  (hh_q2 = heavy_hex_true G_q2, grid_q0 / grid_q1 = grid G_q0 / G_q1)")


if __name__ == "__main__":
    mp.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["pathk", "heldout", "all"], default="all")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs_heldout"))
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--nmax", type=int, default=10, help="largest n for the path-k part (up to 12)")
    ap.add_argument("--nmax-heldout", type=int, default=12, help="largest n for the held-out part")
    ap.add_argument("--runs", type=int, default=N_RUNS, help="runs per cell; seeds 0..runs-1")
    ap.add_argument("--samples", type=int, default=N_SAMPLES, help="parameter vectors per run")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--resume-from", nargs="*", default=[])
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.quick and a.out.endswith("outputs_heldout"):
        a.out += "_quick"
    if a.analyze:
        analyze(a.out, a.quick, a.runs, a.samples)
    else:
        sys.exit(run(a))
