"""
run_direction_checks.py
=======================
CNOT-direction test for the topology paper (Dec 2026). Predictions and the pass rule
were fixed before any simulation of these circuits: numbers/prereg_direction.json
(sha256 in numbers/prereg_direction.sha256).

Cells (noiseless, n = 2..12, L = 1..8, 20 runs x 50 samples, seeds 0..19):
  linear                 measured qubit 0   (baseline, re-run here)
  linear_in0             measured qubit 0
  heavy_hex_true_rev01   measured qubits 0 and 1
  grid_in0               measured qubit 0
  grid_out1              measured qubit 1
The heavy-hex and grid baselines are the heldout-v1 runs in outputs_heldout/, which use
the same gradient code (run_heldout_checks.grad_run) and seeds.

Metrics per measured qubit m: G_q{m} = Var[dC/d theta_{1,m}], Gall_q{m} = mean over all
parameters of Var[dC/d theta], with C = <Z_m>.

Usage
-----
  python run_direction_checks.py                 # full run, resumes from --out
  python run_direction_checks.py --quick         # smoke test (n <= 5, L in {1, 4, 8}, 3 x 10)
  python run_direction_checks.py --analyze       # exponents per case
  options: --out DIR --procs N --max-hours H --resume-from DIR [DIR ...]
Exit code 1 if any cell failed (failures are written to failures.csv, never dropped).
"""
import argparse
import glob
import multiprocessing as mp
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd

from run_heldout_checks import grad_run, exps  # same gradient code and fits as the held-out run

N_RUNS, N_SAMPLES = 20, 50
LAYERS = range(1, 9)
CASES = {"linear": (0,), "linear_in0": (0,), "heavy_hex_true_rev01": (0, 1), "grid_in0": (0,), "grid_out1": (1,)}
OUT_FILE, FAIL_FILE = "direction_cells.csv", "failures.csv"
CODE_VERSION = "direction-v1"
KEYS = ["ansatz", "metric", "measured_qubit", "n_qubits", "n_layers", "n_runs", "n_samples", "code_version"]


def expected(topo, n):
    return {f"{p}_q{m}" for m in CASES[topo] if m < n for p in ("G", "Gall")}


def cell_task(task):
    topo, n, L, n_runs, n_samples = task
    from analysis import bootstrap_ci
    t0 = time.time()
    try:
        per = {}
        for r in range(n_runs):
            for k, v in grad_run(topo, n, L, n_samples, seed=r, qubits=CASES[topo], all_z=False).items():
                per.setdefault(k, []).append(v)
        rows = []
        for metric, vals in per.items():
            arr = np.asarray(vals, float)
            mean, lo, hi = bootstrap_ci(arr, n_boot=1000, seed=0)
            rows.append({"ansatz": topo, "n_qubits": n, "n_layers": L, "metric": metric,
                         "measured_qubit": int(metric.split("_q")[1]), "mean": mean, "lo": lo, "hi": hi,
                         "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                         "n_runs": n_runs, "n_samples": n_samples, "seeds": f"0-{n_runs - 1}",
                         "code_version": CODE_VERSION, "seconds": round(time.time() - t0, 1)})
        return task, rows, None
    except Exception as exc:
        return task, None, repr(exc)


def load(paths):
    frames = []
    for p in paths:
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        if any(k not in d.columns for k in KEYS):
            print(f"WARNING: skipping {p}: not a {CODE_VERSION} file", flush=True)
            continue
        frames.append(d[d.code_version == CODE_VERSION])
    if not frames:
        return pd.DataFrame(columns=KEYS)
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=KEYS, keep="first")


def append(path, rows):
    new = pd.DataFrame(rows)
    d = pd.concat([pd.read_csv(path), new], ignore_index=True) if os.path.exists(path) else new
    d.drop_duplicates(subset=KEYS, keep="first").to_csv(path, index=False)


def run(args):
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, OUT_FILE)
    extra = [p for src in args.resume_from for p in glob.glob(os.path.join(src, "**", OUT_FILE), recursive=True)]
    d = load([path] + extra)
    if len(d):
        d.to_csv(path, index=False)
    runs, samples = (3, 10) if args.quick else (N_RUNS, N_SAMPLES)
    ns = range(2, 6) if args.quick else range(2, args.nmax + 1)
    Ls = [1, 4, 8] if args.quick else LAYERS
    done = {}
    for a, n, L, r, s, m in zip(d.ansatz, d.n_qubits, d.n_layers, d.n_runs, d.n_samples, d.metric):
        done.setdefault((a, int(n), int(L), int(r), int(s)), set()).add(m)
    tasks = [(t, n, L, runs, samples) for t in CASES for n in ns for L in Ls
             if not expected(t, n) <= done.get((t, n, L, runs, samples), set())]
    tasks.sort(key=lambda t: 2 ** t[1] * t[2] * len(CASES[t[0]]))
    print(f"cells to do: {len(tasks)}, {args.procs} processes", flush=True)
    fails, t0, ff = [], time.time(), os.path.join(args.out, FAIL_FILE)
    if tasks:
        with mp.Pool(args.procs) as pool:
            for i, (task, rows, err) in enumerate(pool.imap_unordered(cell_task, tasks, chunksize=1), 1):
                if err is not None:
                    fails.append({"task": str(task), "error": err, "code_version": CODE_VERSION})
                    pd.DataFrame([fails[-1]]).to_csv(ff, mode="a", header=not os.path.exists(ff), index=False)
                else:
                    append(path, rows)
                el = time.time() - t0
                if i % 10 == 0 or i == len(tasks):
                    print(f"[{i}/{len(tasks)}] {el / 60:.1f} min elapsed, eta {el / i * (len(tasks) - i) / 60:.1f} min", flush=True)
                if args.max_hours and el > args.max_hours * 3600:
                    print("Time budget reached; results so far are saved. Rerun to continue.", flush=True)
                    pool.terminate()
                    break
    if fails:
        print(f"\n{len(fails)} FAILED cells (see {FAIL_FILE}); rerun to retry")
        return 1
    print("\nAll cells in this batch finished." if tasks else "Nothing to do.", flush=True)
    return 0


def analyze(out):
    d = load([os.path.join(out, OUT_FILE)])
    if not len(d):
        print(f"No results in {out}")
        return
    print("=== exponents, reference window (alpha over n=3..10, dadl over L=2..8) ===")
    for (a, met), s in d.groupby(["ansatz", "metric"], sort=True):
        g = {(int(n), int(L)): v for n, L, v in zip(s.n_qubits, s.n_layers, s["mean"])}
        try:
            e = exps(g)
            print(f"{a + ' ' + met:>30} dadl {e['dadl']:7.3f}  alpha {e['alpha']:6.2f}  beta {e['beta']:6.2f}  ratio {e['ratio']:5.2f}")
        except KeyError as exc:
            print(f"{a + ' ' + met:>30}: sweep incomplete, missing cell {exc}")


if __name__ == "__main__":
    mp.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "outputs_direction"))
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--nmax", type=int, default=12)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--resume-from", nargs="*", default=[])
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.quick and a.out.endswith("outputs_direction"):
        a.out += "_quick"
    sys.exit(analyze(a.out) if a.analyze else run(a))
