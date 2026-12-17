# CHANGES (coder, held-out tests + path-k rerun, Nov 2026)

| File | Change | Reason |
|---|---|---|
| `code/ansatze.py` | Added `_grid_subgraph(n, side=4)` (same algorithm as `numbers/prereg_predictions.py::grid_subgraph`; verified equal for n=1..16), a `grid` branch in `_entangle`, and `ANSATZE["grid"]` / `ANSATZE_WITH_DATA["grid"]` registered after the existing dicts. `TOPOLOGIES` and all existing entries untouched. Docstring updated. | Brief: new held-out topology. Kept out of `TOPOLOGIES` so `test_fixes.py` and other loops over the paper topologies behave exactly as before (`test_fixes.py` still passes). |
| `code/run_heldout_checks.py` | New runner. Part `pathk`: path_2/3/4/5/half, n=2..`--nmax` (default 10), L=1..8, 20 runs (seeds 0..19) x 50 samples, bootstrap over runs; G_q0 from the Jacobian of `<Z_0>`. Part `heldout`: heavy_hex_true (qubits 0,1,2) and grid (qubits 0,1), n=2..12, L=1..8, one Jacobian of all `<Z_i>` per parameter vector, G_q{m} and Gall_q{m}, with measured_qubit and degree per row. Resume, `--resume-from`, failures.csv, `--max-hours`, `--quick`, `--analyze`. | Brief. Path-k was previously 30 single samples per cell; now main-sweep protocol. |
| `code/test_heldout_checks.py` | Empty placeholder. | Tester fills it; the notebook runs it before the sweep. Regenerate the notebook after it is filled. |
| `code/kaggle/make_heldout_notebook.py` | New generator (style of `make_notebook.py`); `--smoke` writes `heldout_checks_SMOKE.ipynb`. | Brief criterion 7. |
| `code/kaggle/heldout_checks.ipynb` | Generated notebook: pip-installs `pennylane==0.44.*`, writes the 4 code files, runs tests (asserts pass), runs `--part all` with `--resume-from /kaggle/input` on all CPUs, prints summary + `--analyze`, zips outputs to `/kaggle/working/heldout_outputs.zip`. | Brief criterion 7. |

Not changed: any existing script, `numbers/prereg_predictions.json` (sha256 still matches `prereg_predictions.sha256`).

## Fix loop 1 (independent reviewer)

| File | Change | Reason |
|---|---|---|
| `code/run_heldout_checks.py` | Resume merge only accepts result files with every key column (`ansatz, metric, measured_qubit, n_qubits, n_layers, n_runs, n_samples, code_version`); other files are skipped with a printed warning. Rows with another `code_version` or a missing key are dropped (with a warning) before the integer cast. A non-conforming working file in `--out` is kept as `<file>.stale`. | The old `outputs_f4/pathk_cells.csv` has the same file name but different columns. NaN keys used to crash `.astype(int)`. |
| `code/run_heldout_checks.py` | New `code_version` column (`CODE_VERSION = "heldout-v1"`) on every row and failure row, included in `KEYS` and in resume matching. `analyze` also filters on it. | Stale rows with matching keys must not be reused. |
| `code/run_heldout_checks.py` | Thread env vars are assigned, not `setdefault`. The warnings filter now covers only Deprecation/PendingDeprecation/Future/PennyLaneDeprecation warnings. At start, `failures.csv` is renamed to `failures_prev_<time>.csv`. Failures from it and from `--resume-from` sources are reported as resolved or UNRESOLVED, and unresolved ones are re-written to `failures.csv`. Exit code is 1 on any failure in this run or any unresolved carried failure. | Reviewer minor items. |
| `code/kaggle/make_heldout_notebook.py` | Pins numpy 2.5.3, scipy 1.18.1 and pandas 3.0.5 (the versions installed here) next to `pennylane==0.44.*`. Asserts the return code of tests, the runner and analyze. Runtime note now says an estimated 8-9 CPU-hours (about 2.5-3.5 h wall on 4 vCPUs). The notebook is not regenerated yet; the PM does that. | Reviewer item 4. |

## Fix loop 2 (tester test 6c)

| File | Change | Reason |
|---|---|---|
| `code/run_heldout_checks.py` | A recomputed cell appends only the metrics missing on disk. `_append_rows` rewrites the file deduplicated on `KEYS` (keep first) after every append. `--analyze` deduplicates on `KEYS` and warns if it had to. | A partial cell rerun left duplicate key rows on disk. |
| `numbers/prereg_predictions.py` | The fitting and writing code moved into `main()` under `if __name__ == '__main__'`. The script refuses to overwrite an existing `prereg_predictions.json` without `--force`. `grid_subgraph` can now be imported without side effects. The JSON was not regenerated (sha256 still OK). | Protects the pre-registration. Importing the module used to rewrite the JSON. |
