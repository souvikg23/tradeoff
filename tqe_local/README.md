# tqe_local: code and data for the topology trade-off paper

Code, data and number pipeline for "Entanglement Topology Controls the
Depth-Width Trade-off in Variational Quantum Circuits" (S. Ghosh).
Tested with Python 3.12 and PennyLane 0.44.1.

## Layout

| Path | Contents |
|---|---|
| `ansatze.py`, `metrics.py`, `noise.py`, `sweeps.py` | Circuit topologies (incl. `heavy_hex_true`, the IBM Falcon-27 subgraphs, and the legacy `heavy_hex`, called "chord-chain" in the paper), metrics and noise channels (applied after every layer) |
| `run_fixed_rerun.py`, `kaggle/` | Main noiseless and noisy sweeps (run on Kaggle) |
| `data/cells_noiseless.csv`, `data/cells_noisy.csv` | Outputs of the main sweeps used in the paper |
| `run_f4_pathk.py`, `run_gap23.py`, `run_gap4_vqe.py`, `run_hh_true_extras.py` | Path-k topologies, richer rotations / larger n, VQE on the chain Ising model, IBM heavy-hex extras |
| `run_reviewer_checks.py`, `test_reviewer_checks.py` | VQE with Ising couplings on the heavy-hex edges; heavy-hex measured on qubit 1 (degree 3) |
| `outputs_*/` | Results of the scripts above |
| `numbers/compute_numbers.py` | Recomputes every number quoted in the paper and writes `numbers/numbers.json` |
| `numbers/make_figs.py` | Redraws the paper figures (to `figures/`, or to `$FIG_DIR`) |

## Reproduce the numbers and figures

```bash
pip install "pennylane==0.44.*" numpy scipy pandas matplotlib
python numbers/compute_numbers.py
python numbers/make_figs.py
```

Neither script runs a simulation; both read the CSV files above.

## Reviewer checks

```bash
python test_reviewer_checks.py          # tests; must print ALL TESTS PASSED
python run_reviewer_checks.py --analyze --out outputs_reviewer_checks
```

The full runs took about 1.5 to 3 hours on 4 Kaggle CPUs. Finished rows are
skipped on rerun. Note: the resume key does not include the Hamiltonian name
(VQE) or the sample count (gradient sweep), so write runs with other settings
to a separate output folder.

## Light-cone analysis and test on cases fixed in advance (Nov–Dec 2026, QMI manuscript)

| Path | Contents |
|---|---|
| `numbers/lightcone.py` | Backward light cones from the gate lists; fits of light-cone coverage and the partner rule to d(alpha)/dL; parametric bootstrap intervals. Writes `numbers/lightcone.json` |
| `numbers/prereg_predictions.py`, `.json`, `.sha256` | Predictions for the three new cases (heavy-hex qubit 2, grid qubit 0, grid qubit 1), written on 2026-11-19 before those cases were simulated. The JSON must not be modified; `sha256sum -c prereg_predictions.sha256` (run inside `numbers/`) checks it. The date is recorded inside the file only; this commit is its first public record |
| `ansatze.py` (`grid`), `run_heldout_checks.py`, `test_heldout_checks.py` | Grid topology; runner for the path-k rerun (20 runs x 50 samples) and the three new cases; tests |
| `kaggle/heldout_checks.ipynb`, `kaggle/heldout_docs/` | Kaggle notebook used for those runs, with its brief, change log and test report |
| `outputs_heldout/` | Results of that run (`code_version = heldout-v1`) |
| `numbers/heldout_score.py` | Scores the frozen predictions (prediction intervals, mean-rate baseline), path-k rerun, refits, the 7-case fit, both ratio–rate lines and the heavy-hex qubit-0 in-sample prediction. Writes `numbers/heldout_score.json`. Its `cases` block keeps the first comparison against the observed intervals (all six miss); the paper explains why it uses prediction intervals instead |
| `numbers/fig_alpha_qmi.py`, `numbers/figs_qmi.py` | Width-exponent, light-cone, classifier and diagnostic figures of the manuscript |
| `numbers/effdim_n8L8.py`, `.json` | Effective dimension at n=8, L=8 (Appendix B), recomputed with `metrics.qfim_metrics` defaults (one run, seed 0, 15 samples, M=1000). The older `eff_dim` values in `master_dataset.csv` and `numbers.json` (`eff_dim_over_p`, up to 1.09) were produced with a different, undocumented data size (they match M≈200) and are superseded; the paper does not use them |
| `numbers/window_robust.py` | Growth rates over nine fit windows (n from 3, 4 or 5 to 10; L from 2, 3 or 4 to 8), direction-aware light cone (last block propagated exactly), partner ordering and measured-qubit contrasts per window, nested leave-one-out, baselines. Writes `numbers/window_robust.json` |
| `numbers/fig_schematic.py`, `numbers/fig_windows.py` | Topology schematic and window-robustness figure |
| `paper_qmi/` | LaTeX source of the manuscript and the figures it uses |

```bash
python test_heldout_checks.py             # must print ALL TESTS PASSED
(cd numbers && sha256sum -c prereg_predictions.sha256)
python numbers/heldout_score.py           # also rewrites numbers/lightcone.json
```

## CNOT-direction test (Dec 2026)

Re-orients only the CNOTs on the measured qubit (all-target "in" or all-control "out"), keeping the coupling graph, gate order, partner count and undirected light cone unchanged.

| Path | Contents |
|---|---|
| `ansatze.py` (`ORIENTED`) | `linear_in0`, `heavy_hex_true_rev01` (serves heavy-hex q0 "in" and q1 "out"), `grid_in0`, `grid_out1` |
| `numbers/prereg_direction.py`, `.json`, `.sha256` | Predictions and pass rule, written 2026-12-17 09:11 UTC before any simulation of these circuits (sha256 `e8089c86…4dcb`) |
| `run_direction_checks.py`, `test_direction_checks.py` | Runner (n=2..12, L=1..8, 20 runs x 50 samples) and tests |
| `kaggle/direction_checks.ipynb`, `kaggle/make_direction_notebook.py` | Kaggle notebook and its generator |
| `numbers/direction_score.py` | Scores the run against the frozen pass rule (written before the run). Writes `numbers/direction_score.json` |

```bash
python test_direction_checks.py           # must print ALL TESTS PASSED
python run_direction_checks.py            # or run the Kaggle notebook
python numbers/direction_score.py
```

## Large-n check by exact Clifford sampling (Dec 2026, post hoc)

| Path | Contents |
|---|---|
| `clifford_mc.py`, `test_clifford_mc.py` | Gradient variance of RY+CNOT circuits by sampling Clifford angle assignments (exact principle of Heyraud et al., PRX Quantum 4, 040335); validated against PennyLane |
| `numbers/clifford_large_n.py`, `numbers/clifford_refine.py` | Base and re-oriented circuits: linear n<=24, heavy-hex n<=27, grid n<=16, L<=12. Writes `numbers/clifford_large_n.csv` |
| `numbers/clifford_large_n_summary.json` | Direction deltas in the paper's windows (cross-check of the Kaggle run) and in extended windows |

## v9 additions (Dec 2026)
| Script | Produces | Paper |
|---|---|---|
| `clifford_v9.py`, `test_clifford_v9.py` | Clifford sampler with CZ, layer-dependent blocks, RX/RY/RZ; statevector tests | Sec. 2 |
| `numbers/v9_sweep.py`, `v9_refine.py` -> `v9_sweep.csv` | independent Clifford replication of all 15 cases, n 2-12, L 1-12 | Sec. 3.2 |
| `numbers/v9_stats.py` -> `v9_stats.json` | disjoint windows, joint bootstrap | Table 3 (tab:indep) |
| `numbers/v9_paths.py`, `v9_paths_summary.py` | Pauli-path predictor vs orientation effect | Sec. 5.3 (tab:paths) |
| `numbers/prereg_v9.py` -> `prereg_v9.json/.sha256` | predictions of the second pre-specified test (public before runs, PR #7) | Sec. 5.4 |
| `numbers/run_v9_test.py` -> `v9_test.csv`; `score_v9.py` -> `score_v9.json` | runs and scores the second test (14/16) | tab:newtest |
