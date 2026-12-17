"""Builds kaggle/direction_checks.ipynb from the files in this repo (run from tqe_local/)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
tmpl = json.load(open(os.path.join(HERE, 'heldout_checks.ipynb')))
install = ''.join(tmpl['cells'][2]['source'])          # PennyLane-only install, version check in a subprocess
def code(src): return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': src}
def md(src): return {'cell_type': 'markdown', 'metadata': {}, 'source': src}
def wf(rel): return code(f'%%writefile {rel}\n' + open(os.path.join(R, rel)).read())
cells = [
    md('# Topology paper: CNOT-direction test (Dec 2026)\n\n**Setup (once):** Settings → Accelerator **None** (CPU), Internet **On**. Then **Save Version → Save & Run All (Commit)**.\n\n'
       'Predictions and the pass rule were fixed before any of these circuits were simulated: `numbers/prereg_direction.json` '
       '(SHA-256 `e8089c862fb5d90d12cd43725951dc9754ec56599732fc34d94e9eaed2b44dcb`). Estimated run time 2–3 h on Kaggle CPUs (an estimate). '
       'If the run stops at the time budget, add this notebook\'s output as input to a new version and run again: finished cells are skipped.\n\n'
       'Download `direction_outputs.zip` from the Output tab when done.'),
    code("MAX_HOURS = 11.0   # stop cleanly before Kaggle's 12 h limit; rerun to continue\nSMOKE = False      # True: tiny grid to check the pipeline (minutes)\n"),
    code(install),
    code("import os\nos.makedirs('numbers', exist_ok=True)\n"),
    wf('ansatze.py'), wf('analysis.py'), wf('run_f4_pathk.py'), wf('run_heldout_checks.py'),
    wf('run_direction_checks.py'), wf('test_direction_checks.py'),
    code('%%writefile numbers/prereg_direction.json\n' + open(os.path.join(R, 'numbers/prereg_direction.json')).read().rstrip('\n') + '\n'),
    md('## Tests (must all PASS)'),
    code("import subprocess, sys, hashlib\n"
         "# %%writefile adds a trailing newline; restore the file byte-for-byte from the hash before testing\n"
         "p = 'numbers/prereg_direction.json'\nb = open(p, 'rb').read()\n"
         "H = 'e8089c862fb5d90d12cd43725951dc9754ec56599732fc34d94e9eaed2b44dcb'\n"
         "if hashlib.sha256(b).hexdigest() != H and hashlib.sha256(b.rstrip(b'\\n')).hexdigest() == H:\n    open(p, 'wb').write(b.rstrip(b'\\n'))\n"
         "assert hashlib.sha256(open(p, 'rb').read()).hexdigest() == H, 'prediction file differs from the frozen one'\n"
         "open('numbers/prereg_direction.sha256', 'w').write(H + '  prereg_direction.json\\n')\n"
         "r = subprocess.run([sys.executable, 'test_direction_checks.py'], capture_output=True, text=True)\nprint(r.stdout[-5000:], r.stderr[-3000:])\n"
         "assert r.returncode == 0, 'tests failed: do not run the sweep'\n"),
    md('## Run (resumes from /kaggle/input if a previous version was added)'),
    code("OUT = 'outputs_direction_quick' if SMOKE else 'outputs_direction'\n"
         "cmd = [sys.executable, 'run_direction_checks.py', '--out', OUT, '--procs', str(os.cpu_count()),\n"
         "       '--max-hours', str(MAX_HOURS), '--resume-from', '/kaggle/input'] + (['--quick'] if SMOKE else [])\n"
         "print(' '.join(cmd))\nrc = subprocess.run(cmd).returncode\nprint('exit code', rc)\n"),
    md('## Package and summary'),
    code("# Zip FIRST so the outputs survive even if a later step fails.\nimport shutil, csv\n"
         "shutil.copy('numbers/prereg_direction.json', OUT); shutil.copy('numbers/prereg_direction.sha256', OUT)\n"
         "shutil.make_archive('/kaggle/working/direction_outputs', 'zip', '.', OUT)\nprint('wrote /kaggle/working/direction_outputs.zip')\n"
         "rows = list(csv.DictReader(open(os.path.join(OUT, 'direction_cells.csv'))))\n"
         "print(len(rows), 'rows;', len({(r['ansatz'], r['n_qubits'], r['n_layers']) for r in rows}), 'cells')\n"
         "a = subprocess.run([sys.executable, 'run_direction_checks.py', '--analyze', '--out', OUT], capture_output=True, text=True)\n"
         "print(a.stdout, a.stderr[-2000:])\nopen(os.path.join(OUT, 'analyze_output.txt'), 'w').write(a.stdout)\n"
         "shutil.make_archive('/kaggle/working/direction_outputs', 'zip', '.', OUT)\n"
         "assert rc == 0, 'some cells failed or the time budget was reached: see failures.csv, rerun to continue'\n"),
]
nb = {'cells': cells, 'metadata': tmpl['metadata'], 'nbformat': 4, 'nbformat_minor': tmpl.get('nbformat_minor', 5)}
json.dump(nb, open(os.path.join(HERE, 'direction_checks.ipynb'), 'w'), indent=1)
print('wrote kaggle/direction_checks.ipynb with', len(cells), 'cells')
