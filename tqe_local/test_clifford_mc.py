"""Tests for clifford_mc.py. Run: python test_clifford_mc.py (prints ALL TESTS PASSED)."""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clifford_mc as C
import ansatze as A

I = np.eye(2); X = np.array([[0, 1], [1, 0]]); Z = np.diag([1, -1]); Y = 1j * X @ Z
P = {(1, 0): X, (0, 1): Z, (1, 1): Y}
ry = lambda t: np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]])
ok = True


def check(name, cond, msg=''):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name, msg); ok &= bool(cond)


# 1. RY(k pi/2) conjugation is exact for every Pauli
good = True
for k in range(4):
    U = ry(k * np.pi / 2)
    for (xb, zb), M in P.items():
        x = np.array([[xb]], np.uint8); z = np.array([[zb]], np.uint8); r = np.zeros(1, np.uint8)
        C._ry(x, z, r, 0, np.array([k]))
        good &= np.allclose(U.conj().T @ M @ U, P[(int(x[0, 0]), int(z[0, 0]))] * (-1) ** int(r[0]))
check('ry_conjugation', good)

# 2. CNOT conjugation is exact on all two-qubit Paulis (control 0, target 1)
CN = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
Pa = {(0, 0): I, **P}
good = True
for (a, b), (c, d) in itertools.product(Pa, Pa):
    M = np.kron(Pa[(a, b)], Pa[(c, d)])
    x = np.array([[a, c]], np.uint8); z = np.array([[b, d]], np.uint8); r = np.zeros(1, np.uint8)
    C._cnot(x, z, r, 0, 1)
    out = np.kron(Pa[(int(x[0, 0]), int(z[0, 0]))], Pa[(int(x[0, 1]), int(z[0, 1]))]) * (-1) ** int(r[0])
    good &= np.allclose(CN @ M @ CN, out)
check('cnot_conjugation', good)


# 3. exact enumeration of all 4^p assignments reproduces analytic variances
def exact(topo, n, L, m):
    e = A.oriented_edges(topo, n) if topo in A.ORIENTED else A.base_edges(topo, n)
    K = np.array(list(itertools.product(range(4), repeat=n * L)))
    Kp, Km = K.copy(), K.copy(); Kp[:, m] = (K[:, m] + 1) % 4; Km[:, m] = (K[:, m] - 1) % 4
    g = 0.5 * (C.expval_Z(n, L, lambda l: e, m, Kp) - C.expval_Z(n, L, lambda l: e, m, Km))
    return g.var()
check('known_answers_n2_L1', abs(exact('linear', 2, 1, 0) - 0.5) < 1e-12 and abs(exact('linear_in0', 2, 1, 0) - 0.25) < 1e-12
      and abs(exact('heavy_hex_true_rev01', 2, 1, 1) - 0.5) < 1e-12, 'linear 1/2, linear_in0 1/4, rev01 q1 1/2')

# 4. agreement with a high-precision PennyLane estimate (linear n=10, L=4: 0.1685 +- 0.0023)
v, se = C.grad_var(10, 4, lambda l: A.base_edges('linear', 10), 0, 0, S=400000, seed=7)
check('statevector_agreement', abs(v - 0.1685) < 3 * np.hypot(se, 0.0023), f'{v:.4f} +- {se:.4f}')

print('ALL TESTS PASSED' if ok else 'SOME TESTS FAILED'); sys.exit(0 if ok else 1)
