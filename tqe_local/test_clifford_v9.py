import numpy as np, clifford_v9 as V, clifford_checks as C
from test_clifford_checks import R, op, cnot, I, X, Z
def cz(n,a,b):
    d=np.ones(2**n)
    for i in range(2**n):
        bits=[(i>>(n-1-q))&1 for q in range(n)]
        if bits[a] and bits[b]: d[i]=-1
    return np.diag(d)
def sv(n,L,gf,m,k,rots,obs,init):
    psi=np.zeros(2**n,complex);psi[0]=1
    if init=='+':
        H=np.array([[1,1],[1,-1]])/np.sqrt(2)
        for q in range(n): psi=op(n,q,H)@psi
    Rn=len(rots)
    for l in range(L):
        for q in range(n):
            for ri,a in enumerate(rots): psi=op(n,q,R(a,k[(l*n+q)*Rn+ri]*np.pi/2))@psi
        for kind,a,b in gf(l): psi=(cnot(n,a,b) if kind=='cx' else cz(n,a,b))@psi
    O={'Z':Z,'X':X}[obs]
    return float(np.real(psi.conj()@op(n,m,O)@psi))
def test_cz_and_layers():
    rng=np.random.default_rng(3)
    gf=lambda l: [('cz',0,1),('cx',2,1)] if l%2==0 else [('cx',1,2),('cz',1,2),('cx',0,2)]
    for rots in [('Y',),('X','Y','Z')]:
        for obs,init in [('Z','0'),('X','+')]:
            for _ in range(60):
                m=int(rng.integers(3)); K=rng.integers(0,4,size=(1,3*3*len(rots)))
                assert abs(V.expval(3,3,gf,m,K,rots,obs,init)[0]-sv(3,3,gf,m,K[0],rots,obs,init))<1e-9
def test_matches_checks():
    e=[(0,1),(1,2),(2,3)]; K=np.random.default_rng(1).integers(0,4,size=(500,48))
    assert np.allclose(V.expval(4,4,lambda l:[('cx',a,b) for a,b in e],1,K,('X','Y','Z')),C.expval_Z(4,4,e,1,K,('X','Y','Z')))
