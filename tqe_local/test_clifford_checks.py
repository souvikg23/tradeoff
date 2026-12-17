import numpy as np, itertools, clifford_checks as C, clifford_mc as M
I=np.eye(2);X=np.array([[0,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1])
def R(a,th): P={'X':X,'Y':Y,'Z':Z}[a]; return np.cos(th/2)*I-1j*np.sin(th/2)*P
def op(n,q,U):
    o=np.array([[1]]);
    for i in range(n): o=np.kron(o,U if i==q else I)
    return o
def cnot(n,c,t):
    P0=np.diag([1,0]);P1=np.diag([0,1]); a=np.array([[1]]);b=np.array([[1]])
    for i in range(n): a=np.kron(a,P0 if i==c else I); b=np.kron(b,P1 if i==c else (X if i==t else I))
    return a+b
def sv(n,L,edges,m,k,rots):
    psi=np.zeros(2**n,complex);psi[0]=1;R_=len(rots)
    for l in range(L):
        for q in range(n):
            for ri,a in enumerate(rots): psi=op(n,q,R(a,k[(l*n+q)*R_+ri]*np.pi/2))@psi
        for c,t in edges: psi=cnot(n,c,t)@psi
    return float(np.real(psi.conj()@op(n,m,Z)@psi))
def test_statevector_match():
    rng=np.random.default_rng(0)
    for rots in [('Y',),('X','Y','Z'),('Z','X')]:
        for edges in [[(0,1),(1,2)],[(1,0),(2,1)],[(0,2),(1,0)]]:
            for _ in range(40):
                n,L,m=3,2,int(rng.integers(3)); K=rng.integers(0,4,size=(1,n*L*len(rots)))
                assert abs(C.expval_Z(n,L,edges,m,K,rots)[0]-sv(n,L,edges,m,K[0],rots))<1e-9
def test_matches_old_ry():
    e=[(0,1),(1,2),(2,3)]; K=np.random.default_rng(1).integers(0,4,size=(500,16))
    assert np.allclose(C.expval_Z(4,4,e,1,K),M.expval_Z(4,4,lambda l:e,1,K))
def test_all_param_small():
    # exhaustive mean over j vs 'all' estimator
    e=[(0,1),(1,2)]; vs=[C.grad_var(3,2,e,0,j,40000,seed=j)[0] for j in range(6)]
    v,se=C.grad_var(3,2,e,0,'all',80000,seed=9); assert abs(v-np.mean(vs))<4*se+0.01
