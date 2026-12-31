"""The same path search as bentrow.py, compiled: same numbers, faster. import fastrow; fastrow.patch(bentrow)"""
import numpy as np
from numba import njit
@njit(cache=True,fastmath=False)
def _core(E,pen,sh,cost):
    n,m=E.shape; k=len(sh); T=np.empty((m,k)); U=np.empty((m,k)); B=np.zeros((n,m,k),np.int8)
    for a in range(m):
        for c in range(k): T[a,c]=E[0,a]-pen[0,c]
    for i in range(1,n):
        for c in range(k):
            s=sh[c]
            for a in range(m):
                v=T[a,c]; b=0
                if c>=1:                       # came from slope c-1
                    q=T[a,c-1]-cost
                    if q>v: v=q; b=-1
                if c<k-1:
                    q=T[a,c+1]-cost
                    if q>v: v=q; b=1
                r=(a+s)%m; U[r,c]=v+E[i,r]-pen[i,c]; B[i,r,c]=b
        T,U=U,T
    best=-1e18; ba=0; bc=0
    for a in range(m):
        for c in range(k):
            if T[a,c]>best: best=T[a,c]; ba=a; bc=c
    D=np.zeros(n,np.int64); C=np.zeros(n,np.int64); a=ba; c=bc
    for i in range(n-1,-1,-1):
        D[i]=a; C[i]=c; j=B[i,a,c]; a=(a-sh[c])%m; c=c+j
    return best,D,C
def patch(B):
    def path(E,s,pull=None):
        n,m=E.shape; sh=np.round(B.SL*B.DX/(s/m)).astype(np.int64); p=np.zeros(n) if pull is None else np.asarray(pull,float); pen=B.PULL*(B.SL[None]-p[:,None])**2*(10 if pull is not None else 1)
        score,D,C=_core(E.astype(float),pen,sh,B.COST); A=B.SL[C]; d=D*s/m; o=np.zeros(n); o[0]=d[0]
        for i in range(1,n): z=d[i]-d[i-1]; o[i]=o[i-1]+(z-s*np.round((z-A[i]*B.DX)/s))
        return score,o
    def straight(E,s):
        n,m=E.shape; q=np.arange(-.3,.301,.01); return _st(E.astype(float),q,s,B.PULL,B.DX)
    B.path_slow=B.path; B.path=path; B.straight_slow=B.straight; B.straight=straight
@njit(cache=True)
def _stc(E,J):
    n,m=E.shape; k=J.shape[0]; e=np.zeros((k,m))
    for c in range(k):
        for i in range(n):
            j=J[c,i]
            for a in range(m): e[c,a]+=E[i,(a+j)%m]
    return e
def _st(E,Q,s,PULL,DX):
    n,m=E.shape; J=np.round(np.arange(n)[None]*Q[:,None]*DX/(s/m)).astype(np.int64); e=_stc(E,J)-(PULL*n*Q*Q)[:,None]; b=(-1e9,None)
    c=int(e.max(1).argmax()); i=int(e[c].argmax()); return float(e[c,i]),i*s/m+np.arange(n)*Q[c]*DX
