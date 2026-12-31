"recipe.treat with the same numbers: the two filters are made once for all uses and only where there is papyrus. three(a3,a5,b3,b5) -> (written, back), back with its own chance"
import sys; sys.dont_write_bytecode=True; import recipe,numpy as np
from recipe import *
def flines(z,P,T=1024,m=64):
    H,W=P.shape
    if H*W<4e6: return recipe.lines(z,P)
    o=np.full(P.shape,-9,'f4')
    for y in range(0,H,T):
        for x in range(0,W,T):
            if not P[y:y+T,x:x+T].any(): continue
            a,b,c,d=max(0,y-m),min(H,y+T+m),max(0,x-m),min(W,x+T+m); r=recipe.lines(z[a:b,c:d],P[a:b,c:d]); o[y:y+T,x:x+T]=r[y-a:y-a+T,x-c:x-c+T]
    return o
def three(a3,a5,b3,b5):
    P=(a3>0)&(a5>0)&(b3>0)&(b5>0); sc=lambda a:(a.astype('f4')-1)/254; L=[(logit(sc(x))+logit(sc(y)))/2 for x,y in((a3,a5),(b3,b5))]; L=[np.where(P,x,-9) for x in L]; G=[flines(np.where(P,x,0),P) for x in L]; U=[[(float(np.median(v[i][P])),float(v[i][P].std())) for v in(L,G)] for i in(1,0)]
    def mk(i,u,faint=True): z=np.where(P,(L[i]-u[0][0])/u[0][1]+(G[i]-u[1][0])/u[1][1],-9).astype('f4'); ink,seed=grow(z,HI,LO); return dict(z=z,ink=ink,faint=None,seed=seed,P=P,units=u)
    return (mk(0,U[0]),mk(1,U[0])),mk(1,U[1])
if __name__=='__main__':
    import cv2,time
    if len(sys.argv)!=5:
        raise SystemExit("Usage: fasttreat.py v3w.png v5w.png v3b.png v5b.png")
    A=[cv2.imread(path,0) for path in sys.argv[1:]]
    t=time.time(); R=recipe.treat(*A); S=recipe.treat(A[2],A[3],A[0],A[1])[0]; t1=time.time(); Q,T=three(*A); t2=time.time(); print(A[0].shape,round(t1-t,1),round(t2-t1,1),[int((a['ink']!=b['ink']).sum()) for a,b in zip(list(R)+[S],list(Q)+[T])],float(np.abs(R[0]['z']-Q[0]['z']).max()))
