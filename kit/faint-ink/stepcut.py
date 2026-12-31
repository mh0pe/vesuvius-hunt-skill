"""Do rows stand at all? bestcut.py with every line distance judged against its own chance. Since the twelfth round the true map and its shuffles are set against ALL of them together (true one included), so that none is favoured.
run(a,mm,back=None,shuffles=99) -> as_good (new way; strength = over the shuffles' own best, in units of their scatter), as_good_today (bestcut.py's way, same shuffles), step, cut."""
import sys,os,glob,pickle; os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('NUMBA_NUM_THREADS','1'); sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','ladder','bent-rows'),os.path.dirname(os.path.abspath(__file__))]; import numpy as np,cv2,bestcut as C; B=C.B
def run(a,mm,back=None,shuffles=99,seed=0,steps=C.STEPS):
    g=a[a>0]; mid=float(np.percentile(g,25)-1)/254 if len(g) else 0.; T=[]; use=[]
    for c in C.CUTS:
        v,ok=C.evidence(a,mm,c,back)
        if (v>C.B_LIMIT).sum()>=C.FULL*max(1,(ok>.5).sum()) and mid>=.8*({'usual':.37,'own':9.}[c] if c in('usual','own') else float(c)): continue
        if (v>.12).sum()*B.C**2<1.: continue
        f=lambda w: (lambda P: [B.path(B.energy(P,s),s,None)[0] for s in steps])(B.strips(w,ok)[0]); T.append([f(v)]+[f(B.lots(v,ok,np.random.default_rng(seed+j))) for j in range(shuffles)]); use.append(c)
    if not T: return dict(as_good=1.,as_good_today=1.,step=np.nan,step_today=np.nan,cut=None)
    T=np.array(T); n=shuffles+1                                                            # cutoffs x (true, shuffles) x distances
    z=(T-T.mean(1,keepdims=True))/(T.std(1,keepdims=True)+1e-6); m=z.max((0,2)); i,j=np.unravel_index(z[:,0].argmax(),z[:,0].shape)
    M=T.max(2); y=(M-M[:,1:].mean(1,keepdims=True))/(M[:,1:].std(1,keepdims=True)+1e-6); t=y.max(0); k=int(y[:,0].argmax())
    sg=lambda q: float((q[0]-q[1:].mean())/(q[1:].std()+1e-6)); return dict(strength=sg(m),strength_today=sg(t),as_good=float((1+(m[1:]>=m[0]).sum())/n),as_good_today=float((1+(t[1:]>=t[0]).sum())/n),step=float(steps[j]),step_today=float(steps[T[k,0].argmax()]),cut=use[i])
