"""Do marks stand in evenly spaced rows? The standard row test for whole sheets since 24 December 2026.
python3 linespacing.py <mm per pixel> <front v3.png> <front v5.png> <back v3.png> <back v5.png> [turn] [halves] [n=1000] [x0=mm x1=mm]
  turn = the maps are turned by 180 degrees first;  halves = left and right half are tried as well and counted (best of three beside best of three)
Method: ink by height in strips 1.5 mm wide, windows of 12 mm, the profile beside itself shifted by 4.2 to 6.2 mm;
chance = the same after mixing the bands of height, 1.5 mm thick, for all strips together (level fibres stay level, only their spacing goes).
Rows shown: front 1% or less with everything tried counted, back over 5%. A yes counts; a no says little on papyrus under 15 mm high, under about 10 cm2, or torn. It names no letter. A step of 6.2 means 6.2 or more."""
import sys,numpy as np,cv2,warnings; warnings.filterwarnings('ignore')
from scipy.ndimage import gaussian_filter1d as g
px=.0384; W=39; LAG=np.arange(80,176,3); K=(LAG*px>=4.2)&(LAG*px<=6.2)
def strips(a):
    a=a.astype(np.float32); S=[]
    for x in range(0,a.shape[1]-W+1,W):
        b=a[:,x:x+W]; n=(b>0).sum(1); S.append(np.where(n>W*.5,np.where(b>0,np.clip((b-1)/254-.25,0,None),0).sum(1)/np.maximum(n,1),np.nan))
    return np.array(S)
def dev(S):
    p=np.nanmean(S,0); n=np.isfinite(S).sum(0); p[n<max(2,.3*len(S))]=np.nan; m=np.isfinite(p); q=np.where(m,p,0); q=g(q,9)/np.maximum(g(m.astype(float),9),1e-3); b=g(np.where(m,q,0),70)/np.maximum(g(m.astype(float),70),1e-3); return np.where(m,q-b,0),m
def curve(S,w=8):
    N=np.zeros(len(LAG)); D=np.zeros(len(LAG))
    for x in range(0,len(S)-w+1,w):
        d,m=dev(S[x:x+w])
        if m.sum()<330: continue
        for i,l in enumerate(LAG): k=m[l:]&m[:-l]; u,v=d[l:][k],d[:-l][k]; N[i]+=(u*v).sum(); D[i]+=np.sqrt((u*u).sum()*(v*v).sum())
    return N/np.maximum(D,1e-12)
def mix(S,rng,h=39):
    m=np.isfinite(S); good=np.where(m.mean(0)>.5)[0]
    if len(good)<2: return S
    y0,y1=good[0],good[-1]+1; U=S.copy(); idx=np.roll(np.arange(y0,y1),int(rng.integers(0,h))); b=[idx[i:i+h] for i in range(0,len(idx),h)]; U[:,y0:y1]=S[:,np.concatenate([b[i] for i in rng.permutation(len(b))])]; return U
def test(q,parts=None,n=1000,seed=7):
    """q = map, 0 no papyrus, else ink x 254 + 1, at 0.0384 mm a pixel. parts = {name:(first strip, last strip)}"""
    S=strips(q); parts=parts or {'whole':(0,len(S))}; sc=lambda T:(lambda c:(c.max(),LAG[K][c.argmax()]*px))(curve(T)[K]); rng=np.random.default_rng(seed); T=[sc(S[i:j]) for i,j in parts.values()]; Z=np.zeros((n,len(parts)))
    for t in range(n): U=mix(S,rng); Z[t]=[sc(U[i:j])[0] for i,j in parts.values()]
    o=np.array([v[0] for v in T]); p=np.where(o>0,((Z>=o).sum(0)+1)/(n+1),1.); r=(np.argsort(np.argsort(-Z,0),0)+1)/n; return {k:dict(score=round(float(v[0]),2),mm=round(float(v[1]),1),chance=round(float(c),4)) for k,v,c in zip(parts,T,p)},round(float(((r.min(1)<=p.min()).sum()+1)/(n+1)),4)
def load(f3,f5,mm,turn=False):
    a=[cv2.imread(f,0) for f in (f3,f5)]; a[0]=a[0] if a[0].shape==a[1].shape else cv2.resize(a[0],a[1].shape[::-1],interpolation=cv2.INTER_NEAREST); q=np.where((a[0]>0)&(a[1]>0),(a[0].astype(np.float32)+a[1])/2,0)
    if abs(mm-px)>2e-4: q=cv2.resize(q,None,fx=mm/px,fy=mm/px,interpolation=cv2.INTER_NEAREST)
    return q[::-1,::-1] if turn else q
if __name__=='__main__':
    A=sys.argv[1:]; mm=float(A[0]); opt=dict(s.split('=') for s in A[5:] if '=' in s); n=int(opt.get('n',1000))
    for lab,i in (('front',1),('back',3)):
        q=load(A[i],A[i+1],mm,'turn' in A); q=q[:,int(float(opt.get('x0',0))/px):int(float(opt['x1'])/px) if 'x1' in opt else None]; s=q.shape[1]//W; P={'whole':(0,s)}; P.update({'left':(0,s//2),'right':(s//2,s)} if 'halves' in A else {}); r,c=test(q,P,n); print(lab,'%.1f cm2, %.0f mm high'%((q>0).sum()*px*px/100,q.shape[0]*px),r,'everything tried counted: %.4f'%c,flush=True)
