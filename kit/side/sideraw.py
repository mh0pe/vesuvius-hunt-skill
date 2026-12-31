"""Which side of a wide surface is written, from the raw scan alone, (gap and fibres, limits unchanged: 0.05 and 0.3), on the middle 9 by 9 mm.
python3 sideraw.py <out csv> <folder with geo/> <alias__surface> ...      + depth = the side of the `fwd` map"""
import sys,os,csv,time,numpy as np,cv2; from concurrent.futures import ThreadPoolExecutor as TP; from scipy.ndimage import map_coordinates as mc, gaussian_filter as G, gaussian_filter1d as g1
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public_ct import ScopedVolume
D=np.arange(-20,21)
def side(geo,k,mm=9.):
    if Path(k).name != k or "__" not in k:
        raise ValueError("Supply the exact geometry stem alias__surface")
    scan=ScopedVolume(k.split("__",1)[0])
    if scan.chunks != (128,128,128):
        raise ValueError("The side check requires 128³ chunks")
    z=np.load(f'{geo}/{k}.npz'); m=z['mask']>0
    if 'pos_xyz_every4' in z.files: X=z['pos_xyz_every4'].astype('f4');
    else: X=z['pos_xyz'][::4,::4].astype('f4')
    ok=m[::4,::4][:X.shape[0],:X.shape[1]]&np.isfinite(X).all(-1); X=np.where(ok[...,None],X,0); h=int(round(mm*1000/(16*scan.um)));
    # middle window: the one with most papyrus near the centre
    I=cv2.integral(ok.astype('u1')); H,W=ok.shape; h1,w1=min(h,H),min(h,W); best=max(((I[a+h1,b+w1]-I[a,b]-I[a+h1,b]-I[a,b+w1])-.02*(abs(a+h1/2-H/2)+abs(b+w1/2-W/2)),a,b) for a in range(0,H-h1+1,2) for b in range(0,W-w1+1,2)); a,b=best[1:]; X,ok=X[a:a+h1,b:b+w1],ok[a:a+h1,b:b+w1]
    if ok.sum()<100: return None
    f=8; n=(X.shape[0]*f,X.shape[1]*f); w=ok.astype('f4'); fill=np.where(ok[...,None],X,0)
    for _ in range(3): kk=cv2.blur(w,(3,3)); q=cv2.blur(fill,(3,3)); new=(w==0)&(kk>0); fill[new]=q[new]/kk[new][:,None]; w[new]=1
    P=np.stack([cv2.resize(fill[...,c],n[::-1],interpolation=cv2.INTER_LINEAR) for c in range(3)],-1); M=cv2.resize(ok.astype('f4'),n[::-1])>.99; M=cv2.erode(M.astype('u1'),np.ones((5,5)))>0
    S=np.stack([cv2.GaussianBlur(P[...,c],(0,0),8) for c in range(3)],-1); Tr=np.gradient(S,axis=0); Tc=np.gradient(S,axis=1); N=np.cross(Tr,Tc); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9     # xyz; + = side of fwd
    if M.sum()<4000: return None
    # A straight profile spans at most two chunks per axis. Include all
    # interpolation corners and intermediate depths in the scope check.
    from itertools import product
    start=P[M]-20*N[M]; end=P[M]+20*N[M]
    low=np.floor(np.minimum(start,end)).astype(int)
    high=np.floor(np.maximum(start,end)).astype(int)+1
    if np.any(low<0) or np.any(high>=scan.shape[::-1]):
        raise ValueError("Side test extends outside CT volume")
    C=set()
    for bounds in np.unique(np.column_stack((low//128,high//128)),axis=0):
        axes=[range(a,b+1) for a,b in zip(bounds[:3],bounds[3:])]
        C.update(scan.authorize(key[::-1]) for key in product(*axes))
    with TP(24) as pool:
        v={key[::-1]:r for key,r in zip(C,pool.map(scan.chunk,C))}
    def sample(p):                       # nearest voxel blended over the 8 corners
        o=np.zeros(len(p),'f4'); i0=np.floor(p).astype(int); t=p-i0
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    i=i0+[dx,dy,dz]; wt=(t[:,0] if dx else 1-t[:,0])*(t[:,1] if dy else 1-t[:,1])*(t[:,2] if dz else 1-t[:,2])
                    c=i//128
                    for key,block in v.items():
                        take=(c[:,0]==key[0])&(c[:,1]==key[1])&(c[:,2]==key[2])
                        j=i[take]%128
                        o[take]+=wt[take]*block[j[:,2],j[:,1],j[:,0]]
        return o
    az=np.zeros_like(P); az[...,2]=1; az-=(az*N).sum(-1,keepdims=True)*N; az/=np.linalg.norm(az,axis=-1,keepdims=True)+1e-9; ac=np.cross(az,N); L=(np.linalg.norm(Tr,axis=-1)**2+1e-9),(np.linalg.norm(Tc,axis=-1)**2+1e-9)
    mm_=cv2.erode(M.astype('u1'),np.ones((7,7)))>0; tl=20; hh,ww=[q//tl*tl for q in mm_.shape]; tt=lambda A: np.where(mm_,A,0)[:hh,:ww].reshape(hh//tl,tl,ww//tl,tl).sum((1,3)); nn=tt(np.ones(mm_.shape)); K=nn>.6*tl*tl
    if K.sum()<4: return None
    O=[]
    for d in D:
        q=np.zeros(M.shape,'f4'); q[M]=sample(P[M]+d*N[M]); q[~M]=q[M].mean(); bb=tt(q); q=G(q,1.); gr,gc=np.gradient(q); gv=(gr/L[0])[...,None]*Tr+(gc/L[1])[...,None]*Tc; O.append([(tt((gv*az).sum(-1)**2)/np.maximum(nn,1))[K],(tt((gv*ac).sum(-1)**2)/np.maximum(nn,1))[K],(bb/np.maximum(nn,1))[K]])
    O=np.array(O); r=np.log((O[:,0]+1e-9)/(O[:,1]+1e-9)); br=O[:,2]; gap=float(((br[(D>=-6)&(D<=-2)].mean(0)-br[(D>=2)&(D<=6)].mean(0)).mean())/br.mean()); bs=g1(br,1.,axis=0); df=[]
    for t in range(bs.shape[1]):
        c=np.argmax(bs[16:25,t])+16; l=c-3-np.argmin(bs[max(c-14,0):c-2,t][::-1]); u=c+3+np.argmin(bs[c+3:c+15,t]); dep=min(bs[c,t]-bs[l,t],bs[c,t]-bs[u,t])/max(bs[c,t],1); wd=u-l
        if dep<.06 or not 8<=wd<=26: continue
        q=max(int(round(wd*.33)),2); df.append(r[u-1-q:u-1,t].mean()-r[l+2:l+2+q,t].mean())
    fib=float(np.median(df)) if len(df)>=4 else np.nan; return gap,fib,len(df),int(K.sum()),len(C)
def verdict(g,f):
    G_=abs(g)>.05; F_=np.isfinite(f) and abs(f)>.3
    if G_ and F_ and (g>0)!=(f>0): return 'open'
    if G_: return 'fwd' if g>0 else 'rev'
    if F_: return 'fwd' if f>0 else 'rev'
    if np.isfinite(f) and False: pass
    return 'open'
if __name__=='__main__':
    if len(sys.argv) < 4 or len(sys.argv) % 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1],"a",newline="") as output:
        w=csv.writer(output)
        for a in range(2,len(sys.argv),2):
            k=sys.argv[a+1]
            t0=time.time(); q=side(sys.argv[a]+"/geo",k)
            if q is None:
                print(k,"too small",flush=True)
                w.writerow([k,"","","","","open"])
                continue
            s=verdict(q[0],q[1])
            w.writerow([k,round(q[0],3),round(q[1],2),q[2],q[3],s])
            print(k,"gap %+.3f fibres %+.2f tiles %d of %d chunks %d"%q,"->",s,round(time.time()-t0),"s",flush=True)
