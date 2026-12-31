# which way do the papyrus fibres run on a flat sheet? raw scan, one level coarser than the trace, nine depths through the papyrus: histogram of line directions in cells of 16 grid steps (about 1.1 mm)
# python3 slope.py <scroll> <folder of flat sheets> <out folder> [sheets, comma] [part] [parts]      -> <out>/<sheet>_dir.npz  hist [rows, columns, 90 directions of 2 degrees], area of papyrus a cell
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,csv,time,json,numpy as np,cv2,numba as nb; from collections import OrderedDict; from concurrent.futures import ThreadPoolExecutor as TP; from flat import read,nrm; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ladder', 'foam-check')); from zr import Z; from spec import spec,ST,N as WN
CELL,SUB,E=16,2,np.arange(-12,13,3); NB=90; DEEP=int(os.environ.get('DEEP','2')); cv2.setNumThreads(1)
@nb.njit(fastmath=True,nogil=True,cache=True)
def samp(P,ix,lo,C,o):
    for i in range(len(P)):
        z,y,x=P[i,0],P[i,1],P[i,2]
        if not z==z: continue
        a=int(np.floor(z));b=int(np.floor(y));d=int(np.floor(x)); fz=z-a;fy=y-b;fx=x-d; v=0.; w=0.
        for p in range(2):
            for q in range(2):
                for r in range(2):
                    A=(a+p);B=(b+q);D=(d+r); k0,k1,k2=A//128-lo[0],B//128-lo[1],D//128-lo[2]
                    if k0<0 or k1<0 or k2<0 or k0>=ix.shape[0] or k1>=ix.shape[1] or k2>=ix.shape[2]: continue
                    j=ix[k0,k1,k2]
                    if j<0: continue
                    c=C[j,A%128,B%128,D%128]
                    if c==0: continue
                    t=(fz if p else 1-fz)*(fy if q else 1-fy)*(fx if r else 1-fx); v+=c*t; w+=t
        o[i]=v/w if w>.6 else 0
class Store:
    def __init__(s,p,cap):
        s.z=Z(p,level_offset=DEEP)
        if s.z.c != 128:
            raise ValueError("The bend check requires 128³ chunks")
        s.c=OrderedDict(); s.cap=cap; s.pool=TP(16); s.n=0
    def many(s,K):
        new=[s.z.authorize(k) for k in K if k not in s.c]; s.n+=len(new)
        for k,q in zip(new,s.pool.map(s.z.chunk,new)): s.c[k]=q
        for k in K: s.c.move_to_end(k)
        r=[(k,s.c[k]) for k in K if s.c[k] is not None]
        while len(s.c)>max(s.cap,len(K)): s.c.popitem(last=False)
        return r
def lines(im,sg=1.):
    """high pass, gradients: strength and direction of fine lines (0 = level, + = climbs to the right as shown)"""
    m=(im>0).astype('f4'); b=lambda x,q:cv2.GaussianBlur(x,(0,0),q); bg=b(im,6)/np.maximum(b(m,6),1e-3); t=np.where(im>0,b(im,sg)/np.maximum(b(m,sg),1e-3)-bg,0).astype('f4'); g=cv2.erode((im>0).astype('u1'),np.ones((9,9)))>0; gx=cv2.Sobel(t,cv2.CV_32F,1,0,ksize=5)*g; gy=cv2.Sobel(t,cv2.CV_32F,0,1,ksize=5)*g; mag=np.hypot(gx,gy)
    if g.sum()>100: mag=np.minimum(mag,np.percentile(mag[g],97))
    d=np.degrees(np.arctan2(gy,gx))+90; return mag,(-d+90)%180-90,g    # rows run down the picture: minus = climbs
def one(f,st,lv,um):
    V,ok=read(f)[:2]; H,W=ok.shape; n,v=nrm(np.nan_to_num(V),ok); ok=ok&v; h,w=-(-H//CELL),-(-W//CELL); O=np.zeros((h,w,NB),'f4'); D=np.zeros((h,w,len(E),3),'f4'); A=np.zeros((h,w),'f4'); wt=ok.astype('f4'); s2=2.**lv; pd=32
    for c0 in range(0,W,256):
        a,b=max(0,c0-pd),min(W,c0+256+pd); k=ok[:,a:b]
        if not k.any(): continue
        X=np.where(k[...,None],np.nan_to_num(V[:,a:b]),0).astype('f4'); N=np.where(k[...,None],n[:,a:b],0).astype('f4'); hh,ww=k.shape; mx,my=np.meshgrid((np.arange(ww*SUB,dtype='f4')+.5)/SUB-.5,(np.arange(hh*SUB,dtype='f4')+.5)/SUB-.5); g=lambda q:cv2.remap(q,mx,my,cv2.INTER_LINEAR); w1=g(k.astype('f4')); M=w1>.999; P=np.stack([g(X[...,i]) for i in range(3)],-1)[M]; Q=np.stack([g(N[...,i]) for i in range(3)],-1)[M]; Q/=np.linalg.norm(Q,axis=-1,keepdims=True)+1e-9; T=(P[None]+E[:,None,None]*Q[None]+.5)/s2-.5; q_=T[::2,::5]; K=np.unique(np.concatenate([((np.floor(q_[...,0]+j).astype('i8')//128<<40)|(np.floor(q_[...,1]+j).astype('i8')//128<<20)|(np.floor(q_[...,2]+j).astype('i8')//128)).ravel() for j in (0,1)])); K=np.stack([K>>40,(K>>20)&1048575,K&1048575],1); got=st.many([tuple(q) for q in K.tolist()]); lo=K.min(0); ix=np.full(tuple(K.max(0)-lo+1),-1,'i4'); C=np.stack([q for _,q in got])
        for i,(q,_) in enumerate(got): ix[tuple(np.array(q)-lo)]=i
        yy,xx=np.nonzero(M); u0=(c0-a)//CELL; u1=min(w,(c0+256)//CELL)-c0//CELL
        def layer(i):
            o=np.zeros(len(P),'f4'); samp(T[i].astype('f8'),ix,lo,C,o); im=np.zeros(M.shape,'f4'); im[yy,xx]=o; o_,a_=spec(im); return i,o_[:,u0:u0+u1],a_[:,u0:u0+u1]
        with TP(4) as p:
            for i,o,a_ in p.map(layer,range(len(E))):
                q=np.s_[:o.shape[0],c0//CELL:c0//CELL+o.shape[1]]; O[q]+=o; s=lambda c:o[...,[((c+90)//2+j)%NB for j in range(-5,5)]].mean(-1); D[q+(i,0)]=s(0); D[q+(i,1)]=s(90); D[q+(i,2)]=np.median(o,-1); A[q]=np.maximum(A[q],a_)
    return O/len(E),A,D
if __name__=='__main__':
    sc,fo,out=sys.argv[1:4]; os.makedirs(out,exist_ok=True); from pathlib import Path
    st=Store(sc,int(os.environ.get('CAP','900'))); um=st.z.um; want=sys.argv[4].split(',') if len(sys.argv)>4 and sys.argv[4]!='all' else None; R=[r['sheet'] for r in csv.DictReader(open(fo+'/SHEETS.csv'))]; R=[r for r in R if want is None or r.split('_')[1] in want]; k,n=(int(x) for x in sys.argv[5:7]) if len(sys.argv)>6 else (0,1)
    for r in R[k::n]:
        o=f'{out}/{r}_dir.npz'
        if os.path.exists(o): continue
        t=time.time(); O,A,D=one(f'{fo}/{r}_pos.npz',st,DEEP,um); np.savez_compressed(o+'.t.npz',hist=O.astype('f4'),area=A.astype('f4'),depth=D.astype('f4'),cell=CELL,um=um,step=8); os.replace(o+'.t.npz',o); print(r,O.shape[:2],'blocks asked',st.n,round(time.time()-t),'s',flush=True)
