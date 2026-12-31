"""Closes the small gaps inside a traced sheet, so that the ink readers see whole signs. Interpolated cells are flagged and must never support a reading.

python3 closegaps.py <sheet_pos.npz> <out.npz>        a sheet (yx, z, dz: scan position of every 8th voxel of the layers, i.e. every 2nd map pixel)
python3 closegaps.py <piece.npz> <out.npz>            a piece (pos_xyz_every4 and mask)
as module: from closegaps import close, control; Y,filled,info=close(X,ok,step_mm)

The output has the same format and frame as the input, with `filled` (True where a gap was closed; one value a grid point) and `filled_map` (the same per map pixel).
Needs numpy, scipy, opencv. Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1, otherwise it is many times slower."""
import sys,numpy as np; from scipy.interpolate import RBFInterpolator as RBF; from scipy import ndimage as nd
MAX_MM2=9.; FAR_MM=1.6      # the limits of the rule: no gap larger than this, no point in it farther than this from traced papyrus
def _plate(X,know,want,n=150):
    a,b=np.argwhere(know).astype(float),np.argwhere(want).astype(float); return RBF(a,X[know],neighbors=min(n,len(a)),smoothing=3,kernel='thin_plate_spline')(b)
def gaps(ok,st):
    "label image of the gaps that may be closed; edges of the sheet are never carried outward"
    h=nd.binary_fill_holes(nd.binary_closing(np.pad(ok,4),np.ones((3,3)))[4:-4,4:-4]|ok)&~ok; L,n=nd.label(h); d=nd.distance_transform_edt(~ok)*st; i=np.arange(1,n+1); S=nd.sum(h,L,i)*st*st if n else np.zeros(0); F=nd.maximum(d,L,i) if n else np.zeros(0); good=i[(S<=MAX_MM2)&(np.asarray(F)<=FAR_MM)] if n else i; return L,good,S,n
def close(X,ok,st):
    "X (rows, columns, 3) scan positions, ok where traced, st millimetres between two grid points"
    X=np.asarray(X,'f8'); L,good,S,n=gaps(ok,st); f=np.isin(L,good); Y=X.copy()
    if f.any(): Y[f]=_plate(X,ok,f)
    return Y,f,dict(closed=len(good),of=n,cm2_closed=round(float(f.sum()*st*st/100),3),cm2=round(float((ok|f).sum()*st*st/100),2),larger_ones_mm2=sorted([round(float(s),1) for s in S[good-1] if s>=.8],reverse=True)[:12])
def control(X,ok,st,seed=0):
    "the same gaps cut where the sheet is whole, closed again: distance to the traced sheet, across it, in scan voxels"
    X=np.asarray(X,'f8'); L,good,S,n=gaps(ok,st); H,W=ok.shape; Z=np.where(ok[...,None],X,np.nan); N=np.cross(np.gradient(Z,axis=0),np.gradient(Z,axis=1)); N/=np.linalg.norm(N,axis=-1,keepdims=True); E=[]; rng=np.random.default_rng(seed)
    for k in good:
        if S[k-1]<.8: continue
        b=np.argwhere(L==k)
        for _ in range(60):
            c=b+rng.integers([-H,-W],[H,W])
            if (c<0).any() or (c>=[H,W]).any() or ok[c[:,0],c[:,1]].mean()<.97: continue
            m=np.zeros_like(ok); m[c[:,0],c[:,1]]=1; m&=ok; q=ok&~m; r=nd.binary_dilation(m,iterations=25)&q; e=np.abs(((_plate(X,r,m)-X[m])*N[m]).sum(-1)); E.append(e[np.isfinite(e)]); break
    e=np.concatenate(E) if E else np.array([np.nan]); return dict(gaps=len(E),middle=round(float(np.median(e)),2),nine_of_ten=round(float(np.percentile(e,90)),2),most=round(float(e.max()),2))
def load(f):
    q=dict(np.load(f,allow_pickle=False))
    if 'yx' in q: ok=q['yx'][...,0]>0; z=np.repeat(q['z'][:,None],ok.shape[1],1)+(q['dz']/8. if 'dz' in q else 0); return q,np.dstack([q['yx'][...,::-1]/8.,z]),ok
    P=q['pos_xyz_every4']; return q,P.astype('f8'),(P>0).all(-1)
def save(f,q,Y,ok,fl):
    "same format as it came"
    q=dict(q); al=ok|fl
    if 'yx' in q:
        q['yx']=np.where(al[...,None],np.round(Y[...,1::-1]*8),0).astype('u2'); q['dz']=np.where(al,np.round((Y[...,2]-q['z'][:,None])*8),0).astype('i4'); fm=np.repeat(np.repeat(fl,2,0),2,1)
    else:
        q['pos_xyz_every4']=np.where(al[...,None],Y,-1).astype('f4'); fm=np.repeat(np.repeat(fl,4,0),4,1); H,W=q['mask'].shape; fm=np.pad(fm,((0,max(0,H-fm.shape[0])),(0,max(0,W-fm.shape[1]))),mode='edge')[:H,:W]; fm&=~q['mask']; q['mask']=q['mask']|fm
    np.savez_compressed(f,**q,filled=fl,filled_map=fm)
if __name__=='__main__':
    q,X,ok=load(sys.argv[1]); um=float(q['um']) if 'um' in q else 9.6; st=um*(8 if 'yx' in q else 16)/1000; Y,f,i=close(X,ok,st); save(sys.argv[2],q,Y,ok,f); print(sys.argv[1].split('/')[-1],i,'control (voxels):',control(X,ok,st))
