# how much slope and stretch is left on a flat sheet, and where every place lies on the straightened papyrus. Makes <sheet>_bend.npz from the directions slope.py read and from the sheet itself.
# make: python3 bend.py <folder of flat sheets> <folder of _dir.npz> <out folder> [sheets, comma]
import sys,os,csv,glob,numpy as np,cv2,warnings; import scipy.sparse as sp; from scipy.sparse.linalg import splu; from scipy.ndimage import gaussian_filter as G; warnings.simplefilter('ignore')
def lsq(eq,k):
    h,w=k.shape; I=-np.ones((h,w),int); I[k]=np.arange(k.sum()); n=k.sum(); R=[];C=[];V=[];B=[];W=[]; m=0
    # differences on the four corners of cells: forward and backward, so that nothing hangs loose
    for (sy,sx) in ((0,0),(0,1),(1,0),(1,1)):
        ky=np.zeros_like(k); kx=np.zeros_like(k); jy=np.zeros_like(I); jx=np.zeros_like(I)
        if sx: kx[:,:-1]=k[:,1:]; jx[:,:-1]=I[:,1:]
        else: kx[:,1:]=k[:,:-1]; jx[:,1:]=I[:,:-1]
        if sy: ky[:-1]=k[1:]; jy[:-1]=I[1:]
        else: ky[1:]=k[:-1]; jy[1:]=I[:-1]
        g=k&kx&ky; i=I[g]; a_=jx[g]; b_=jy[g]; qx=1. if sx else -1.; qy=1. if sy else -1.
        for a,b,c,wt in eq:
            a,b,c,wt=(np.broadcast_to(z,k.shape)[g] for z in (a,b,c,wt)); r=np.arange(m,m+len(i)); m+=len(i); R+=[r,r,r]; C+=[a_,b_,i]; V+=[a*qx,b*qy,-a*qx-b*qy]; B.append(c); W.append(wt)
    A=sp.csr_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),(m,n)); B=np.concatenate(B); W=np.concatenate(W); D=sp.diags(W); M=(A.T@D@A+sp.identity(n)*1e-7).tocsc(); f=splu(M,permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0.).solve(A.T@(W*B)); o=np.full((h,w),np.nan); o[k]=f; return o,(A@f-B),W
def geometry(f,cell):
    """papyrus length for a page length of 1, along the rows and down the columns, a cell"""
    from flat import read
    V,ok=read(f)[:2]; H,W=ok.shape; h,w=-(-H//cell),-(-W//cell); b=lambda a:cv2.blur(a.astype('f4'),(5,5),borderType=cv2.BORDER_CONSTANT); c=V[ok].mean(0); wt=b(ok); P=np.where((wt>.99)[...,None],np.stack([b(np.where(ok,V[...,i]-c[i],0)) for i in range(3)],-1),np.nan); O=[]
    for ax in (1,0):
        d=np.full((H,W),np.nan,'f4'); L=np.linalg.norm(P[:,16:]-P[:,:-16],axis=-1) if ax==1 else np.linalg.norm(P[16:]-P[:-16],axis=-1); L=np.linalg.norm(P[:,4:]-P[:,:-4],axis=-1)/32 if ax==1 else np.linalg.norm(P[4:]-P[:-4],axis=-1)/32
        if ax==1: d[:,2:-2]=L
        else: d[2:-2]=L
        d[(d<.5)|(d>2)]=np.nan; g=np.pad(d,((0,h*cell-H),(0,w*cell-W)),constant_values=np.nan).reshape(h,cell,w,cell); O.append(np.nanmedian(g,(1,3)))
    a=np.pad(ok,((0,h*cell-H),(0,w*cell-W))).reshape(h,cell,w,cell).mean((1,3)); return O[0],O[1],a
def fields(q,sx,sy,area,cell,rounds=4):
    from dirfield import est
    S,cl=est(q['hist'],0); L,cu=est(q['hist'],90); k=area>.25; w0=np.where(k,np.clip(cl-.15,0,1),0); w1=np.where(k,np.clip(cu-.15,0,1),0); mm=cell*q['step']*float(q['um'])/1e3; sx_,sy_=np.where(np.isfinite(sx),sx,1.),np.where(np.isfinite(sy),sy,1.)
    # smooth first guess that single wrong readings can't pull: medians of neighbours, then readings again near it
    def robust(a,w):
        m=np.where(w>0,a,np.nan); p=np.pad(m,3,constant_values=np.nan); z=np.lib.stride_tricks.sliding_window_view(p,(7,7)).reshape(*a.shape,-1); return np.nanmedian(z,-1)
    g0=robust(S,w0); g1=robust(L,w1); g1=np.where(np.isfinite(g1),g1,g0); S,cl=est(q['hist'],0,R=7,prior=g0); L,cu=est(q['hist'],90,R=7,prior=g1); w0=np.where(k,np.clip(cl-.15,0,1),0)*np.exp(-(np.nan_to_num(S-g0)/5)**2); w1=np.where(k,np.clip(cu-.15,0,1),0)*np.exp(-(np.nan_to_num(L-g1)/5)**2)
    t=np.radians(np.nan_to_num(S));
    v,_,_=lsq([(np.cos(t),-np.sin(t),0.,30*w0/sy_**2),(0.,1.,sy_*mm,.3/mm**0),(1.,0.,0.,.02)],k)
    sl=np.degrees(np.arctan2(grad(v,k)[1],grad(v,k)[0])) # slope of the solved level lines
    p=np.radians(np.where(w1>.02,np.nan_to_num(L),np.nan_to_num(sl))); wu=np.where(w1>.02,w1,.05)*30
    u,_,_=lsq([(np.sin(p),np.cos(p),0.,wu/sx_**2),(1.,0.,sx_*mm,1.),(0.,1.,0.,.02)],k)
    gu=grad(u,k); le=np.degrees(np.arctan2(-gu[0],gu[1])); return dict(slope=sl,lean=le,down=v,along=u,read_slope=np.where(w0>.02,S,np.nan),read_lean=np.where(w1>.02,L,np.nan),clear=cl,clear_upright=cu,mm=mm)
def grad(f,k):
    d=np.full(f.shape,np.nan); e=d.copy(); d[1:-1]=(f[2:]-f[:-2])/2; e[:,1:-1]=(f[:,2:]-f[:,:-2])/2
    for a,ax in ((d,0),(e,1)):
        fw=np.full(f.shape,np.nan); bw=fw.copy()
        if ax==0: fw[:-1]=f[1:]-f[:-1]; bw[1:]=f[1:]-f[:-1]
        else: fw[:,:-1]=f[:,1:]-f[:,:-1]; bw[:,1:]=f[:,1:]-f[:,:-1]
        a[:]=np.where(np.isfinite(a),a,np.where(np.isfinite(fw),fw,bw))
    return d,e
def make(f,d,out):
    q=np.load(d); cell=int(q['cell']); sx,sy,a=geometry(f,cell); h=min(a.shape[0],q['hist'].shape[0]); r=fields(q,sx,sy,a,cell); k=a>.25; one=lambda x:np.where(k,x,np.nan).astype('f4')
    for n in ('down','along'): r[n]=r[n]-np.nanmin(r[n])
    np.savez_compressed(out,cell=cell,mm_per_cell=r.pop('mm'),um=q['um'],stretch_along=one(sx),stretch_down=one(sy),area=a.astype('f4'),**{n:one(x) for n,x in r.items()}); return r,sx,sy,a
if __name__=='__main__':
    fo,di,out=sys.argv[1:4]; os.makedirs(out,exist_ok=True); want=sys.argv[4].split(',') if len(sys.argv)>4 else None; T=[]
    for row in csv.DictReader(open(fo+'/SHEETS.csv')):
        s=row['sheet']; d=f'{di}/{s}_dir.npz'
        if (want and s.split('_')[1] not in want) or not os.path.exists(d): continue
        r,sx,sy,a=make(f'{fo}/{s}_pos.npz',d,f'{out}/{s}_bend.npz'); k=(a>.25); sl,le,rs,rl=(r[n][k] for n in ('slope','lean','read_slope','read_lean')); res=np.abs(rs-sl); mm=int(np.load(d)['step'])*float(np.load(d)['um'])*16/1e3
        yy=np.arange(a.shape[0])[:,None]*mm; dv=np.where(k,r['down']-yy,np.nan); rise=np.nanmax(np.nanmedian(dv,0))-np.nanmin(np.nanmedian(dv,0)); q=lambda x,p:np.nanpercentile(x,p) if np.isfinite(x).any() else np.nan
        T.append([s,row['papyrus_cm2'],round(float(np.isfinite(rs).mean()),2),*[round(float(x),1) for x in (np.nanmedian(np.abs(sl)),q(np.abs(sl),90),np.nanmedian(np.abs(le)),q(np.abs(le),90),np.nanmedian(np.abs(le-sl)),q(np.abs(le-sl),90),rise,np.nanmedian(res))],*[round(float(q(x[k],p)),3) for x in (sx,sy) for p in (5,50,95)]]); print(*T[-1],flush=True)
    w=csv.writer(open(out+'/BEND.csv' if not want else out+'/BEND-some.csv','w')); w.writerow('sheet,papyrus_cm2,share_with_clear_level_fibres,slope_middle_deg,slope_90_deg,lean_middle_deg,lean_90_deg,off_square_middle_deg,off_square_90_deg,row_wanders_mm,left_unexplained_deg,stretch_along_5,stretch_along_50,stretch_along_95,stretch_down_5,stretch_down_50,stretch_down_95'.split(',')); w.writerows(T)
