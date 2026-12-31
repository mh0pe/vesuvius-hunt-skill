"""Does a traced surface stay on one layer of papyrus under a row, word or title? Uses the approved CT alias and chunk scope.
  python3 onelayer.py <positions.npz> <scan alias> x0,x1,y0,y1 [out.png]
positions: a whole sheet's *_pos.npz (yx, z, dz) or a piece with pos_xyz_every4 and mask. The window in mm of the sheet, at most about 40 x 8 mm (a row): wider ones take long.
Prints: 'one layer' = a single run of papyrus, air on both sides, goes on under the whole window; 'jump' = the surface lies on two layers that lie one above the other; 'broken' or 'open' = pressed together or torn: can't tell from this.
With each 4 mm: the share of the surface that lies on the longest layer. A row counts as on one sheet where that share stays high from sign to sign."""
import sys,os,json,time; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); from layers import *
pos,scan,win=sys.argv[1:4]
sc=Scan(scan)
q=np.load(pos)
um=float(q['um']) if 'um' in q.files else sc.um
if not np.isclose(um,sc.um,rtol=.001):
    raise ValueError("Geometry pitch differs from the approved base level")
if 'yx' in q.files: st=int(q['step']) if 'step' in q.files else 8; z=np.repeat(q['z'][:,None],q['yx'].shape[1],1)+q['dz']/8.; P=np.concatenate([z[...,None],q['yx']/8.],-1).astype('f4'); ok=q['yx'][...,0]>0
else: st=16; P=q['pos_xyz_every4'][...,::-1].astype('f4'); ok=np.isfinite(P).all(-1)&(P>0).all(-1); m=q['mask'][::4,::4][:P.shape[0],:P.shape[1]]>0; ok[:m.shape[0],:m.shape[1]]&=m
P[~ok]=np.nan; g=st*um/1000; x0,x1,y0,y1=[float(v)/g for v in win.split(',')]; r0,r1,c0,c1=max(int(y0),0),min(int(np.ceil(y1)),ok.shape[0]),max(int(x0),0),min(int(np.ceil(x1)),ok.shape[1]); t=time.time(); S=smooth(P[r0:r1,c0:c1]); k=np.isfinite(S[...,0]); print(f'papyrus traced in the window {k.mean():.2f}, one step {g:.4f} mm')
with TP(32) as ex: A,off,n=sc.box(S[k],45,ex)
for i in range(3): x=S[...,i]; x[~k]=x[tuple(ndi.distance_transform_edt(~k,return_distances=False,return_indices=True))][~k]
BL=block(A,off,S,normals(S)); m=BL.mean((0,1))
if m[(D>=2)&(D<=8)].mean()<=m[(D>=-8)&(D<=-2)].mean(): BL=BL[...,::-1].copy()      # papyrus on the + side of the surface
R=(np.arange(BL.shape[0])/4).round().astype(int); C=(np.arange(BL.shape[1])/4).round().astype(int); on=k[R][:,C]; BL[~on]=0; j=judge(BL)[0]; a,L,s1,e1=alone(BL); v,c=np.unique(L[L>=0],return_counts=True); G=L==v[c.argmax()] if len(v) else L>9**9; w=int(4/g*4)
print('two-layer test:',j['verdict'],'| longest layer',j['main'],'of the window, spans',j.get('main spans'),'| jumps',j['jumps']); print('the lone layer under the surface:',a); print('share on the longest layer, every 4 mm:',[round(float(G[:,u:u+w][on[:,u:u+w]].mean()),2) if on[:,u:u+w].any() else None for u in range(0,G.shape[1]-w//2,w)],f'| {n} blocks of the scan, {time.time()-t:.0f} s')
if len(sys.argv)>4:
    import cv2; X=np.clip(ndi.gaussian_filter(BL,(.8,.5,.3))/np.percentile(BL,99.5)*255,0,255).astype('u1'); O=[]
    for y in np.linspace(X.shape[0]*.1,X.shape[0]*.9,6).astype(int): u=cv2.cvtColor(cv2.resize(X[y].T,(1400,170),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR); cv2.line(u,(0,86),(1400,86),(0,0,255),1); O+=[u,np.full((6,1400,3),255,'u1')]
    cv2.imwrite(sys.argv[4],np.vstack(O)); print('six cuts through the sheet, the surface in red:',sys.argv[4])
