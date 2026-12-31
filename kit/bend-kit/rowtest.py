# test 3: are the rows of writing sharper along the fibres' own lines than along the page's? python3 rowtest.py <map> <bend.npz of the sheet> <bend.npz ... for the draws>
import sys,numpy as np,cv2; from scipy.ndimage import gaussian_filter1d as g1
def fld(f): b=np.load(f); return b['down'],float(b['mm_per_cell']),b
im=cv2.imread(sys.argv[1],-1).astype('f4'); D,mm,b=fld(sys.argv[2]); h,w=D.shape; k=np.isfinite(D); ink=np.clip(im/255.-.35,0,.5); mp=im>0
cy,cx=np.arange(h),np.arange(w); up=lambda F,a:cv2.remap(F.astype('f4'),((np.arange(im.shape[1],dtype='f4')+.5)/32-.5)[None].repeat(im.shape[0],0),((np.arange(im.shape[0],dtype='f4')+.5)/32-.5)[:,None].repeat(im.shape[1],1),a,borderMode=cv2.BORDER_REPLICATE)
def fill(F):
    from scipy.ndimage import distance_transform_edt as edt; i=edt(~np.isfinite(F),return_distances=False,return_indices=True); return F[tuple(i)]
Y=(np.arange(im.shape[0],dtype='f4')[:,None]+.5)/32*mm; dlt=lambda D:fill(D-np.arange(D.shape[0])[:,None]*mm); X=(np.arange(im.shape[1])+.5)/32*mm; L=float(sys.argv[sys.argv.index('-L')+1]) if '-L' in sys.argv else 60.; WN=[(a,a+L) for a in np.arange(0,X[-1]-L*.7,L/2)]
def sharp(corr):
    """spread of ink between lines of equal height, 0.25 mm apart, slow changes over 7 mm taken off, mean of the windows (weighted by their ink)"""
    v=Y+corr; o=[]; ws=[]
    for a,b_ in WN:
        s=np.s_[:,int(a/mm*32):int(b_/mm*32)]; m=mp[s]; q=np.floor((v[s][m]-v[s][m].min())/.25).astype(int); n=np.bincount(q); p=np.bincount(q,ink[s][m])/np.maximum(n,1); g=n>.25*np.median(n[n>0]); wt=g.astype(float); p=np.where(g,p,0); lo=lambda x,t:g1(x,t/.25); hi=lo(p,.5)/np.maximum(lo(wt,.5),1e-3)-lo(p,3.)/np.maximum(lo(wt,3.),1e-3); I=ink[s][m].mean(); o.append(np.sqrt((hi[g]**2).mean())/max(I,1e-4)); ws.append(I*m.sum())
    o=np.array(o); ws=np.array(ws); return (o*ws).sum()/ws.sum(),o
D0=dlt(D); own=up(D0,cv2.INTER_LINEAR); a,pa=sharp(own*0); c,pc=sharp(own); print('page rows',round(a,4),'fibre rows',round(c,4),'windows',[(int(x[0]),round(float(i),3),round(float(j),3)) for x,i,j in zip(WN,pa,pc)])
flat=lambda F:F-np.nanmean(F); rng=np.random.default_rng(0); F=[dlt(fld(f)[0]) for f in sys.argv[3:] if f.endswith('.npz')]; F=[x for x in F if x.shape[1]>30 and x.shape[0]>8]; N=[]
for t in range(200):
    # another place's bends, put on this sheet: a piece of any long sheet, turned round or not, as long as needed (mirrored end to end)
    x=F[rng.integers(len(F))]; x=np.pad(x,((0,max(0,h-x.shape[0])),(0,0)),mode='reflect') if x.shape[0]*2>h else cv2.resize(x,(x.shape[1],h));
    while x.shape[1]<2*w: x=np.concatenate([x,x[:,::-1]],1)
    s=rng.integers(3,x.shape[1]-w); x=x[:h,s:s+w]; x=x[:,::-1] if rng.random()<.5 else x; x=-x if rng.random()<.5 else x; N.append(sharp(up(x,cv2.INTER_LINEAR))[0])
N=np.array(N); print('with bends of other places: middle',N.mean().round(4),'95%',np.percentile(N,95).round(4),'best',N.max().round(4),'| as good as the own fibres:',(N>=c).mean())
