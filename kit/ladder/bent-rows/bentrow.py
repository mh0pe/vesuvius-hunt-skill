"""Use with three or more rows. Faint or sparse writing needs additional inspection.
For slopes above .36 mm per mm, turn the map level first. For spacings above 7 mm use steps=np.arange(4.4,9.01,.2).
Rows that follow the papyrus: finds rows that climb, sag or wave, and cuts them out straight.
python3 bentrow.py <mm per pixel> <v3.png> <v5.png> <out folder> [x0= x1= mm] [y0= y1= mm] [turn] [slope=slope.npy] [shuffles=200]
  maps: 0 = no papyrus, else ink. slope.npy: how the fibres climb (mm per mm, y down) on a grid laid evenly over the map (optional; the rows are then pulled towards it).
Writes rows.json (every row's height at each strip, x in the file), rows.png (picture), row_<k>.png (each row cut out straight, letters upright).
How: all rows of a sheet share one course d(x) with an even step s; d(x) is the path (dynamic programming over height and slope) on which the most ink lies on the rows and the least between them. Changing slope costs; then each row may leave the common course a little (up to a quarter of the step).
Freedom is paid for: the same marks, each moved to a height drawn by lot, get the same freedom ('shuffled'); 'bend' = how much better the bent course is than the best straight one, beside the same gain on shuffled marks.
It names no letter, and it doesn't show that rows are there: that is linespacing.py's question. Few marks: trust the slope of the fibres, not the bend."""
import sys,json,os,numpy as np,cv2
from scipy.ndimage import label,gaussian_filter1d as g1,map_coordinates as mc
C=.15; DX=13*C; DP=.08; SL=np.arange(-9,10)*.04; STEPS=np.arange(4.4,7.01,.2); COST=.10; PULL=.6     # coarse pixel, strip (1.95 mm = 13 coarse pixels), height step (mm), slopes, price of one slope step (.04) a strip, pull towards the fibres' slope
HAZE=.12
def coarse_all(a,mm):
    k=mm/C; ok=(a>0).astype('f4'); v=np.clip(a.astype('f4')/255-.25,0,None)*ok; n=(max(1,round(a.shape[1]*k)),max(1,round(a.shape[0]*k))); return cv2.resize(v,n,interpolation=cv2.INTER_AREA),cv2.resize(ok,n,interpolation=cv2.INTER_AREA)
def coarse(a,mm):
    "the coarse map without the haze under HAZE: lots() can't move haze, so the true map must not keep it either"
    v,ok=coarse_all(a,mm); return np.where(v>HAZE,v,0).astype('f4'),ok
def strips(v,ok):
    w=int(round(DX/C)); n=v.shape[1]//w; P=np.zeros((n,v.shape[0]),'f4'); O=np.zeros_like(P)
    for i in range(n): P[i]=v[:,i*w:i*w+w].sum(1); O[i]=ok[:,i*w:i*w+w].mean(1)
    P=np.sqrt(P)*(O>.3); m=(P*(O>.3)).sum(1)/np.maximum((O>.3).sum(1),1); return np.where(O>.3,P-m[:,None],0),O>.3
def energy(P,s):
    "ink on rows of step s less ink between them, for every strip and height of the first row"
    y=(np.arange(P.shape[1])+.5)*C; n=int(round(s/DP)); d=np.arange(n)*s/n; K=np.cos(2*np.pi*(y[None]-d[:,None])/s); return P@K.T/np.sqrt((P**2).sum()/max((np.abs(P).sum(1)>0).sum(),1)+1e-6)/np.sqrt(P.shape[1]/2)
def path(E,s,pull=None):
    n,m=E.shape; k=len(SL); sh=np.round(SL*DX/(s/m)).astype(int); T=np.full((n,m,k),-1e9); B=np.zeros((n,m,k),'i1'); T[0]=E[0][:,None]-(PULL*(SL-(pull[0] if pull is not None else 0))**2*(10 if pull is not None else 1))[None]
    for i in range(1,n):
        prev=T[i-1]; best=prev.copy(); b=np.zeros((m,k),'i1')
        for j in(-1,1):
            q=np.full((m,k),-1e9); q[:,max(0,-j):k-max(0,j)]=prev[:,max(0,j):k-max(0,-j)]-COST if False else prev[:,max(0,j):k+min(0,j)]-COST; u=q>best; best=np.where(u,q,best); b[u]=j
        for c in range(k): T[i,:,c]=np.roll(best[:,c],sh[c]); B[i,:,c]=np.roll(b[:,c],sh[c])
        T[i]+=E[i][:,None]-(PULL*(SL-(pull[i] if pull is not None else 0))**2*(10 if pull is not None else 1))[None]
    a,c=np.unravel_index(T[-1].argmax(),T[-1].shape); D=np.zeros(n); A=np.zeros(n); score=float(T[-1].max())
    for i in range(n-1,-1,-1):
        D[i]=a; A[i]=SL[c]; j=B[i,a,c]; a=(a-sh[c])%m; c=c+j
    d=D*s/m; o=np.zeros(n); o[0]=d[0]
    for i in range(1,n): z=d[i]-d[i-1]; o[i]=o[i-1]+(z-s*np.round((z-A[i]*DX)/s))       # unroll the step, so the course is continuous
    return score,o
def straight(E,s):
    n,m=E.shape; b=(-1e9,None)
    for q in np.arange(-.3,.301,.01):
        j=np.round(np.arange(n)*q*DX/(s/m)).astype(int); e=E[np.arange(n)[:,None],(np.arange(m)[None]+j[:,None])%m].sum(0)-PULL*n*q*q; i=int(e.argmax())
        if e[i]>b[0]: b=(float(e[i]),i*s/m+np.arange(n)*q*DX)
    return b
def fitpull(pull,n):
    "the fibres' slopes, one a strip; a list that is a little short or long is stretched to the map's strips, never read past its end"
    q=np.asarray(pull,float).ravel()
    if len(q)==n: return q
    if len(q)<2 or abs(len(q)-n)>max(2,.05*n): raise ValueError(f'{len(q)} slopes for {n} strips of {DX} mm')
    return np.interp((np.arange(n)+.5)/n,(np.arange(len(q))+.5)/len(q),q)
def course(P,pull=None,steps=STEPS):
    "the best step with its bent and its best straight course"
    R=[]
    if pull is not None:
        pull=fitpull(pull,len(P))
        if not np.isfinite(pull).all(): raise ValueError('a slope is missing (nan)')
    for s in steps:
        E=energy(P,s); a,o=path(E,s,pull); R.append((a,s,o)+straight(E,s))
    i=int(np.argmax([r[0] for r in R])); j=int(np.argmax([r[3] for r in R])); return dict(step=float(R[i][1]),bent=R[i][0],d=R[i][2],step_straight=float(R[j][1]),straight=R[j][3],d_straight=R[j][4])
def lots(v,ok,rng):
    "every mark to a height drawn by lot, in its own columns"
    l,n=label(v>HAZE); o=np.zeros_like(v); H=v.shape[0]; from scipy.ndimage import find_objects
    for i,s in enumerate(find_objects(l)):
        m=l[s]==i+1; h=m.shape[0]; good=ok[:,s[1]].mean(1)>.4; c=np.flatnonzero(np.convolve(good,np.ones(h),'valid')>=.8*h) if H>=h else []
        y=int(rng.choice(c)) if len(c) else s[0].start; o[y:y+h,s[1]]=np.maximum(o[y:y+h,s[1]],np.where(m,v[s],0))
    return o
def rows(v,ok,mm_h,c,free=.25):
    "each row's height at each strip: the common course and, where marks allow, up to a quarter step more"
    s,d=c['step'],c['d']; n=len(d); K=range(int(np.floor(-d.max()/s))-1,int(np.ceil((mm_h-d.min())/s))+2); w=int(round(DX/C)); Y=(np.arange(v.shape[0])+.5)*C; o=[]
    for k in K:
        y=d+k*s
        if ((y>-.3*s)&(y<mm_h+.3*s)).sum()<3: continue
        num=np.zeros(n); den=np.zeros(n)
        for i in range(n):
            t=np.abs(Y-y[i])<.5*s
            if t.any(): q=v[t,i*w:i*w+w].sum(1); num[i]=(q*(Y[t]-y[i])).sum(); den[i]=q.sum()
        r=g1(num,3,mode='constant')/(g1(den,3,mode='constant')+.6*np.median(den[den>0]) if (den>0).any() else 1); r=np.clip(r,-free*s,free*s); o.append(dict(k=int(k),y=(y+r),ink=den))
    o=[r for r in o if r['ink'].sum()>0]; return o
def analyse(a,mm,pull=None,shuffles=0,seed=0,steps=STEPS):
    v,ok=coarse(a,mm); P,_=strips(v,ok); c=course(P,pull,steps); c['gain']=c['bent']-c['straight']; z=[]
    for i in range(shuffles):
        q=course(strips(lots(v,ok,np.random.default_rng(seed+i)),ok)[0],pull,steps); z.append((q['bent'],q['straight'],q['bent']-q['straight']))
    if z: z=np.array(z); c.update(shuffled_bent_as_good=float((1+(z[:,0]>=c['bent']).sum())/(1+len(z))),shuffled_straight_as_good=float((1+(z[:,1]>=c['straight']).sum())/(1+len(z))),shuffled_gain_as_good=float((1+(z[:,2]>=c['gain']).sum())/(1+len(z))))
    c['x']=(np.arange(len(c['d']))+.5)*DX; c['rows']=rows(v,ok,a.shape[0]*mm,c); return c
def at(c,r,x): return np.interp(x,c['x'],r['y'])
def cut(a,mm,c,r,high=None,turnwith=True):
    "one row laid straight: along its course, letters upright to it (turnwith=False: only moved up and down)"
    h=high or 1.15*c['step']; x=np.arange(0,a.shape[1]*mm,mm); y=g1(at(c,r,x),2.5/mm); sl=np.gradient(y,mm); u=np.concatenate([[0],np.cumsum(np.hypot(1,sl)[1:]*mm)]) if turnwith else x; U=np.arange(0,u[-1],mm); X=np.interp(U,u,x); Y=np.interp(U,u,y); S=np.interp(U,u,sl); t=(np.arange(int(h/mm))-h/mm/2)*mm; L=np.hypot(1,S)
    if turnwith: xx=X[None]-t[:,None]*(S/L)[None]; yy=Y[None]+t[:,None]*(1/L)[None]
    else: xx=np.repeat(X[None],len(t),0); yy=Y[None]+t[:,None]
    f=a.astype('f4'); w=mc((a>0).astype('f4'),[yy/mm,xx/mm],order=1,cval=0); v=mc(f,[yy/mm,xx/mm],order=1,cval=0); return np.where(w>.5,np.clip(v/np.maximum(w,.5),1,255),0).astype('u1'),X
def load(f3,f5):
    a,b=cv2.imread(f3,0).astype('f4'),cv2.imread(f5,0).astype('f4'); return np.where((a>0)&(b>0),np.maximum((a+b)/2,1),0)
try:
    import fastrow as _f; _f.patch(sys.modules[__name__])      # ten times faster, same numbers; without numba the slow way runs
except Exception as e: print('slow path:',e)
if __name__=='__main__':
    A=[x for x in sys.argv[1:] if '=' not in x and x!='turn']; o=dict(x.split('=') for x in sys.argv[1:] if '=' in x); mm=float(A[0]); a=load(A[1],A[2]); out=A[3]; os.makedirs(out,exist_ok=True); a=a[::-1,::-1] if 'turn' in sys.argv else a
    x0,x1,y0,y1=[float(o.get(k,d)) for k,d in(('x0',0),('x1',a.shape[1]*mm),('y0',0),('y1',a.shape[0]*mm))]; a=a[int(y0/mm):int(y1/mm),int(x0/mm):int(x1/mm)]; pull=None
    if 'slope' in o: S=np.load(o['slope']); n=max(1,int(round(a.shape[1]*mm/C))//13); pull=np.interp((np.arange(n)+.5)/n,(np.arange(S.shape[1])+.5)/S.shape[1],np.nanmedian(S,0))
    c=analyse(a,mm,pull,int(o.get('shuffles',200)))
    json.dump(dict(map=[A[1],A[2]],mm=mm,x0=x0,y0=y0,turned='turn' in sys.argv,**{k:v for k,v in c.items() if isinstance(v,float)},x=(c['x']+x0).round(2).tolist(),rows=[dict(k=r['k'],y=(r['y']+y0).round(2).tolist()) for r in c['rows']]),open(out+'/rows.json','w'))
    g=cv2.cvtColor((255-np.clip((a-20)*1.25,0,235)).astype('u1'),cv2.COLOR_GRAY2BGR); g[a==0]=(250,250,250)
    for r in c['rows']: cv2.polylines(g,[np.stack([c['x']/mm,r['y']/mm],1).round().astype(np.int32)],False,(0,0,230),2); cv2.imwrite(f"{out}/row_{r['k']}.png",cut(a,mm,c,r)[0])
    cv2.imwrite(out+'/rows.png',g); print({k:round(v,3) for k,v in c.items() if isinstance(v,float)},len(c['rows']),'rows')
