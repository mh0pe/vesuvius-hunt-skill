"""Bent rows at four ink cutoffs, the choice paid for. bestcut.run(a,mm,back=None,shuffles=99) -> the best cutoff, its course, and how many shuffles do as well when each of them may choose its cutoff too.
  python3 bestcut.py <mm per pixel> <v3.png> <v5.png> [shuffles=99] [back=v3back.png,v5back.png] [x0= x1= y0= y1= in mm]   prints the strength in front and on the back
a: mean of both readers, 1..255, 0 = no papyrus. Cutoffs (CUTS): 'usual' = what bentrow.py does (ink above .25 counts by its strength); '.50', '.44' = marks of the mean map; '.30' and '.15' are out (24 December, 19:27 and 19:12 UTC): bare papyrus itself stands at .26 to .31 on our maps, so they mark a third to a half of it; 'own' = how far each point stands above the papyrus round it, in units of the map's own scatter (of the back's, where a back is given).
A cutoff that marks a quarter of a face's papyrus or more, where bare papyrus itself stands at .8 of the cutoff or higher, doesn't count on that face (r['left_out'] names it).
Every cutoff's score is set against the shuffles at that same cutoff (score less their mean, over their spread); the best of these counts, for the map and for every shuffle alike."""
import os,sys,numpy as np,cv2; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import bentrow as B,fastrow; fastrow.patch(B)
from scipy.ndimage import gaussian_filter as gf
B_LIMIT=.12; FULL=.25; CUTS=('usual','.50','.44','own'); STEPS=np.arange(4.4,9.01,.2)
def logit(p): p=np.clip(p,.004,.996); return np.log(p/(1-p))
def evidence(a,mm,cut,back=None):
    ok=a>0; p=np.where(ok,(a.astype('f4')-1)/254,0); k=mm/B.C; n=(max(1,round(a.shape[1]*k)),max(1,round(a.shape[0]*k))); rs=lambda z: cv2.resize(z.astype('f4'),n,interpolation=cv2.INTER_AREA); O=rs(ok)
    if cut=='usual': v=np.clip(p-.25,0,None)
    elif cut=='own':
        z=lambda q,o: (lambda f,w: np.where(o,f-gf(f,4/mm)/np.maximum(gf(w,4/mm),.05),0))(np.where(o,logit(q),0),o.astype('f4'))
        d=z(p,ok); s=d[ok].std()
        if back is not None: bo=back>0; s=z(np.where(bo,(back.astype('f4')-1)/254,0),bo)[bo].std()
        v=np.clip(d/max(s,.05)-1.,0,4)/4
    else: v=((p>=float(cut))&ok)*.75
    v=rs(np.where(ok,v,0)); return np.where(v>B_LIMIT,v,0).astype('f4'),O        # the haze below the limit goes out of the true map too, because lots() doesn't move it (found by 175A's hunt, 18:55 UTC)
def run(a,mm,back=None,shuffles=99,seed=0,cuts=CUTS,steps=STEPS,pull=None):
    g_=a[a>0]; mid=float(np.percentile(g_,25)-1)/254 if len(g_) else 0.; R={}; out=[]; T=np.full((len(cuts),shuffles+1),np.nan)
    for i,c in enumerate(cuts):
        v,ok=evidence(a,mm,c,back)
        if (v>B_LIMIT).sum()>=FULL*max(1,(ok>.5).sum()) and mid>=.8*({'usual':.37,'own':9.}[c] if c in ('usual','own') else float(c)): out.append(c); continue       # it marks a quarter of the papyrus or more AND bare papyrus itself (the 25th percentile) stands at .8 of the cutoff or higher: that is papyrus, not ink (another hunt's rule, 19:24 UTC, 24 December; the second half since 19:27: on dense writing with a clean ground a quarter can be ink, 343's j14)
        if (v>.12).sum()*B.C**2<1.: continue
        P,_=B.strips(v,ok); R[c]=B.course(P,pull,steps); T[i,0]=R[c]['bent']
        for j in range(shuffles): T[i,j+1]=B.course(B.strips(B.lots(v,ok,np.random.default_rng(seed+j)),ok)[0],pull,steps)['bent']
    use=[i for i in range(len(cuts)) if np.isfinite(T[i,0])]
    if not use: return None if not out else dict(cut=None,course=None,step=np.nan,as_good=1.,each={},z={},all={},left_out=out)
    Z=(T[use]-T[use][:,1:].mean(1,keepdims=True))/(T[use][:,1:].std(1,keepdims=True)+1e-6); Z=np.where(T[use][:,1:].std(1,keepdims=True)<.02,-9,Z); m=Z.max(0); b=int(Z[:,0].argmax()); each={cuts[u]:float((1+(T[u,1:]>=T[u,0]).sum())/(shuffles+1)) for u in use}
    c=R[cuts[use[b]]]; return dict(cut=cuts[use[b]],course=c,step=c['step'],as_good=float((1+(m[1:]>=m[0]).sum())/(shuffles+1)),each=each,z=dict(zip([cuts[u] for u in use],Z[:,0].round(2).tolist())),all={cuts[u]:R[cuts[u]] for u in use},left_out=out)
if __name__=='__main__':
    A=[x for x in sys.argv[1:] if '=' not in x]; o=dict(x.split('=') for x in sys.argv[1:] if '=' in x); mm=float(A[0]); a=B.load(A[1],A[2]); b=B.load(*o['back'].split(',')) if 'back' in o else None; n=int(o.get('shuffles',99))
    h=lambda q:q if q is None else q[int(float(o.get('y0',0))/mm):int(float(o.get('y1',1e6))/mm),int(float(o.get('x0',0))/mm):int(float(o.get('x1',1e6))/mm)]; a,b=h(a),h(b)
    if a.shape[1]*mm>82: print('NOTE: wider than 80 mm; the mark of 5 was measured on windows of at most 80 mm: give x0= and x1= in mm')
    for nm,p,q in (('front',a,b),('back',b,a)):
        if p is None: continue
        r=run(p,mm,q if nm=='front' else None,n); print(nm,'strength',max(r['z'].values()),'line distance',round(float(r['step']),1),'best cutoff',r['cut'],'shuffles as good',r['as_good'],'| each cutoff',r['z'],'left out',r['left_out']) if r and r['z'] else print(nm,'too little ink at any cutoff, or every cutoff left out',r and r['left_out'])
