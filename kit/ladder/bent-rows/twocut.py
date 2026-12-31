"""Rows along the bent papyrus from two ink cutoffs added up ('usual' and 'own'), with the sheet's strength. Ladder task, 24 December 2026.
  python3 twocut.py <mm per pixel> <v3.png> <v5.png> [shuffles=99] [back=v3back.png,v5back.png]
run(a,mm,back=None,shuffles=99,steps=STEPS,pull=None) -> course (as bentrow.py gives it; rows with bentrow.rows(r['v'],r['ok'],height_mm,r['course'])), as_good (shuffles that do as well), z (strength).
a: mean of both readers, 1..255, 0 = no papyrus. Rows count on a written side at as_good <= .05 AND z >= 4 on a window of about 80 mm, with the back quiet."""
import os,sys,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import bestcut as C; from scipy.ndimage import label,find_objects
B=C.B; STEPS=C.STEPS
def lots(v,v2,ok,rng):
    "every mark, taken from both cutoffs together, to one new height in both"
    l,n=label(np.maximum(v,v2)>B.HAZE); o,o2=np.zeros_like(v),np.zeros_like(v2); H=v.shape[0]
    for i,s in enumerate(find_objects(l)):
        m=l[s]==i+1; h=m.shape[0]; good=ok[:,s[1]].mean(1)>.4; c=np.flatnonzero(np.convolve(good,np.ones(h),'valid')>=.8*h) if H>=h else []
        y=int(rng.choice(c)) if len(c) else s[0].start; o[y:y+h,s[1]]=np.maximum(o[y:y+h,s[1]],np.where(m,v[s],0)); o2[y:y+h,s[1]]=np.maximum(o2[y:y+h,s[1]],np.where(m,v2[s],0))
    return o,o2
def course(v,v2,ok,steps,pull=None):
    P,P2=B.strips(v,ok)[0],B.strips(v2,ok)[0]; b=(-1e9,)
    if pull is not None: pull=B.fitpull(pull,len(P))
    for s in steps:
        a,d=B.path((B.energy(P,s)+B.energy(P2,s))/2,s,pull)
        if a>b[0]: b=(a,s,d)
    return dict(step=float(b[1]),d=b[2],bent=float(b[0]),x=(np.arange(len(b[2]))+.5)*B.DX)
def run(a,mm,back=None,shuffles=99,seed=0,steps=STEPS,pull=None):
    v,ok=C.evidence(a,mm,'usual'); v2,_=C.evidence(a,mm,'own',back)
    if (np.maximum(v,v2)>B.HAZE).sum()*B.C**2<1.: return None
    c=course(v,v2,ok,steps,pull); T=np.array([course(*lots(v,v2,ok,np.random.default_rng(seed+j)),ok,steps,pull)['bent'] for j in range(shuffles)])
    return dict(course=c,step=c['step'],as_good=float((1+(T>=c['bent']).sum())/(shuffles+1)),z=float((c['bent']-T.mean())/(T.std()+1e-6)),v=v,ok=ok)
if __name__=='__main__':
    A=[x for x in sys.argv[1:] if '=' not in x]; o=dict(x.split('=') for x in sys.argv[1:] if '=' in x); b=B.load(*o['back'].split(',')) if 'back' in o else None; n=int(o.get('shuffles',99)); f=B.load(A[1],A[2])
    for nm,a in (('written',f),('back',b)):
        if a is None: continue
        r=run(a,float(A[0]),b if nm=='written' else None,n); print(nm,'step',round(r['step'],1),'shuffles as good',r['as_good'],'strength',round(r['z'],1)) if r else print(nm,'too little ink')
