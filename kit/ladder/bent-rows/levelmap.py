"""Lay a map level along the sheet's own course, so that every program that takes rows as straight works on it unchanged.
  import levelmap as LM; q=LM.level(a,mm)        a: ink 1..255, 0 = no papyrus (mean of both readers is fine). q['maps'][0] = the level map; q['back'](x,y) = its pixel in the old map
  LM.level(a,mm,others=[v3,v5,back,...]) lays the same course on other maps of the same frame.
  q['v0']: on the level map row k (rows of bentrow) stands at height k*step - v0 (mm)
  LM.course(a,mm)    only the course: x (mm), y of the first row (mm), step (mm)
How: bentrow.py's course (one bend for all rows of the sheet); each row's band is laid straight, letters upright to the row; between two bands nothing is lost but up to .3 mm may be skipped or shown twice.
A shuffle must get its own course: level(shuffled map). Never use one map's course for its own shuffles, that would favour the real one."""
import os,sys,numpy as np,cv2; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import bentrow as B,fastrow; fastrow.patch(B)
from scipy.ndimage import gaussian_filter1d as g1
STEPS=np.arange(4.4,9.01,.2)
def course(a,mm,pull=None,steps=STEPS):
    v,ok=B.coarse(a.astype('f4'),mm); P,_=B.strips(v,ok); c=B.course(P,pull,steps); return (np.arange(len(c['d']))+.5)*B.DX,c['d'],c['step'],c
def level(a,mm,others=(),pull=None,steps=STEPS,c=None):
    X,d,s,c=c or course(a,mm,pull,steps); h,w=a.shape; x=np.arange(w)*mm; y=g1(np.interp(x,X,d),2./mm,mode='nearest'); sl=np.gradient(y,mm); u=np.concatenate([[0],np.cumsum(np.hypot(1,sl)[1:]*mm)]); U=np.arange(0,u[-1],mm)
    Xx=np.interp(U,u,x); Yy=np.interp(U,u,y); S=np.interp(U,u,sl); L=np.hypot(1,S); y0=Yy.min(); lo=int(np.floor((0-Yy.max())/s))-1; hi=int(np.ceil((h*mm-Yy.min())/s))+1
    V=np.arange(lo*s-s/2,hi*s+s/2,mm); k=np.round(V/s); t=V-k*s
    mx=((Xx[None]-t[:,None]*(S/L)[None])/mm).astype('f4'); my=((Yy[None]+(k*s)[:,None]+t[:,None]*(1/L)[None])/mm).astype('f4'); i=np.flatnonzero(((my>=0)&(my<h)).any(1)); mx,my=mx[i[0]:i[-1]+1],my[i[0]:i[-1]+1]
    def lay(m):
        f=m.astype('f4'); p=cv2.remap((f>0).astype('f4'),mx,my,cv2.INTER_LINEAR,borderValue=0); v=cv2.remap(f,mx,my,cv2.INTER_LINEAR,borderValue=0); return np.where(p>.5,v/np.maximum(p,.5),0).astype('f4')
    return dict(maps=[lay(m) for m in (a,)+tuple(others)],back=lambda px,py:(mx[int(py),int(px)],my[int(py),int(px)]),mx=mx,my=my,step=s,v0=float(V[i[0]]),course=(X,d),bend=float(np.ptp(d)),steepest=float(np.abs(sl).max()),c=c)
if __name__=='__main__':
    mm=float(sys.argv[1]); a=B.load(sys.argv[2],sys.argv[3]); q=level(a,mm); cv2.imwrite(sys.argv[4],q['maps'][0].clip(0,255).astype('u1')); print('step',round(q['step'],1),'mm; rise and fall',round(q['bend'],1),'mm; steepest',round(np.degrees(np.arctan(q['steepest'])),1),'degrees')
