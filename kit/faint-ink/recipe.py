# Cutoffs set by each surface's own back, strong strokes grown along their faint parts. Frozen 24 December 2026, 07:29 UTC. Settings chosen on PHerc. 814 only.
# from recipe import treat;  F,B = treat(v3_written,v5_written,v3_back,v5_back)   maps as saved: 0 = no papyrus, else 1 + 254 x score, one pixel = 4 voxels (about 37.5 um); both sides on the same pixels
# each result: z (units of the own back), ink (the "1%" setting), faint (the "2%" setting), seed
import numpy as np,cv2
MM=.03746; HI,LO,LO2=12.133,4.112,2.4435; EPS=.02
def logit(a): a=np.clip(a,EPS,1-EPS); return np.log(a/(1-a)).astype('f4')
def lines(Z,P,length=1.0,width=.5,n=16):
    s=width/2.35/MM; h=int((length/2+width)/MM)+2; yy,xx=np.mgrid[-h:h+1,-h:h+1].astype('f4'); z=np.where(P,Z,0).astype('f4'); p=P.astype('f4'); best=np.full(Z.shape,-9,'f4')
    for k in range(n):
        t=np.pi*k/n; u=xx*np.cos(t)+yy*np.sin(t); v=-xx*np.sin(t)+yy*np.cos(t); al=1/(1+np.exp((np.abs(u)-length/2/MM)/1.0)); c=al*np.exp(-v*v/2/s/s); b=al*(np.exp(-(np.abs(v)-width*1.35/MM)**2/2/(s*.9)**2)); c/=c.sum(); b/=b.sum()
        f=lambda K: cv2.filter2D(z,-1,K,borderType=cv2.BORDER_CONSTANT)/np.maximum(cv2.filter2D(p,-1,K,borderType=cv2.BORDER_CONSTANT),.35)
        best=np.maximum(best,f(c)-.5*f(b))
    return np.where(P,best,-9)
def grow(S,hi,lo):
    n,l,st,_=cv2.connectedComponentsWithStats((S>=hi).astype('u1'),connectivity=8); k=st[:,4]*MM*MM>=.05; k[0]=False; seed=k[l]
    n,l=cv2.connectedComponents((S>=lo).astype('u1'),connectivity=8); k=np.zeros(n,bool); k[np.unique(l[seed])]=True; k[0]=False; return k[l],seed
def treat(a3,a5,b3,b5):
    P=(a3>0)&(a5>0)&(b3>0)&(b5>0); sc=lambda a: (a.astype('f4')-1)/254; out=[]; L=[(logit(sc(x))+logit(sc(y)))/2 for x,y in ((a3,a5),(b3,b5))]; L=[np.where(P,x,-9) for x in L]; G=[lines(np.where(P,x,0),P) for x in L]
    u=[(float(np.median(v[1][P])),float(v[1][P].std())) for v in (L,G)]
    for i in (0,1):
        z=np.where(P,(L[i]-u[0][0])/u[0][1]+(G[i]-u[1][0])/u[1][1],-9).astype('f4'); ink,seed=grow(z,HI,LO); fa,_=grow(z,HI,LO2); out.append(dict(z=z,ink=ink,faint=fa,seed=seed,P=P,units=u))
    return out
