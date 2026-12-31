"""Scribes' signs on one ink map: paragraph lines (paragraphoi), forked ones, line-end dashes and marks alone in a margin.
  hits = find(q, ok, mm)     q: ink 0..255 (128 = 0.5; mean of Reader V3 and V5), read the right way round; ok: papyrus; mm: mm a pixel
Every hit: x0,x1,y0,y1 (px of the map given), len, thick, kind ('paragraph line' or 'line-end dash'), points (0..1 each) and score = their product^(1/n).
A hit is a place to look at, not a sign."""
import sys,os,numpy as np,cv2
from scipy.ndimage import label
P=.05   # working grid, mm a pixel
def _line(n,a):
    k=np.zeros((n,n),np.uint8); c=n//2; dx=np.cos(np.radians(a))*c; dy=np.sin(np.radians(a))*c; cv2.line(k,(int(round(c-dx)),int(round(c-dy))),(int(round(c+dx)),int(round(c+dy))),1,1); return k
KER=[_line(int(1.8/P)|1,a) for a in range(-12,13,3)]
def ramp(v,a,b): return float(np.clip((v-a)/(b-a),0,1))      # 0 at a, 1 at b (a may be larger than b)
class Box:
    def __init__(s,m): s.S=cv2.integral(m.astype(np.float32),sdepth=cv2.CV_64F); s.H,s.W=m.shape
    def __call__(s,y0,y1,x0,x1):
        y0,y1,x0,x1=[int(round(v)) for v in (y0,y1,x0,x1)]; y0=min(max(y0,0),s.H);y1=min(max(y1,0),s.H);x0=min(max(x0,0),s.W);x1=min(max(x1,0),s.W)
        return s.S[y1,x1]-s.S[y0,x1]-s.S[y1,x0]+s.S[y0,x0] if y1>y0 and x1>x0 else 0.
def find(q,ok,mm,keep=.0,levels=(116,150,185)):
    """the same at three ink levels (a sign that touches a letter at one level stands free at a higher one); the best of overlapping hits is kept"""
    A=sorted([h for t in levels for h in _find(q,ok,mm,keep,t)],key=lambda h:-h['score']); R=[]
    for h in A:
        if not any(h['kind']==k['kind'] and min(h['x1'],k['x1'])-max(h['x0'],k['x0'])>.4*min(h['x1']-h['x0'],k['x1']-k['x0']) and abs(h['y0']+h['y1']-k['y0']-k['y1'])*mm/2<.8 for k in R): R.append(h)
    return R
def _find(q,ok,mm,keep,thr):
    f=mm/P; H,W=q.shape; size=(max(1,int(round(W*f))),max(1,int(round(H*f)))); g=cv2.resize(q.astype(np.float32),size,interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_LINEAR); k=cv2.resize(ok.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0
    m=((g>=thr)&k).astype(np.uint8); o=np.zeros_like(m)
    for K in KER: o|=cv2.morphologyEx(m,cv2.MORPH_OPEN,K)
    o=cv2.morphologyEx(o,cv2.MORPH_CLOSE,np.ones((3,7),np.uint8))&m; n,L,st,ce=cv2.connectedComponentsWithStats(o,connectivity=8); I=Box((g>=128)&k); K_=Box(k); R=[]
    for i in range(1,n):
        x,y,w,h,_=st[i]
        if not 1.9<=w*P<=10 or h*P>2.6: continue
        b=L[y:y+h,x:x+w]==i; th=b.sum(0); t=float(np.median(th))*P
        if not .2<=t<=1.35: continue
        cols=np.arange(w); has=th>0; top=np.where(has,b.argmax(0),0)+y; bot=np.where(has,h-1-b[::-1].argmax(0),0)+y; e=max(1,w//8); mid=(top+bot)/2; a,c=np.polyfit(cols[has],mid[has],1); bend=float(np.sqrt(np.mean((mid[has]-a*cols[has]-c)**2)))*P; ang=float(np.degrees(np.arctan(a)))
        # distance from the bar to the next ink above and below, each column (up to 4 mm)
        r=int(4/P); g0=2; up=[];dn=[]
        for j in cols[has][e:-e or None]:
            u=m[max(0,top[j]-g0-r):max(0,top[j]-g0),x+j][::-1]; d=m[bot[j]+1+g0:bot[j]+1+g0+r,x+j]; up.append((u.argmax() if u.any() else r)*P); dn.append((d.argmax() if d.any() else r)*P)
        # strokes that hang on the bar: ink that starts within .3 mm of it and runs on for 1.5 mm or more, in at least .3 mm of columns
        q3=int(.3/P); q15=int(1.5/P); sd=su=0
        for j in cols[has]:
            d=m[bot[j]+1:bot[j]+1+q3+q15,x+j]; u=m[max(0,top[j]-q3-q15):top[j],x+j][::-1]
            sd+=len(d)==q3+q15 and d[q3:].mean()>.85 and d[:q3].any(); su+=len(u)==q3+q15 and u[q3:].mean()>.85 and u[:q3].any()
        hang=(ramp(sd*P,.6,.2)*.65+.35)*(ramp(su*P,.8,.3)*.4+.6)
        y0_,y1_,x0_,x1_=max(0,y-int(6/P)),y+h+int(6/P),max(0,x-int(3/P)),x+w+int(9/P); nb=g[y0_:y1_,x0_:x1_][m[y0_:y1_,x0_:x1_]>0]; dark=float(g[y:y+h,x:x+w][b].mean()/max(1.,np.percentile(nb,60)))
        up,dn=np.array(up),np.array(dn); fu,fd=float((up>.18).mean()),float((dn>.18).mean()); yc=y+h/2; mmx=1/P
        # text beside: rows above and below, from the bar's left end 9 mm to the right; the space between the lines right of the bar
        def sh(y0,y1,x0,x1):
            kk=K_(y0,y1,x0,x1); A=(y1-y0)*(x1-x0); return (I(y0,y1,x0,x1)/kk if kk>.3*A else np.nan),kk/max(A,1)
        def strip(a,b):      # the emptiest upright strip, 2.2 mm wide and two lines high (the bar's own height left out), between a and b
            best=(np.nan,0.)
            for z in np.arange(a,b-2.2*mmx+1,.4*mmx):
                kk=K_(yc-4.2*mmx,yc-.7*mmx,z,z+2.2*mmx)+K_(yc+.7*mmx,yc+4.2*mmx,z,z+2.2*mmx); A=7*2.2*mmx*mmx
                if kk>.5*A:
                    v=(I(yc-4.2*mmx,yc-.7*mmx,z,z+2.2*mmx)+I(yc+.7*mmx,yc+4.2*mmx,z,z+2.2*mmx))/kk
                    if best[0]!=best[0] or v<best[0]: best=(v,kk/A)
            return best
        U,_=sh(yc-5*mmx,yc-1.*mmx,x,x+9*mmx); D,_=sh(yc+1.*mmx,yc+5*mmx,x,x+9*mmx); M,_=sh(yc-.5*mmx,yc+.5*mmx,x+w+.5*mmx,x+w+7*mmx)
        l,lk=strip(x-4.2*mmx,x+1.2*mmx); rr,rk=strip(x+w-1.2*mmx,x+w+4.2*mmx)
        lt,_=sh(yc-1.7*mmx,yc+1.7*mmx,x-9*mmx,x-.6*mmx)
        shape=hang*ramp(dark,.72,.95)*ramp(bend,.3,.15)*ramp((fu+fd)/2,.6,.9)*ramp(min(fu,fd),.4,.75)*ramp(w*P,1.5,2.5)*ramp(w*P/t,2.,3.4)
        rows=[v for v in(U,D) if v==v]; txt=min(rows) if len(rows)==2 else (rows[0]*.8 if rows else 0.)
        between=ramp((np.nanmean([U,D]) if rows else 0)-(M if M==M else 0),-.02,.10)
        para=shape*ramp(txt,.04,.12)*(ramp(l,.45*txt+.02,.12*txt) if l==l else .35)*between*ramp(lk,.2,.6)
        dash=shape*ramp(lt if lt==lt else 0,.08,.2)*(ramp(rr,.35*(lt if lt==lt else 0)+.02,.08*(lt if lt==lt else 0)) if rr==rr else .35)*ramp(rk,.2,.6)
        for kind,s in (('paragraph line',para),('line-end dash',dash)):
            if s>keep: R.append(dict(kind=kind,level=thr,score=round(max(s,0)**.5,3),pts=[round(float(v),2) for v in (hang,ramp(dark,.72,.95),ramp(bend,.3,.15),ramp((fu+fd)/2,.6,.9)*ramp(min(fu,fd),.4,.75),ramp(w*P,1.5,2.5)*ramp(w*P/t,2.,3.4),ramp(txt,.04,.12),(ramp(l,.45*txt+.02,.12*txt) if l==l else .35),between,ramp(lk,.2,.6))],x0=round(x/f,1),x1=round((x+w)/f,1),y0=round(y/f,1),y1=round((y+h)/f,1),len=round(w*P/np.cos(np.radians(ang)),2),thick=round(t,2),ang=round(ang,1),bend=round(bend,2),dark=round(dark,2),hang=round(hang,2),fu=round(fu,2),fd=round(fd,2),left=None if l!=l else round(l,3),right=None if rr!=rr else round(rr,3),above=None if U!=U else round(U,3),below=None if D!=D else round(D,3),gap=None if M!=M else round(M,3)))
    return R
