"""The ladder's upper steps for any scroll's surface: rows, grid, words, lines. Library; ladder.py is the command."""
import sys,os,json,pickle,numpy as np,cv2; from numba import njit
H=os.path.dirname(os.path.abspath(__file__)); LET='ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ'; IX={c:i for i,c in enumerate(LET)}; ORI=('as given','turned','mirrored','mirrored, turned')
from lm import language_dir, language_asset
# Geometry-only commands also import this module before a corpus is available.
_widths = language_dir() / "wid.json"
WID = json.loads(_widths.read_text(encoding="utf-8")) if _widths.is_file() else dict.fromkeys(LET, 3.0)
WA = np.array([WID[c] for c in LET])
def turn(a,o): return a if o==0 else a[::-1,::-1] if o==1 else a[:,::-1] if o==2 else a[::-1]
def norm(a,ok):
    v=a[ok]
    if v.size<200: return a*0.
    lo,hi=np.percentile(v,35),np.percentile(v,99.); return (np.clip(.13+.80*(a-lo)/max(hi-lo,25),0,1)*ok).astype('f4')
def load(it,side=('v3w','v5w')):
    a=[cv2.imread(it[k],0) for k in side if it.get(k)]; a=[x.astype('f4') for x in a]; a=[x if x.shape==a[-1].shape else cv2.resize(x,a[-1].shape[::-1]) for x in a]; ok=np.all([x>0 for x in a],0)
    if it.get('mask'): ok&=cv2.resize(cv2.imread(it['mask'],0),ok.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
    if it.get('mirror'): a=[x[:,::-1].copy() for x in a]; ok=ok[:,::-1].copy()
    return a,ok
class Reader:
    """the letter reader; with OpenVINO on a processor with AMX about four times as fast (chances differ by .003 at most), otherwise onnxruntime"""
    def __init__(s,f,threads=0):
        s.n=0
        try:
            if os.environ.get('NO_OV'): raise ImportError
            import openvino as ov; c=ov.Core(); amx=os.path.isfile('/proc/cpuinfo') and 'amx_bf16' in open('/proc/cpuinfo').read(); s.m=c.compile_model(c.read_model(f),'CPU',{'INFERENCE_PRECISION_HINT':'bf16' if amx else 'f32','PERFORMANCE_HINT':'THROUGHPUT'}); s.f=lambda x: s.m({'x':x})[0].copy()
        except ImportError:
            import onnxruntime as rt; o=rt.SessionOptions(); o.intra_op_num_threads=threads; S=rt.InferenceSession(f,o,providers=['CPUExecutionProvider']); s.f=lambda x: S.run(None,{'x':x})[0]
    def __call__(s,X):
        o=[]; s.n+=len(X)
        for i in range(0,len(X),64): o.append(s.f(np.ascontiguousarray(X[i:i+64,None],dtype='f4')))
        return np.concatenate(o) if o else np.zeros((0,25),'f4')
def rot(a,th,fill=0.,interp=cv2.INTER_LINEAR):
    h,w=a.shape; M=cv2.getRotationMatrix2D((w/2,h/2),th,1.); c,s=abs(M[0,0]),abs(M[0,1]); W,H_=int(w*c+h*s)+1,int(h*c+w*s)+1; M[0,2]+=W/2-w/2; M[1,2]+=H_/2-h/2; return cv2.warpAffine(a,M,(W,H_),flags=interp,borderValue=fill),M
# ---- rows from strokes
def rows(a,ok,mm,angles=np.arange(-16,17,2),h=3.2,cut=.5,nmax=6,minc=3):
    """bands of ink one letter high with clean papyrus above and below; a: 0..1 ink, returns [(score, angle, y mm, x0 mm, x1 mm, cells)] in the frame turned by the angle"""
    q=.2; sh=(max(8,int(a.shape[1]*mm/q)),max(8,int(a.shape[0]*mm/q))); m=((a>=cut)&ok).astype('u1'); n,l,st,_=cv2.connectedComponentsWithStats(m); keep=np.flatnonzero(st[:,4]*mm*mm>=.25); m=np.isin(l,keep[keep>0]).astype('f4'); b=cv2.resize(m,sh,interpolation=cv2.INTER_AREA); p=cv2.resize(ok.astype('f4'),sh,interpolation=cv2.INTER_AREA); C=[]
    for th in angles:
        r,_=rot(b,th); g,_=rot(p,th); k=5; w=r.shape[1]//k*k; R=np.cumsum(np.pad(r[:,:w].reshape(len(r),-1,k).mean(2),((1,0),(0,0))),0); Gp=np.cumsum(np.pad(g[:,:w].reshape(len(r),-1,k).mean(2),((1,0),(0,0))),0); hh=int(h/q); d=int(1.0/q)
        for y in range(d,len(r)-hh-d):
            I=(R[y+hh]-R[y])/hh; O=((R[y]-R[y-d])+(R[y+hh+d]-R[y+hh]))/(2*d); pp=(Gp[y+hh]-Gp[y])/hh; e=np.minimum(I,.25)/.25-1.0*np.minimum(O,.25)/.25; e=np.where(pp>.4,e-.12,-.25)
            # best stretch
            s=0.;b0=0;best=(0,0,0)
            for j,v in enumerate(e):
                if s<=0: s=0.; b0=j
                s+=v
                if s>best[0]: best=(s,b0,j)
            if best[0]>0:
                x0,x1=best[1]*k*q,(best[2]+1)*k*q; cells=(I[best[1]:best[2]+1]>.06).sum()*k*q/3.5
                if x1-x0>=6.: C.append((float(best[0]),float(th),(y+hh/2)*q,x0,x1,float(cells)))
    C.sort(reverse=True); K=[]; h_,w_=b.shape
    def mid(c):
        _,M=rot(b[:2,:2]*0+0,0) if False else (None,cv2.getRotationMatrix2D((w_/2,h_/2),c[1],1.)); co,si=abs(M[0,0]),abs(M[0,1]); W,H_=int(w_*co+h_*si)+1,int(h_*co+w_*si)+1; M[0,2]+=W/2-w_/2; M[1,2]+=H_/2-h_/2; Mi=cv2.invertAffineTransform(M); return np.stack([Mi@np.array([x/q,c[2]/q,1.]) for x in np.arange(c[3],c[4]+1e-6,1.)])*q
    P=[]
    for c in C:
        z=mid(c)
        # a new row must keep clear of the rows taken so far on three quarters of its length
        if all((np.hypot(z[:,None,0]-u[None,:,0],z[:,None,1]-u[None,:,1]).min(1)>.75*h).mean()>.75 for u in P): K.append(c+(z[np.linspace(0,len(z)-1,7).astype(int)].round(2).tolist(),)); P.append(z)
        if len(K)>=nmax: break
    return K
# ---- the reader along a row
def rowimg(maps,ok,mm,row,s):
    """the map turned level with the row and brought to the reader's scale for letters of size s; normed on the whole map"""
    k=11/s*mm; o=[]
    for a in maps:
        b=norm(a,ok); b=cv2.resize(b,(int(round(a.shape[1]*k)),int(round(a.shape[0]*k))),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR); o.append(rot(b,row[1])[0])
    p=cv2.resize(ok.astype('f4'),(int(round(ok.shape[1]*k)),int(round(ok.shape[0]*k))),interpolation=cv2.INTER_AREA); return o,rot(p,row[1])[0]
def readrow(maps,ok,mm,row,s,R,step=.4,dys=(-.35,0,.35),pad=2.,img=None):
    """chances (frames of .2*s mm x 25) along the row, mean over maps, best height; frames start at x0-pad"""
    I,p=img or rowimg(maps,ok,mm,row,s); f=11/s; x=np.arange(row[3]-pad,row[4]+pad,step*s); X=[];w=[]; I=[np.pad(i,80) for i in I]; pp=np.pad(p,80)
    ry=int(round(row[2]*f))+80; cx=(np.round(x*f).astype(int)+80).clip(32,I[0].shape[1]-33); cov=np.array([pp[ry-14:ry+14,c-8:c+8].mean() for c in cx])>.5; ink=np.array([max(i[ry-20:ry+20,c-12:c+12].max() for i in I) for c in cx])>.4; use=cov&ink; P=np.zeros((len(dys),len(I),len(x),25),'f4'); P[...,24]=1.
    for d,dy in enumerate(dys):
        y=int(np.clip(ry+round(dy*11),32,I[0].shape[0]-33))
        for m,i in enumerate(I):
            for j in np.flatnonzero(use): X.append(i[y-32:y+32,cx[j]-32:cx[j]+32]); w.append((d,m,j))
    if X:
        q=R(np.stack(X)); w=np.array(w); P[w[:,0],w[:,1],w[:,2]]=q
    e=(1-P[...,24]).mean((1,2)); d=int(e.argmax()); Pm=P[d].mean(0)   # the height where the reader sees most letter
    t=np.arange(x[0],x[-1]+1e-6,.2*s); F=np.stack([np.interp(t,x,Pm[:,c]) for c in range(25)],1); cv=np.interp(t,x,cov.astype(float))>.5; return dict(t=t,P=F,cov=cv,dy=float(dys[d]),per=[np.stack([np.interp(t,x,P[d,m][:,c]) for c in range(25)],1) for m in range(len(I))],s=s)
# ---- signs along a row, found without any Greek
@njit(cache=True)
def _seg(e,L,W,step,sd,g):
    T,n=e.shape; D=np.full((T,n),-1e9); B=np.full((T,n),-1,np.int64); C=np.full((T,n),-1,np.int64); M=np.full(T,-1e9); Mi=np.zeros(T,np.int64); best=-1e9
    for t in range(T):
        far=-1e9; fi=-1
        if t-26>=0:
            for q in range(0,t-25):
                if M[q]>far: far=M[q]; fi=q
        for z in range(n):
            v=0.; b=-1; c=-1
            if fi>=0 and far-g>v: v=far-g; b=fi; c=Mi[fi]
            for k in range(6,33):
                q=t-k
                if q<0: break
                for y in range(n):
                    if D[q,y]<-1e8: continue
                    d=(k*step-(W[y]+W[z])/2)/sd; pen=-.5*d*d
                    if pen<-4.: pen=-4.
                    if D[q,y]+pen>v: v=D[q,y]+pen; b=q; c=y
            D[t,z]=v+e[t,z]; B[t,z]=b; C[t,z]=c
            if D[t,z]>M[t]: M[t]=D[t,z]; Mi[t]=z
    t=int(M.argmax()); z=Mi[t]; o=[]
    while t>=0: o.append(t); a=B[t,z]; z=C[t,z] if a>=0 else 0; t=a
    return np.array(o[::-1])
def signs(F,gamma=2.):
    """places of the signs on the row (frame numbers): the path the picture alone prefers, a blank frame costs nothing"""
    lp=np.log(F['P'][:,:24]+1e-3); return _seg(np.maximum(lp,-7.)+gamma,0,WA,.2,.45,3.)
def shares(F,T,r=1):
    q=np.stack([F['P'][max(0,t-r):t+r+1,:24].max(0) for t in T]); return q
# ---- does the order of the signs fit Greek? (slots; spacing plays no part, so any order is as likely under chance)
@njit(cache=True)
def _next(code,U,C,ou,K,CC,TT,ok,uni,out):
    p=np.empty(24)
    for i in range(24): p[i]=uni[i]
    h=np.int64(0); mul=np.int64(1); c=code
    for k in range(2,8):
        z=c%25; c//=25
        if z==0: break
        h+=z*mul; mul*=25; lo=ok[k-1]; hi=ok[k]
        while lo<hi:
            m=(lo+hi)>>1
            if K[m]<h: lo=m+1
            else: hi=m
        i=lo
        if i>=ok[k] or K[i]!=h: break
        Cn=CC[i];T=TT[i]; lo=ou[k-1]; hi=ou[k]; x=h*25
        while lo<hi:
            m=(lo+hi)>>1
            if U[m]<x: lo=m+1
            else: hi=m
        j=lo; q=np.zeros(24)
        while j<ou[k] and U[j]<x+25:
            r=U[j]-x
            if r>0: q[r-1]=C[j]
            j+=1
        for m in range(24): p[m]=(q[m]+T*p[m])/(Cn+T)
    for m in range(24): out[m]=np.log(p[m])
@njit(cache=True)
def _slots(E,G,ord_,beta,K,U,C,ou,KK,CC,TT,ok,uni):
    """log sum over letter strings of shares x Greek; G[i]=1: the row is broken before place i"""
    n=len(ord_); a=np.zeros(1); c=np.zeros(1,np.int64); M5=np.int64(25**5); tmp=np.empty(24)
    for i in range(n):
        e=E[ord_[i]]; m=len(a); v=np.empty(m*24); cc=np.empty(m*24,np.int64)
        for j in range(m):
            x=c[j] if not G[i] else np.int64(0); _next(x,U,C,ou,KK,CC,TT,ok,uni,tmp)
            for z in range(24): v[j*24+z]=a[j]+e[z]+beta*tmp[z]; cc[j*24+z]=(x%M5)*25+z+1
        o=np.argsort(-v)[:K*3]; nv=np.empty(K); nc=np.empty(K,np.int64); u=0
        for q in o:
            f=-1
            for r in range(u):
                if nc[r]==cc[q]: f=r; break
            if f>=0: d=v[q]-nv[f]; nv[f]=nv[f]+np.log1p(np.exp(d)) if d<30 else v[q]
            elif u<K: nv[u]=v[q]; nc[u]=cc[q]; u+=1
        a=nv[:u].copy(); c=nc[:u].copy()
    m=a.max(); return m+np.log(np.exp(a-m).sum())
@njit(cache=True)
def _perm(E,G,PI,beta,K,U,C,ou,KK,CC,TT,ok,uni):
    o=np.empty(len(PI))
    for i in range(len(PI)): o[i]=_slots(E,G,PI[i],beta,K,U,C,ou,KK,CC,TT,ok,uni)
    return o
class Greek:
    def __init__(s,lmf):
        import sys as _s; _s.path.insert(0,H); import lm as _lm, __main__; __main__.LM=_lm.LM; s.lm=_lm.load_model(lmf); U=[];C=[];K=[];CC=[];TT=[];ou=[0];ok=[0]
        for k in range(7): u,c=s.lm.G[k]; U.append(u.astype(np.int64));C.append(c.astype('f8'));K.append(s.lm.K[k].astype(np.int64));CC.append(s.lm.C[k].astype('f8'));TT.append(s.lm.T[k].astype('f8'));ou.append(ou[-1]+len(u));ok.append(ok[-1]+len(s.lm.K[k]))
        s.L=(np.concatenate(U),np.concatenate(C),np.array(ou),np.concatenate(K),np.concatenate(CC),np.concatenate(TT),np.array(ok),s.lm.uni.astype('f8'))
    def order(s,Q,gaps,n=1000,beta=1.,div=.5,K=24,eps=.004,rng=None,full=False):
        """Q: list of rows, each places x 24 shares; gaps: per row a break before each place. Returns per row the scores: first the true order, then n random ones"""
        rng=rng or np.random.default_rng(0); m=min(200,n)
        def go(k,first): return [_perm(np.log(q+eps)-div*np.log(s.L[7]),np.asarray(g,np.bool_),np.stack(([np.arange(len(q))] if first else [])+[rng.permutation(len(q)) for _ in range(k)]),beta,K,*s.L) for q,g in zip(Q,gaps)]
        if full: return go(n,1)
        O=go(m,1)
        if n>m and Q:      # 200 orders first; all of them only where that leaves something to settle
            z=np.sum(O,0);
            if (z[1:]>=z[0]).mean()<=.1 or any((x[1:]>=x[0]).mean()<=.03 for x in O): O=[np.concatenate([x,y]) for x,y in zip(O,go(n-m,0))]
        return O
# ---- the Greek reading of a row (the word hunt's decoder nb.py) and the word test
VOC=None
def vocab():
    global VOC
    if VOC is None:
        with language_asset("vocab.pkl").open("rb") as f:
            VOC = set(pickle.load(f))
    return VOC
def cells(F,T):
    """the row cut halfway between its signs"""
    n=len(F['t']); return [max(0,T[0]-7)]+[(a+b)//2 for a,b in zip(T[:-1],T[1:])]+[min(n,T[-1]+8)]
def scramble(F,T,rng):
    """the same signs in random order; each keeps its own width"""
    c=cells(F,T); q=np.concatenate([np.arange(0,c[0])]+[np.arange(c[j],c[j+1]) for j in rng.permutation(len(T))]+[np.arange(c[-1],len(F['t']))]); return q
def decode(D,P,n=200,seed=0,beta=.7):
    LP=np.log(P+1e-6); return LP,D.run(LP,np.zeros(len(LP),np.int64),np.full(len(LP),20.),n,beta=beta,brk=1e9,seed=seed)
def fitlim(L): return -.5 if L<=5 else -.7 if L==6 else -.8
def words(S,LP,th=.7,V=None):
    """dictionary words of 5 letters or more that at least th of the readings share at one place and the picture fits"""
    V=V or vocab(); import collections; C=collections.defaultdict(list); n=len(S)
    for s,p in S:
        seen=set()
        for i in range(len(s)):
            for L in range(5,15):
                w=s[i:i+L]
                if len(w)<L or '·' in w: break
                if w in V and w not in seen: seen.add(w); C[w].append(p[i:i+L])
    K=[]
    for w,ps in sorted(C.items(),key=lambda x:(-len(x[0]),-len(x[1]))):
        ps=np.array(ps); m=np.median(ps[:,0]); ps=ps[abs(ps[:,0]-m)<=8]
        if len(ps)/n<th: continue
        P=np.median(ps,0).astype(int); f=float(np.mean([LP[max(0,t-2):t+3,IX[c]].max() for c,t in zip(w,P)]))
        if f<fitlim(len(w)) or any(P[0]<=k['at'][-1] and P[-1]>=k['at'][0] for k in K): continue
        K.append(dict(word=w,share=round(len(ps)/n,2),fit=round(f,2),at=P.tolist()))
    return K
def common(S,LP):
    """the reading most samples share, letter by letter: capital .9, small .7 to .9, dot below, · for a break"""
    import collections; C=collections.Counter()
    for s,p in S:
        for c,t in zip(s,p): C[c,t//3]+=1
    sc=[sum(C[c,t//3]+.5*(C[c,t//3-1]+C[c,t//3+1]) for c,t in zip(s,p))/max(1,len(s)) for s,p in S]; b=int(np.argmax(sc)); s,p=S[b]; n=len(S); o=[]
    P=[(np.array(q[1]),q[0]) for q in S]
    for c,t in zip(s,p):
        h=0
        for a,z in P:
            j=np.flatnonzero(abs(a-t)<=6); h+=any(z[i]==c for i in j)
        o.append((c,int(t),round(h/n,2),round(float(np.exp(LP[max(0,t-2):t+3,IX[c]].max())),2) if c in IX else None))
    return o
# ---- the grid: do the rows of one sheet keep one distance and one slant?
def _bands(b,p,th,h,q=.2,d=5):
    r,_=rot(b,th); g,_=rot(p,th); k=5; w=r.shape[1]//k*k; f=lambda z: np.cumsum(np.pad(z[:,:w].reshape(len(z),-1,k).mean(2),((1,0),(0,0))),0); R,G=f(r),f(g); hh=int(h/q); y=np.arange(d,len(r)-hh-d)
    if len(y)<3: return None
    I=(R[y+hh]-R[y])/hh; O=((R[y]-R[y-d])+(R[y+hh+d]-R[y+hh]))/(2*d); P=(G[y+hh]-G[y])/hh; e=np.minimum(I,.25)/.25-np.minimum(O,.25)/.25; e=np.where(P>.4,e,0.); return e.sum(1),(P>.4).sum(1)
def _comb(b,p,angles,h,pitch,q=.2):
    B=(-9e9,0,0,0)
    for th in angles:
        z=_bands(b,p,th,h)
        if z is None: continue
        e,n=z; m=len(e)
        for d in pitch:
            s=int(round(d/q)); c=np.zeros(s)
            for j in range(0,m,s): c[:len(e[j:j+s])]+=e[j:j+s]
            j=int(c.argmax())
            if c[j]>B[0]: B=(float(c[j]),float(th),float(d),float(j*q))
    return B
def grid(a,ok,mm,cut=.5,h=3.0,n=60,angles=np.arange(-12,13,3),pitch=np.arange(4.,8.01,.4),seed=0):
    """best even row spacing on the whole sheet and how often the same strokes, moved up and down at random, do as well"""
    q=.2; sh=(max(8,int(a.shape[1]*mm/q)),max(8,int(a.shape[0]*mm/q))); m=((a>=cut)&ok).astype('u1'); m=cv2.resize(m.astype('f4'),sh,interpolation=cv2.INTER_AREA); p=cv2.resize(ok.astype('f4'),sh,interpolation=cv2.INTER_AREA); k,l,st,_=cv2.connectedComponentsWithStats((m>.4).astype('u1')); J=[j for j in range(1,k) if st[j,4]*q*q>=.25]
    if len(J)<4: return None
    # joined letters are cut every 3.5 mm along the row, so that a joined row isn't one spot
    Bl=[]
    for j in J:
        ys,xs=np.nonzero(l==j)
        for c in np.unique((xs-xs.min())//18): i=(xs-xs.min())//18==c; Bl.append((ys[i],xs[i]))
    def lay(off):
        z=np.zeros(sh[::-1],'f4')
        for (ys,xs),o in zip(Bl,off): y=ys+o; i=(y>=0)&(y<sh[1]); z[y[i],xs[i]]=1
        return z
    b=lay([0]*len(Bl)); T=_comb(b,p,angles,h,pitch); rng=np.random.default_rng(seed); w=int(4./q); N=[_comb(lay(rng.integers(-w,w+1,len(Bl))),p,angles,h,pitch)[0] for _ in range(n)]
    return dict(score=round(T[0],1),angle=T[1],pitch=round(T[2],1),first=round(T[3]+h/2,1),chance=round((1+sum(x>=T[0] for x in N))/(n+1),3),spots=len(Bl))
def gridnew(a,ok,new,mm,cut=.5,h=3.0,n=400,angles=np.arange(-12,13,3),pitch=np.arange(4.,8.01,.2),seed=0,least=3):
    """fit the row distance on the papyrus where the place was found, try it on papyrus nobody had looked at (new = mask of it).
    The slant, distance and first row are fixed by the old part; chance = how often the new part's strokes, moved up and down by up to 4 mm at random, fall into those rows as well"""
    q=.2; sh=(max(8,int(a.shape[1]*mm/q)),max(8,int(a.shape[0]*mm/q))); rs=lambda z: cv2.resize(z.astype('f4'),sh,interpolation=cv2.INTER_AREA); m=rs((a>=cut)&ok)>.4; p=rs(ok); nw=rs(new&ok)>.5; k,l,st,_=cv2.connectedComponentsWithStats(m.astype('u1')); B=[]
    for j in range(1,k):
        if st[j,4]*q*q<.25: continue
        ys,xs=np.nonzero(l==j)
        for c in np.unique((xs-xs.min())//18): i=(xs-xs.min())//18==c; B.append((ys[i],xs[i],nw[ys[i],xs[i]].mean()>.5))
    old=[b for b in B if not b[2]]; neu=[b for b in B if b[2]]
    if len(old)<4 or len(neu)<least: return None
    def lay(S,off):
        z=np.zeros(sh[::-1],'f4')
        for (ys,xs,_),o in zip(S,off): y=ys+o; i=(y>=0)&(y<sh[1]); z[y[i],xs[i]]=1
        return z
    T=_comb(lay(old,[0]*len(old)),np.where(nw,0,p),angles,h,pitch); s=int(round(T[2]/q)); f=int(round(T[3]/q))
    def val(z): r=_bands(z,np.where(nw,p,0),T[1],h); return float(r[0][f::s].sum()) if r else 0.
    v=val(lay(neu,[0]*len(neu))); rng=np.random.default_rng(seed); w=int(4./q); N=[val(lay(neu,rng.integers(-w,w+1,len(neu)))) for _ in range(n)]
    return dict(pitch=round(T[2],1),angle=float(T[1]),old=len(old),new=len(neu),fit=round(v,1),chance=round((1+sum(x>=v-1e-6 for x in N))/(n+1),4))
