"""One tool for one surface, runs from any folder that holds the kit (surface.py, oneway.py, ../ladder/kit/B2_f3.onnx). Needs numpy, scipy, opencv, onnxruntime.
items json: [{"key":"sample__surface", "v3w":png, "v5w":png (written side, V3 and V5, same grid), "mirror":true if the stored picture must be mirrored to read, "mm":0.0374 (4 voxels; 0.0346 on scans of 8.64 um), "boxes":{"two uprights, bar":[x0,y0,x1,y1], ...}}]
  python3 surface.py draw  <items> <out png> [columns 2] [zoom 1.7]   the mean of both readers as read, with map pixels at the rim: write your names down from this first
  python3 surface.py names <items> <out json>                        then the letter reader's answers for the boxes (counted in the picture as read, mirror already undone)
  python3 surface.py edges <items> [out csv]                         mm of stroke that touch the frame of the map, side by side, as read: where to widen
The naming bar: 0.50 or more, twice the second, both ink readers lead with it, and the same at more than one depth. A name that passes is right in about two cases of three; it doesn't show that a mark is writing. Sharp models also accept blank backs (PHerc. 841: 33/51 canonical, 15/51 Hecate vs 4/60 and 1/60 random noise), and box re-search can shift fold-3 top classes (4/4 fixed vs 3/4 changed)."""
import sys,os,json,csv,numpy as np,cv2; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H]
def load(it):
    a=[cv2.imread(it[k],0).astype('f4') for k in ('v3w','v5w')]; a[0]=a[0] if a[0].shape==a[1].shape else cv2.resize(a[0],a[1].shape[::-1]); a=[x[:,::-1].copy() if it.get('mirror') else x for x in a]; return a,(a[0]>0)&(a[1]>0)
def draw(I,out,C=2,Z=1.7):
    T=[]
    for it in I:
        a,ok=load(it); q=np.where(ok,(a[0]+a[1])/510,0); g=np.where(ok,235-np.clip((q-.12)/.42,0,1)*235,255).astype('u1'); g=cv2.resize(g,None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC); g=cv2.copyMakeBorder(g,30,6,34,6,cv2.BORDER_CONSTANT,value=255); cv2.putText(g,it['key'],(36,12),0,.45,0,1)
        for v in range(0,q.shape[1],50): cv2.putText(g,str(v),(34+int(v*Z)-8,26),0,.35,0,1); g[27:31,34+int(v*Z)]=0
        for v in range(0,q.shape[0],50): cv2.putText(g,str(v),(2,34+int(v*Z)),0,.35,0,1); g[30+int(v*Z),29:34]=0
        for n,b in it.get('boxes',{}).items(): cv2.rectangle(g,(34+int(b[0]*Z),30+int(b[1]*Z)),(34+int(b[2]*Z),30+int(b[3]*Z)),120,1)
        T.append(g)
    R=[]
    for i in range(0,len(T),C): r=T[i:i+C]; h=max(x.shape[0] for x in r); R.append(np.hstack([np.pad(x,((0,h-x.shape[0]),(0,0)),constant_values=255) for x in r]))
    w=max(r.shape[1] for r in R); cv2.imwrite(out,np.vstack([np.pad(r,((0,0),(0,w-r.shape[1])),constant_values=255) for r in R]))
def names(I,out):
    import onnxruntime as rt; from scipy.ndimage import gaussian_filter as G; from oneway import LET
    S=rt.InferenceSession(os.environ.get('READER') or H+'/../ladder/kit/B2_f3.onnx',providers=['CPUExecutionProvider']); OF=np.array([-.4,-.2,0,.2,.4]); D={}
    def norm(a,ok): v=a[ok]; lo,hi=np.percentile(v,35),np.percentile(v,99.); return np.clip(.13+.80*(a-lo)/max(hi-lo,25),0,1)*ok
    def read(a,ok,b,MM):
        o={}
        for s in (.9,1.1,1.35):
            k=s/11/MM; q=G(a,.42*k); w=G(ok.astype('f4'),.42*k); n=(int(a.shape[0]/k),int(a.shape[1]/k)); y=((np.arange(n[0])+.5)*k).astype(int).clip(0,a.shape[0]-1); x=((np.arange(n[1])+.5)*k).astype(int).clip(0,a.shape[1]-1); M=np.pad(norm(q[np.ix_(y,x)],w[np.ix_(y,x)]>.5).astype('f4'),40); cy,cx=(b[1]+b[3])/2,(b[0]+b[2])/2
            P=[M[int(round((cy+dy/MM)/k))+8:int(round((cy+dy/MM)/k))+72,int(round((cx+dx/MM)/k))+8:int(round((cx+dx/MM)/k))+72] for dy in OF for dx in OF]
            for m in (0,1): X=np.stack([p[:,::-1] if m else p for p in P])[:,None].astype('f4'); o.setdefault(m,[]).append(S.run(None,{'x':np.ascontiguousarray(X)})[0][:,:24])
        return {m:(lambda v:v[v.max(1).argmax()])(np.concatenate(v)) for m,v in o.items()}
    for it in I:
        a,_=load(it)
        for nm,b in it.get('boxes',{}).items():
            r=[read(x,x>0,b,it.get('mm',.0374)) for x in a]
            for m,t in ((0,'right way'),(1,'mirrored')):
                q=(r[0][m]+r[1][m])/2; o=q.argsort()[::-1]; ok=bool(q[o[0]]>=.5 and q[o[0]]>=2*q[o[1]] and r[0][m].argmax()==o[0]==r[1][m].argmax()); D[f"{it['key']}|{nm}|{t}"]=dict(first=[[LET[i],round(float(q[i]),2)] for i in o[:3]],v3=LET[r[0][m].argmax()],v5=LET[r[1][m].argmax()],passes_at_this_depth=ok); print(it['key'],'|',nm,'|',t,'|',' '.join(f'{LET[i]} {q[i]:.2f}' for i in o[:3]),'| V3',LET[r[0][m].argmax()],'V5',LET[r[1][m].argmax()],'PASSES' if ok else '')
    json.dump(D,open(out,'w'),ensure_ascii=False,indent=1)
def edges(I,out=None):
    R=[]
    for it in I:
        a,ok=load(it); px=it.get('mm',.0374); m=(np.where(ok,(a[0]+a[1])/510,0)>=.5).astype('u1'); n,l,st,_=cv2.connectedComponentsWithStats(m); m=np.isin(l,[i for i in range(1,n) if st[i,4]*px*px>=.3]); d=13; r=dict(key=it['key'],width_mm=round(m.shape[1]*px,1),height_mm=round(m.shape[0]*px,1))
        for e,x,y in (('left',m[:,:d].any(1),ok[:,:3].any(1)),('right',m[:,-d:].any(1),ok[:,-3:].any(1)),('top',m[:d].any(0),ok[:3].any(0)),('bottom',m[-d:].any(0),ok[-3:].any(0))): r[e+'_stroke_mm']=round(float(x.sum()*px),1); r[e+'_papyrus_mm']=round(float(y.sum()*px),1)
        R.append(r); print(' '.join(f'{k}={v}' for k,v in r.items()))
    if out: w=csv.DictWriter(open(out,'w'),R[0].keys()); w.writeheader(); w.writerows(R)
if __name__=='__main__':
    c,I=sys.argv[1],json.load(open(sys.argv[2]))
    if c=='draw': draw(I,sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 2,float(sys.argv[5]) if len(sys.argv)>5 else 1.7)
    elif c=='names': names(I,sys.argv[3])
    else: edges(I,*sys.argv[3:4])
