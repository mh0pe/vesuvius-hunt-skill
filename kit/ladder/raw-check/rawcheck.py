# Raw scan check for standing letters: breaks, lumps and missing papyrus. python3 rawcheck.py job.json
import sys,os,glob,json,cv2,numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from public_ct import ScopedVolume
from scipy.ndimage import gaussian_filter as G,map_coordinates as mc,binary_erosion as er,distance_transform_edt as edt
from concurrent.futures import ThreadPoolExecutor as TP
J=json.load(open(sys.argv[1])); OUT=J['out']; os.makedirs(OUT,exist_ok=True); MM=J.get('mm_per_px',.03456); UP=J.get('depths',['-4','+0','+4']); CUT=J.get('ink',.44); OF=np.arange(-26,35); I0=26   # depths of the raw scan in voxels, 0 is the traced sheet
class Scan(ScopedVolume):
    def at(self, coords):
        """Group voxel positions by Z,Y,X chunk, checking the entire request first."""
        if np.any(coords < 0) or np.any(coords >= self.shape):
            raise ValueError("CT sample outside the volume")
        unique, inv = np.unique(coords // self.chunks, axis=0, return_inverse=True)
        keys = [self.authorize(k) for k in unique]
        order = np.argsort(inv)
        edges = np.r_[0, np.cumsum(np.bincount(inv))]
        ijk = coords % self.chunks
        result = np.empty(len(coords), dtype="u1")
        def one(i):
            block = self.chunk(keys[i])
            selected = order[edges[i]:edges[i+1]]
            result[selected] = block[tuple(ijk[selected].T)]
        with TP(32) as pool:
            list(pool.map(one, range(len(keys))))
        print("chunks read", len(keys), flush=True)
        return result


sc=Scan(J["scan"])
if os.path.exists(os.path.join(OUT, "raw.npz")):
    raise FileExistsError("Use a fresh output folder for this CT job")


def positions():
    q=np.load(J['pos'])
    if 'yx' in q.files: return np.concatenate([np.repeat((q['z'][:,None]+q['dz']/8.)[...,None],1,2),q['yx']/8.],-1).astype('f4'),q['yx'][...,0]>0,2
    P=q['pos_xyz_every4'][...,::-1].astype('f4'); return P,q['mask'][::4,::4][:P.shape[0],:P.shape[1]]>0,4
def inkmap(face):
    M=[cv2.imread(f,0).astype('f4') for d in UP for p in J['maps'] for f in glob.glob(p.replace('{q}',J.get(face+'_name',dict(front='rev',back='fwd')[face])).replace('{d}',d))]; assert M,'no ink map found for '+face; print(face,'ink maps',len(M)); return np.mean(M,0)/255
P,ok,st=positions(); Z=inkmap('front'); K=inkmap('back'); H0,W0=Z.shape; x0,x1=[int(v/MM) for v in J.get('mm',[0,W0*MM])]; x1=min(x1,W0); a0,a1=max(0,x0//st-14),min(ok.shape[1],x1//st+14)
w=ok[:,a0:a1].astype('f4'); P0=np.where(ok[:,a0:a1,None],P[:,a0:a1],0); g=lambda s:(lambda D:np.stack([G(P0[...,i],s)/np.maximum(D,1e-3) for i in range(3)],-1))(G(w,s)); S1,S=g(.5),g(2.); N=np.cross(np.gradient(S,axis=0),np.gradient(S,axis=1)); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9
def where(ys,xs): q=[(ys+.5)/st-.5,(xs+x0+.5)/st-.5-a0]; F=lambda A:np.stack([mc(A[...,i],q,order=1,mode='nearest') for i in range(3)],-1); n=F(N); return F(S1),n/(np.linalg.norm(n,axis=-1,keepdims=True)+1e-9),mc(w,q,order=1,cval=0)>.98
Z,K=Z[:,x0:x1],K[:,x0:x1]; H,W=Z.shape; ys,xs=np.mgrid[0:H,0:W]; p,n,good=where(ys,xs); good&=Z>0; f=OUT+'/raw.npz'; o10=np.arange(-10,11)
V=np.zeros((H,W,21),'u1'); V[good]=sc.at(np.rint(p[good][:,None]+o10[None,:,None]*n[good][:,None]).astype('i4').reshape(-1,3)).reshape(-1,21); np.savez(f,V=V)
sm=lambda a,s:G(np.where(good,a,0).astype('f4'),s)/np.maximum(G(good.astype('f4'),s),1e-3); v=V[...,4:17].astype('f4'); mx=np.sort(v,2)[...,-3:].mean(2); me=v[...,2:11].mean(2); dense=sm(mx,1.5)-sm(mx,12); crack=-(sm(me,1.)-sm(me,12))
dq=(dense>np.percentile(dense[good],95))&good; cq=(crack>np.percentile(crack[good],96))&good; k,lab,sta,_=cv2.connectedComponentsWithStats(cq.astype('u1'),connectivity=8); near=edt(~np.isin(lab,[i for i in range(1,k) if max(sta[i,2],sta[i,3])>=25]))<=3
hole={}
for nm,s in(('-4',np.s_[4:9]),('0',np.s_[8:13]),('+4',np.s_[12:17])): hole[nm]=(cv2.GaussianBlur(np.where(good,V[...,s].astype('f4').mean(-1),np.median(V[good][...,s])).astype('f4'),(0,0),1.5)<70)&good
T=dict(lumps=dq,crack=near,**{f'missing at {k}':v for k,v in hole.items()}); g2=er(good,iterations=4); B=[(t[0],[int(t[1]-x0),int(t[2]),int(t[3]-x0),int(t[4])]) for t in J['letters']]
for nm,m in T.items():
    print(f'{nm}: {m[g2].mean():.2f} of the sheet; strong ink there {(Z[m&g2]>CUT).mean():.3f}, elsewhere {(Z[~m&g2]>CUT).mean():.3f}; back there {(K[m&g2]>CUT).mean():.3f}, elsewhere {(K[~m&g2]>CUT).mean():.3f}')
rng=np.random.default_rng(1); R=[]
for l,b in B:
    b=[max(b[0],0),max(b[1],0),min(b[2],W),min(b[3],H)]; q=(Z>CUT)[b[1]:b[3],b[0]:b[2]]&good[b[1]:b[3],b[0]:b[2]]; h,wd=q.shape; r=dict(letter=l,ink=int(q.sum()))
    if q.sum()<60: print(l,'too little ink over the cutoff'); R.append(r); continue
    val=lambda y,x:[m[y:y+h,x:x+wd][q].mean() for m in T.values()]; a=val(b[1],b[0]); C=[]; t=0
    while len(C)<600 and t<60000:
        t+=1; y,x=rng.integers(0,H-h+1),rng.integers(0,W-wd+1)
        if good[y:y+h,x:x+wd][q].mean()<.9 or (abs(y-b[1])<h*.8 and abs(x-b[0])<wd*.8): continue
        C.append(val(y,x))
    C=np.array(C); s=[]
    for i,nm in enumerate(T): e=(C[:,i]>=a[i]).mean() if len(C) else 1; fl=e<.02 and a[i]>0; r[nm]=[round(float(a[i]),2),round(float(C[:,i].mean()),2) if len(C) else None,round(float(e),3)]; s.append(f'{nm} {a[i]:.2f} ({C[:,i].mean():.2f}, {e:.3f}){" LOOK" if fl else ""}' if len(C) else f'{nm} {a[i]:.2f}')
    R.append(r); print(l,'|',' | '.join(s),flush=True)
def white(a,t=4): return cv2.copyMakeBorder(a,0,t,0,t,cv2.BORDER_CONSTANT,value=(255,255,255))
def closeup(l,b,i,m=12):
    y0,y1,u0,u1=max(b[1]-m,0),min(b[3]+m,H),max(b[0]-m,0),min(b[2]+m,W); S=330/max(y1-y0,u1-u0); sz=(int((u1-u0)*S),int((y1-y0)*S)); q=((Z>CUT)&good)[y0:y1,u0:u1].astype('u1'); C,_=cv2.findContours(cv2.resize(q,sz,interpolation=cv2.INTER_NEAREST),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    a=cv2.cvtColor(cv2.resize(np.clip(255-Z[y0:y1,u0:u1]*300,0,255).astype('u1'),sz),cv2.COLOR_GRAY2BGR); a[cv2.resize(dq[y0:y1,u0:u1].astype('u1'),sz,interpolation=cv2.INTER_NEAREST)>0]=(40,40,230); L=[white(a)]
    for e in(-8,-4,0,4,8):
        c=cv2.cvtColor(cv2.resize(np.clip((V[y0:y1,u0:u1,max(0,e+9):e+12].astype('f4').mean(-1)-55)*2.1,0,255).astype('u1'),sz,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        if e in(0,4): cv2.drawContours(c,C,-1,(0,200,255),1)
        cv2.putText(c,f'{e:+d}',(5,18),0,.55,(255,255,255),1,cv2.LINE_AA); L.append(white(c))
    yy=np.linspace(b[1]+h_(b)*.12,b[1]+h_(b)*.88,6); xx=np.arange(b[0]-25,b[2]+25,.25); Y,X=np.meshgrid(yy,xx,indexing='ij'); p,n,on=where(Y,X); v=np.zeros(on.shape+(len(OF),),'u1')
    if on.any(): v[on]=sc.at(np.rint(p[on][:,None]+OF[None,:,None]*n[on][:,None]).astype('i4').reshape(-1,3)).reshape(-1,len(OF))
    D=[]
    for j in range(6):
        c=cv2.cvtColor(cv2.resize(np.clip((v[j].T.astype('f4')-40)*1.7,0,255).astype('u1'),(900,92),interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR); y=int(I0*92/len(OF)); [cv2.line(c,(k,y),(k+6,y),(0,0,255),1) for k in range(0,900,50)]; z=mc(Z*good,[Y[j],X[j]],order=1); k=cv2.resize(np.clip(255*(1-(z-.3)/.45),0,255)[None].astype('u1'),(900,10)); D+=[cv2.cvtColor(k,cv2.COLOR_GRAY2BGR),c]
    top=np.hstack([cv2.copyMakeBorder(t,0,max(x.shape[0] for x in L)-t.shape[0],0,0,cv2.BORDER_CONSTANT,value=(255,255,255)) for t in L]); D=np.vstack(D); wd=max(top.shape[1],D.shape[1]); f=lambda t:cv2.copyMakeBorder(t,0,0,0,wd-t.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)); cv2.imwrite(f'{OUT}/letter-{i:02d}.png',np.vstack([f(top),f(D)]))
h_=lambda b:b[3]-b[1]
if J.get('pictures',1): [closeup(l,b,i) for i,(l,b) in enumerate(B,1)]; print('pictures',len(B),'in',OUT)

with open(OUT+"/numbers.json", "w", encoding="utf-8") as result:
    json.dump(R, result, ensure_ascii=False, indent=0)
