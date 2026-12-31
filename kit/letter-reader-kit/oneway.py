# the nine letters that differ in the mirror: real against mirrored. python3 oneway.py <out json> <name>=<glob> ...
import sys,glob,json,os,re,collections,numpy as np
LET='ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ'; ASY=[LET.index(c) for c in 'ΒΓΕΖΚΝΞΡΣ']; TH=900
def nms(r,d=30):
    r=r[np.argsort(-r[:,6],kind='stable')]; keep=[]
    for q in r:
        if all((q[3]-k[3])**2+(q[4]-k[4])**2>d*d for k in keep): keep.append(q)
    return np.array(keep).reshape(-1,7)
def count(f,th=TH):
    z=np.load(f); R=z['R']; o=[0,0]
    for si in np.unique(R[:,0]):
        for t in np.unique(R[:,2]):
            for m in (0,1):
                r=R[(R[:,0]==si)&(R[:,1]==m)&(R[:,2]==t)&(R[:,3]>=0)&(R[:,6]>=th)]
                if len(r): r=nms(r); o[m]+=int(np.isin(r[:,5],ASY).sum())
    return o
def chance(x,n=20000,rng=np.random.default_rng(907)): x=np.array(x); return float(((rng.choice([-1,1],(n,len(x)))*x).sum(1)>=x.sum()-1e-9).mean()) if len(x) else 1.
if __name__=='__main__':
    O={}
    for a in sys.argv[2:]:
        n,g=a.split('=',1); F=sorted(glob.glob(g)); C=collections.defaultdict(lambda:[0,0])
        for f in F:
            k=re.sub(r'__(fwd|rev)$','',os.path.basename(f)[:-4]); c=count(f); C[k][0]+=c[0]; C[k][1]+=c[1]
        x=[a-b for a,b in C.values()]; O[n]=dict(maps=len(F),surfaces=len(C),real=sum(a for a,_ in C.values()),mirrored=sum(b for _,b in C.values()),ahead=int(sum(v>0 for v in x)),behind=int(sum(v<0 for v in x)),chance=round(chance(x),4),best=sorted(((v,k) for v,k in zip(x,C)),reverse=True)[:4]); print(n,json.dumps(O[n],ensure_ascii=False),flush=True)
    json.dump(O,open(sys.argv[1],'w'),ensure_ascii=False)
