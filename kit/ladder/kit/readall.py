"""step 4a, part 1: read all rows of many surfaces and keep every sign's shares. python3 readall.py <list json> <out folder> <part> <of>
list: [{"key","scroll","mm","v3f","v5f","v3r","v5r","kind":"cut" (rev reads right as stored, fwd mirrored) or "wide" (the other way round),"rows":{"fwd":[..],"rev":[..]} from the row finder (optional)}]"""
import sys,os,json,time; from ladder import *
def side(it,sd,R,ways=(0,1),nmax=8):
    mir=(sd=='fwd')==(it.get('kind','cut')=='cut'); a,ok=load(dict(v3w=it['v3'+sd[0]],v5w=it['v5'+sd[0]],mirror=mir),('v3w','v5w')); m=np.mean(a,0)/255; o={}
    for w in ways:
        b=[turn(x,w).copy() for x in a]; k=turn(ok,w).copy(); K=[r for r in rows(turn(m,w).copy(),k,it['mm'],nmax=nmax) if r[0]>=2.5]; Z=[]
        if K:
            z={s:sum(float((shares(F,signs(F)).max(1)**2).sum()) for F in (readrow(b[-1:],k,it['mm'],c,s,R,dys=(0,)) for c in K) if len(signs(F))) for s in SIZES}; s=max(z,key=z.get)
            for c in K:
                F=readrow(b,k,it['mm'],c,s,R); T=signs(F)
                if len(T)>=3: q=shares(F,T); Z.append(dict(row=[round(float(v),2) for v in c[:6]],size=s,at=[round(float(F['t'][t]),2) for t in T],q=np.round(q,4).tolist()))
        o[w]=Z
    return o
if __name__=='__main__':
    I=json.load(open(sys.argv[1])); out=sys.argv[2]; a,b=int(sys.argv[3]),int(sys.argv[4]); os.makedirs(out,exist_ok=True); R=Reader(H+'/B2_f3.onnx',threads=1); t=time.time(); n=0
    for it in I[a::b]:
        f=f"{out}/{it['key']}.json"
        if os.path.exists(f): continue
        try: r={sd:side(it,sd,R,tuple(it.get('ways',(0,1))),it.get('nmax',8)) for sd in ('rev','fwd')}
        except Exception as e: print(it['key'],repr(e),flush=True); continue
        json.dump(r,open(f,'w')); n+=1
        if n%20==0: print(n,round(time.time()-t),it['key'],flush=True)
