"""step 4a, part 2: Greek order over a whole scroll. python3 scrollorder.py <folder of readall.py> <scroll> [cuts.csv]
sums the order gains of all rows of all cuts of a scroll; two ways up; the back beside it"""
import sys,os,json,glob,csv,zlib; from lad import *
def sideof(f):
    return {f"PHerc{r['scroll']}__{r['cut']}" if not r['scroll'].startswith('PHerc') else f"{r['scroll']}__{r['cut']}":r['written_face'] for r in csv.DictReader(open(f))} if f and os.path.exists(f) else {}
def run(folder,scroll,cuts=None,n=1000,lm=H+'/lm_all.pkl',cache=True,only=None):
    G=Greek(lm); W=sideof(cuts); O={}; cf=f'{folder}/../order_{scroll}.json'; C=json.load(open(cf)) if cache and os.path.exists(cf) else {}
    Z={(s,o):np.zeros(n+1) for s in ('written','back') for o in ('0','1')}; N={k:[0,0,0.] for k in Z}; cu=0
    for f in sorted(glob.glob(f'{folder}/{scroll}__*.json')):
        key=os.path.basename(f)[:-5]
        if only and key not in only: continue
        r=json.load(open(f)); w=W.get(key) or 'rev'; cu+=1
        for sd in ('rev','fwd'):
            for o in ('0','1'):
                R=r[sd][o]
                if not R: continue
                k=f'{key}|{sd}|{o}'
                if k not in C:
                    Q=[np.maximum(np.array(x['q']),.001) for x in R]; g=[np.concatenate([[False],np.diff(x['at'])/x['size']>5.4]) for x in R]; S=order_all(G,Q,g,n,zlib.crc32(k.encode())); C[k]=np.round(np.sum(S,0),3).tolist()
                s='written' if sd==w else 'back'; Z[s,o]+=np.array(C[k]); m=N[s,o]; m[0]+=len(R); m[1]+=sum(len(x['q']) for x in R); m[2]+=sum(max(v) for x in R for v in x['q'])
    if cache: json.dump(C,open(cf,'w'))
    for k,z in Z.items(): O[' '.join(k)]=dict(rows=N[k][0],signs=N[k][1],per_sign=round(N[k][2]/max(1,N[k][1]),2),chance=round(float((1+(z[1:]>=z[0]-1e-9).sum())/(n+1)),4),z=round(float((z[0]-z[1:].mean())/(z[1:].std()+1e-9)),2))
    return dict(scroll=scroll,cuts=cu,**O)
def order_all(G,Q,g,n,seed): return G.order(Q,g,n,rng=np.random.default_rng(seed),full=True)
if __name__=='__main__':
    r=run(sys.argv[1],sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None); print(r['scroll'],r['cuts'],'cuts'); [print('  ',k,v) for k,v in r.items() if isinstance(v,dict)]
