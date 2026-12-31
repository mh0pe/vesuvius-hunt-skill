"""Steps 4 and 5 from shares that a hunt has written down: python3 fromshares.py <rows json> [out json]
rows json: {"name":"...","size":1.1,"rows":[[{"x":mm,"p":[24 shares, ΑΒΓ order] or {"Ν":.57,...}},...],...]} rows top to bottom, signs left to right"""
import sys,json; from ladder import *
def vec(p):
    if isinstance(p,dict): v=np.full(24,.004); [v.__setitem__(IX[k],x) for k,x in p.items() if k in IX]; return v
    return np.maximum(np.array(p,float),.001)
def frames(row,s):
    """the row as the decoder wants it: each sign's shares at its place, nothing between"""
    x=np.array([r['x'] for r in row]); t=np.arange(x[0]-2,x[-1]+2,.2*s); P=np.full((len(t),25),1e-6); T=[]
    for r in row:
        j=int(abs(t-r['x']).argmin()); T.append(j)
        for d,w in ((-1,.6),(0,1.),(1,.6)): P[j+d,:24]=np.maximum(P[j+d,:24],w*vec(r['p']))
    return dict(t=t,P=P,s=s),np.array(T)
def climb(d,G,D,n=1000,scr=200):
    s=d.get('size') or 1.1; Q=[];g=[];O=[]
    for r in d['rows']: x=np.array([a['x'] for a in r]); Q.append(np.stack([vec(a['p']) for a in r])); g.append(np.concatenate([[False],np.diff(x)/s>5.4]))
    ix=[i for i,q in enumerate(Q) if len(q)>=3]; S=G.order([Q[i] for i in ix],[g[i] for i in ix],n,rng=np.random.default_rng(1)) if ix else []; z=np.sum(S,0) if len(S) else np.zeros(1); out=dict(name=d['name'],signs=int(sum(map(len,Q))),weight=round(float(sum(q.max(1).sum() for q in Q)),1),order=round(float((1+(z[1:]>=z[0]-1e-9).sum())/len(z)),4) if len(S) else None,rows=[])
    for i,q in enumerate(Q):
        r=dict(signs=len(q),weight=round(float(q.max(1).sum()),2),best=' '.join(LET[v.argmax()]+f'{v.max():.2f}' for v in q));
        if i in ix: x=S[ix.index(i)]; r['order']=round(float((1+(x[1:]>=x[0]-1e-9).sum())/len(x)),4)
        if len(q)>=4 and D is not None:
            F,T=frames(d['rows'][i],s); LP,R=decode(D,F['P'],100); W=words(R,LP); r['reading']=line(common(R,LP),F); r['words']=[(w['word'],w['share'],w['fit']) for w in W]
            if W:
                rng = np.random.default_rng(0)
                hits = 0
                for j in range(60):
                    p = scramble(F, T, rng)
                    LP2, S2 = decode(D, F['P'][p], 100, seed=j)
                    hits += bool(words(S2, LP2))
                r['scrambled with a word'] = f'{hits} of 60'
        out['rows'].append(r)
    return out
if __name__=='__main__':
    d=json.load(open(sys.argv[1])); d=d if isinstance(d,list) else [d]; G=Greek(H+'/lm_all.pkl'); D=nb.Dec(H+'/lm_all.pkl',WID); o=[climb(x,G,D) for x in d]
    if len(sys.argv)>2: json.dump(o,open(sys.argv[2],'w'),ensure_ascii=False,indent=1)
    for q in o: print(q['name'],'signs',q['signs'],'weight',q['weight'],'order',q['order']); [print('   ',r) for r in q['rows']]
