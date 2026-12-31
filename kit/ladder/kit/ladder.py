"""One surface up the ladder: rows, grid, signs with their shares, order test, Greek words, lines. Reading only; every result is an AI proposal.
  python3 ladder.py <items.json> <out folder> [seconds]
items: [{"key":"sample__surface","v3w":png,"v5w":png,            written side, Reader V3 and V5 on one grid, 0 = no papyrus
         "v3b":png,"v5b":png,                                    the back (left out: only the written side)
         "mm":0.0374, "mirror":true if the stored written side must be mirrored to read, "mask":png of the traced sheet (optional),
         "rows":[[x0,y0,x1,y1],...]  rows by eye in map pixels of the picture as read (optional; otherwise found from the strokes)}]
For each side the picture is read as given, turned by 180 degrees, mirrored and both; mirrored ones are the control. out/<key>.json holds everything, out/<key>.txt the short form.
Needs numpy, scipy, opencv-python-headless, numba, onnxruntime (openvino makes it four times as fast) and beside it lad.py, nb.py, lm.py, wid.json, vocab.pkl, lm_all.pkl.xz, B2_f3.onnx."""
import sys,os,json,time; from lad import *; import nb
ALWAYS=bool(os.environ.get('ALWAYS')); SIZES=(.9,1.1,1.35); DOT='\u0323'
def eye(it,shape,o,mm):
    h,w=shape; K=[]
    for x0,y0,x1,y1 in it['rows']:
        if o in (1,2): x0,x1=w-x1,w-x0
        if o==2: pass
        if o in (1,3): y0,y1=h-y0,h-y1
        if o==1: y0,y1=y1,y0
        elif o==2: y0,y1=y1,y0
        th=float(np.degrees(np.arctan2(y1-y0,x1-x0))); M=cv2.getRotationMatrix2D((w/2,h/2),th,1.); c,s=abs(M[0,0]),abs(M[0,1]); W,H_=int(w*c+h*s)+1,int(h*c+w*s)+1; M[0,2]+=W/2-w/2; M[1,2]+=H_/2-h/2; a,b=M@np.array([x0,y0,1.]),M@np.array([x1,y1,1.]); K.append((99.,th,float((a[1]+b[1])/2*mm),float(a[0]*mm),float(b[0]*mm),0.,[[x0*mm,y0*mm],[x1*mm,y1*mm]]))
    return K
def one(maps,ok,mm,R,G,D,K,n=1000,scr=60,seed=0,maxread=8):
    """one side in one orientation"""
    if not K: return dict(rows=[])
    # the letter size: a quick look at three sizes (one height, one ink map), the one with the most sure signs (sum of squared best shares) over the whole sheet; then the full reading
    K=K[:maxread]; z={}
    for s in SIZES: z[s]=sum(float((shares(F,signs(F)).max(1)**2).sum()) for F in (readrow(maps[-1:],ok,mm,c,s,R,dys=(0,)) for c in K) if len(signs(F)))
    s=max(z,key=z.get); O=[]; Q=[];g=[];ix=[]; B={s:[]}
    for c in K:
        F=readrow(maps,ok,mm,c,s,R); T=signs(F); T=T if len(T) else np.zeros(0,int); B[s].append((F,T,shares(F,T) if len(T) else np.zeros((0,24))))
    for i,(F,T,q) in enumerate(B[s]):
        r=dict(row=[round(float(v),2) for v in K[i][:6]],mid=K[i][6],size=s,signs=len(T),weight=round(float(q.max(1).sum()),2) if len(T) else 0.,sure=int((q.max(1)>=.5).sum()) if len(T) else 0,at=[round(float(F['t'][t]),1) for t in T],shares=[' '.join(f'{LET[j]}{v[j]:.2f}' for j in v.argsort()[::-1][:4] if v[j]>=.05) for v in q]); O.append(r)
        if len(T)>=3: ix.append(i); Q.append(q); g.append(np.concatenate([[False],np.diff(F['t'][T])/s>5.4]))
    out=dict(size=s,rows=O)
    if Q:
        S=G.order(Q,g,n);
        for i,x in zip(ix,S): O[i]['order']=round(float((1+(x[1:]>=x[0]-1e-9).sum())/len(x)),4); O[i]['gain']=round(float(x[0]-x[1:].mean()),2)
        z=np.sum(S,0); out['order']=round(float((1+(z[1:]>=z[0]-1e-9).sum())/len(z)),4); out['signs']=int(sum(map(len,Q))); out['weight']=round(float(sum(q.max(1).sum() for q in Q)),1)
    if D is not None:
        rng=np.random.default_rng(seed)
        for i in ix:
            F,T,q=B[s][i]
            if len(T)<4: continue
            LP,S=decode(D,F['P'],100); W=words(S,LP); L=[]; O[i]['reading']=line(common(S,LP),F); w=max([len(x['word']) for x in W],default=0); f=max([x['fit'] for x in W],default=0)
            for j in range(scr if W or ALWAYS else 0): p=scramble(F,T,rng); LP2,S2=decode(D,F['P'][p],100,seed=j+1); L.append(words(S2,LP2))
            O[i]['words']=[dict(x,mm=round(float(F['t'][x['at'][0]]),1),chance=round((1+sum(any(len(y['word'])>=len(x['word']) and y['fit']>=x['fit'] for y in l) for l in L))/(len(L)+1),3)) for x in W]; O[i]['scrambled_with_a_word']=f'{sum(bool(l) for l in L)} of {len(L)}' if L else None
    return out
def line(C,F):
    """plain = the picture gives the letter .50 or more and nine readings in ten have it; dot = weaker; [ ] = the picture alone doesn't show it; - = open"""
    o=''
    for c,t,h,p in C:
        if c=='·': o+=' … '; continue
        if h<.6: o+='-'
        elif p<.05: o+='['+c+']'
        else: o+=c if (p>=.5 and h>=.9) else c+DOT
    return o.replace('][','')
def surface(it,R,G,D,n=1000):
    t=time.time(); out=dict(key=it['key'],sides={}); mm=it.get('mm',.0374)
    for side,ks in (('written',('v3w','v5w')),('back',('v3b','v5b'))):
        if not it.get(ks[0]) and not it.get(ks[1]): continue
        a,ok=load(it if side=='written' else dict(it,mirror=not it.get('mirror',False)),ks); m=np.mean(a,0)/255; z=dict(papyrus_cm2=round(float(ok.sum())*mm*mm/100,2),grid=grid(m,ok,mm)); base=eye(it,ok.shape,0,mm) if it.get('rows') and side=='written' else None
        for o in range(4 if side=='written' else 2):
            b=[turn(x,o).copy() for x in a]; k=turn(ok,o).copy(); K=eye(it,ok.shape,o,mm) if base else [r for r in rows(turn(m,o).copy(),k,mm,nmax=8) if r[0]>=2.5]; z[ORI[o]]=one(b,k,mm,R,G,D if o<2 else None,K,n)
        out['sides'][side]=z
    out['seconds']=round(time.time()-t); return out
def short(r):
    L=[r['key']]
    for sd,z in r['sides'].items():
        g=z['grid']; L.append(f"  {sd}: {z['papyrus_cm2']} cm2; grid "+(f"rows {g['pitch']} mm apart, slant {g['angle']}, chance {g['chance']}" if g else 'too few strokes'))
        for o in ORI:
            y=z.get(o)
            if y is None: continue
            if not y['rows']: L.append(f'    {o}: no row'); continue
            L.append(f"    {o}: rows {len(y['rows'])}, letter size {y['size']}, signs {y.get('signs',0)}, weight {y.get('weight',0)}, order test {y.get('order')}")
            for q in y['rows']: L.append(f"      y {q['row'][2]} x {q['row'][3]}-{q['row'][4]} | signs {q['signs']} sure {q['sure']} weight {q['weight']} order {q.get('order')} | {q.get('reading','')} | "+'; '.join(f"{w['word']} share {w['share']} fit {w['fit']} chance {w['chance']}" for w in q.get('words',[]))+(f" | scrambled {q['scrambled_with_a_word']}" if q.get('words') else ''))
    return '\n'.join(L)
if __name__=='__main__':
    I=json.load(open(sys.argv[1])); out=sys.argv[2]; tm=float(sys.argv[3]) if len(sys.argv)>3 else 1e9; os.makedirs(out,exist_ok=True); lmf=os.environ.get('LM',H+'/lm_all.pkl'); G=Greek(lmf); D=nb.Dec(lmf,WID); RR={}; t0=time.time()
    for it in I:
        f=f"{out}/{it['key']}.json"
        if os.path.exists(f): continue
        if time.time()-t0>tm: print('time is up, run again to go on'); break
        k=it.get('reader','B2_f3'); RR.setdefault(k,Reader(f'{H}/{k}.onnx')); r=surface(it,RR[k],G,D); json.dump(r,open(f,'w'),ensure_ascii=False,indent=1); open(f[:-4]+'txt','w').write(short(r)); print(short(r),f"\n  {r['seconds']} s",flush=True)
