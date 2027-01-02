"""Which Greek words could a short row be? Every word, word end, word start, middle of a long word or run of short words that fits the shapes, ranked.
  python3 fitrow.py rows.json [out.json]      one or more rows
  python3 fitrow.py <folder> [part of]        every row file of the hunts in it, <name>.words.csv beside each;  python3 fitrow.py <folder> table   writes WORDS.csv
rows.json: one row or a list of rows
 {"name":"example row",
  "slots":[{"x":3.6,"w":1.0,"p":{"Ι":.66,...}},      shares of the letter reader, or
           {"x":5.8,"letters":"ΕΣ"},                  the letters the shape allows by eye (the first one counts most), or
           {"x":8.0},                                  a sign whose shape says nothing: any letter
           {"x":10.1,"p":{...},"letters":"ΤΓ"},       both: only these letters, weighted by the shares
           {"x":21.0,"p":{...},"scribe_sign":.4},      may be a star, dash, wedge or other sign of the scribe (.4 = how likely) and not a letter: shown as *
           {"gap":[0,2]}],                             room in which between 0 and 2 letters may have stood
  "mirrored":[...]}                                    the same row read in a mirror (optional, a comparison)
The row may start and end inside a word. Lines from left to right as read. A result is a proposal: the picture decides a letter, never the word."""
import sys,os,json,pickle,itertools,collections; import numpy as np
from lm import language_asset
HERE=os.path.dirname(os.path.realpath(__file__)); LET='ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ'; IX={c:i for i,c in enumerate(LET)}; IX['Ϲ']=IX['Σ']; IX['C']=IX['Σ']
EPS=.12; DIV=.5; HW=4.; UNK=.04; SIGN=.005; ROOM=1      # share kept for "the shape misleads", how far common letters are held back, weight of a papyrus word, share of words in no list, how often a scribe's sign stands between words
UPR=os.environ.get('UPRIGHT','upright'); WITH=np.array([c in 'ΒΓΗΙΚΝΠΡΤΥΦΨ' for c in LET])  # 'upright' treats Ι as evidence for any upright stroke
LSB=lambda a: (a.max()+np.log(np.exp(a-a.max()).sum())) if len(a) and a.max()>-np.inf else -np.inf
class Words:
    def __init__(s,f=None,drop=(),nmax=16):
        with open(f or language_asset("words.pkl"), "rb") as stream:
            d = pickle.load(stream)
        h=collections.Counter(d['herc'])
        for k in drop: h.subtract(d['per'].get(k,{}))
        s.herc={w:c for w,c in h.items() if c>0}; s.pers=d['perseus']; C=collections.Counter()
        for w,c in s.pers.items():
            if len(w)>1 or w in 'ΟΗΩΑ': C[w]+=c
            elif w in 'ΔΤΓΜΘΚΠΣ': C[w]+=c*.5
        for w,c in s.herc.items():
            if len(w)>1 or w in 'ΟΗΩ': C[w]+=HW*c
        s.C=C; s.N=sum(C.values()); s.S=sum(c*len(w) for w,c in C.items()); fr=np.zeros(24)
        for w,c in C.items():
            for x in w: fr[IX[x]]+=c
        fr[fr == 0] = .5  # avoid zero probabilities for letters missing from small corpora
        s.f=fr/fr.sum(); globals()['FR']=s.f; s.W={}; s.SUF={}; s.PRE={}; s.INF={}; suf=[collections.Counter() for _ in range(nmax+1)]; pre=[collections.Counter() for _ in range(nmax+1)]; s.big=d.get('big',{})
        for w,c in C.items():
            L=len(w)
            for k in range(1,min(L-1,nmax)+1): suf[k][w[-k:]]+=c; pre[k][w[:k]]+=c
        g=lambda D: (list(D),np.array([[IX[x] for x in w] for w in D],np.int8),np.log(np.array(list(D.values()),float)))
        for L in range(1,nmax+1):
            D={w:c for w,c in C.items() if len(w)==L}
            if D: s.W[L]=g(D)
            if suf[L]: s.SUF[L]=g(suf[L]); s.PRE[L]=g(pre[L])
        if 1 in s.W: a,b,c=s.W[1]; s.W[1]=(a+['*'],np.vstack([b,[[24]]]).astype(np.int8),np.append(c,np.log(SIGN*s.N)))
        ln=collections.Counter()
        for w,c in C.items(): ln[len(w)]+=c
        s.ln={k:v/s.N for k,v in ln.items()}
    def inf(s,n):
        if n not in s.INF:
            D=collections.Counter()
            for w,c in s.C.items():
                for a in range(1,len(w)-n): D[w[a:a+n]]+=c
            s.INF[n]=(list(D),np.array([[IX[x] for x in w] for w in D],np.int8).reshape(-1,n),np.log(np.array(list(D.values()),float)))
        return s.INF[n]
    def hosts(s,part,kind,k=4):
        """the commonest words behind a visible part"""
        o=[(c,w) for w,c in s.C.items() if len(w)>len(part) and (w.endswith(part) if kind=='end' else w.startswith(part) if kind=='start' else part in w[1:-1])]; return [w for _,w in sorted(o,reverse=True)[:k]]
def vec(p):
    v=np.zeros(24)
    if isinstance(p,dict):
        for c,x in p.items():
            if c in IX: v[IX[c]]=max(v[IX[c]],float(x))
    else: v[:]=p[:24]
    return v
def lik(slot,f):
    """log chance of the shape for each letter, up to a constant. p: shares of the letter reader; eye: how well the shape fits each letter (1, .3, .1); letters: the ones allowed, best first; strength 0 to 1: how plainly the sign stands there"""
    L=[]; p=slot.get('p'); e=slot.get('eye'); l=(slot.get('letters') or '').replace('Ϲ','Σ').replace('C','Σ')
    if p is not None and len(p): v=vec(p); v=v/max(v.sum(),1.) if v.sum()>.05 else v; v=v+max(0.,1-v.sum())*f; L.append(np.log(((1-EPS)*v+EPS*f)/f**DIV))
    if e: v=np.maximum(vec(e),.03); L.append(np.log(v))
    if l and p is None and not e: L.append(np.log(np.array([.7**l.index(c) if c in l else .03 for c in LET])))
    elif l: L=[x+np.log(np.array([1. if c in l else .03 for c in LET])) for x in L]
    if not L: return np.zeros(24)
    x=np.mean(L,0)*(1. if slot.get('strength') is None else .4+.6*float(slot['strength']))
    if UPR!='letter' and LET[int((x+np.log(f)).argmax())]=='Ι': x=np.zeros(24) if UPR=='open' else np.where(WITH,np.maximum(x,x[IX['Ι']]),x)
    return x-LSB(x+np.log(f))
def shape(slot,f):
    """lik with a 25th place: a sign of the scribe (star, dash, wedge), which stands between words like a word of its own"""
    q=min(.98,float(slot.get('scribe_sign') or 0)); return np.append(lik(slot,f),np.log(q/(1-q))-np.log(SIGN/(1-SIGN)) if q>0 else -30.)
def allowed(slot):
    a=allowed0(slot)
    if UPR!='letter' and FR is not None and LET[int((lik0(slot)+np.log(FR)).argmax())]=='Ι': return np.ones(24,bool) if UPR=='open' else a|WITH
    return a
FR=None
def lik0(slot):
    global UPR
    u=UPR; UPR='letter'; x=lik(slot,FR); UPR=u; return x if np.ptp(x)>1e-9 else np.where(np.array(list(LET))=='Ι',-9.,0.)      # a slot that says nothing is no Ι
def allowed0(slot):
    if slot.get('letters'): l=slot['letters'].replace('Ϲ','Σ').replace('C','Σ'); return np.array([c in l for c in LET])
    if slot.get('eye'): v=vec(slot['eye']); return v>=.3 if (v>=.3).any() else np.ones(24,bool)
    if slot.get('p') is not None and len(slot['p']): v=vec(slot['p']); return v>=max(.04,.15*v.max())
    return np.ones(24,bool)
def rowfile(d):
    """an annotated row file as rows for run(): signs with weights by eye and the reader's shares, gaps with the number of letters that have room, neighbours that may be one sign"""
    mm=float(d.get('pixel_mm') or .0374); S=[]
    for i,s in enumerate(d['slots']):
        w=s.get('mm') or ((s['x1']-s['x0'])*mm if s.get('x0') is not None and s.get('x1') is not None else 0.); t=s.get('type') or ('gap' if s.get('gap') else 'cut' if s.get('cut') else 'sign')
        if t=='cut' and not s.get('letters'): continue
        if t=='gap': k=s.get('letters_missing_at_most'); S.append(dict(i=i,gap=[0,int(k) if k is not None else int((w+.6)/2.4)])); continue
        r=next((s[k] for k in ('reader','letter_reader','b2') if s.get(k)),None); st=s.get('strength'); S.append(dict(i=i,x=round((s.get('x0') or 0)*mm,1),c=(s['x0']+s['x1'])/2*mm if s.get('x0') is not None and s.get('x1') is not None else None,eye=s.get('letters') or None,p=r,strength=st if st is not None else (1. if s.get('clear') else .6),scribe_sign=s.get('scribe_sign')))
    while S and 'gap' in S[0]: S=S[1:]
    while S and 'gap' in S[-1]: S=S[:-1]
    J=[]
    for o in d.get('or_together') or []:
        k,q=(o.get('slots'),o) if isinstance(o,dict) else (o,{})
        if k and all(isinstance(x,int) for x in k): J.append((tuple(k),q))
    for i,s in enumerate(d['slots']):
        if isinstance(s.get('or_together_with_slot'),int): k=tuple(sorted((i,s['or_together_with_slot']))); J+=[(k,{})] if k not in [x[0] for x in J] else []
    V=[[]]
    for j in range(len(J)): V+=[v+[j] for v in V if all(not set(range(min(J[j][0]),max(J[j][0])+1))&set(range(min(J[x][0]),max(J[x][0])+1)) for x in v)]
    o=[]
    for v in V[:16]:
        T=[];
        for s in S:
            j=next((x for x in v if min(J[x][0])<=s['i']<=max(J[x][0])),None)
            if j is None: T.append(s)
            elif s['i']==min(J[j][0]): q=J[j][1]; T.append(dict(i=s['i'],x=s.get('x'),c=s.get('c'),eye=q.get('letters'),p=q.get('reader'),strength=.8,joined=len(J[j][0])))
        o.append(T)
    return o
def fit(E,W,best=40,keep=60):
    """E: slots x 24 log chances. Returns the candidates with their share of all readings, the best whole readings, and the weight of Greek against letters in a heap"""
    n=len(E); E=E if E.shape[1]==25 else np.c_[E,np.full(n,-30.)]; r=np.arange(n); lN,lS=np.log(W.N),np.log(W.S); sc=lambda T,a: T[2]+E[np.arange(a,a+T[1].shape[1])[None],T[1]].sum(1); bg=np.array([LSB(e[:24]+np.log(W.f)) for e in E]); cb=np.concatenate([[0],np.cumsum(bg)])
    WD={}; F=np.full(n+1,-np.inf); F[0]=lN-lS; parts=[]
    for a in range(n):
        for L in range(1,n-a+1):
            if L in W.W: v=sc(W.W[L],a)-lN+np.log(1-UNK); WD[a,L]=v
    fs=[[F[0]]]+[[] for _ in range(n)]
    for k in range(1,n+1):
        if k in W.SUF and k<=n: v=sc(W.SUF[k],0)-lS; parts.append(('end',0,k,v,W.SUF[k][0])); fs[k].append(LSB(v))
    ul=lambda a,L: np.log(UNK*W.ln.get(L,1e-6))+cb[a+L]-cb[a]
    for b in range(1,n+1):
        for a in range(b):
            if (a,b-a) in WD: fs[b].append(F[a]+LSB(WD[a,b-a]))
            fs[b].append(F[a]+ul(a,b-a))
        F[b]=LSB(np.array(fs[b]))
    B=np.full(n+1,-np.inf); B[n]=0.; pr=[]
    for a in range(n-1,-1,-1):
        z=[]; k=n-a
        if k in W.PRE: v=sc(W.PRE[k],a)-lN; pr.append(('start',a,k,v,W.PRE[k][0])); z.append(LSB(v))
        for L in range(1,k+1):
            if (a,L) in WD: z.append(LSB(WD[a,L])+B[a+L])
            z.append(ul(a,L)+B[a+L])
        B[a]=LSB(np.array(z))
    T=W.inf(n); vi=sc(T,0)-lS if len(T[0]) else np.array([-np.inf]); Zs=[F[0]+B[0],LSB(vi)]+[LSB(v)+B[k] for _,_,k,v,_ in parts]; Z=LSB(np.array(Zs)); O=[]
    for (a,L),v in WD.items():
        m=v+F[a]+B[a+L]-Z
        for i in np.argsort(-m)[:best]: O.append((float(np.exp(m[i])),'word',a,W.W[L][0][i],float(E[np.arange(a,a+L),W.W[L][1][i]].sum()-cb[a+L]+cb[a])))
    for kind,a,k,v,N in parts+pr:
        m=v+(B[k] if kind=='end' else F[a])-Z
        for i in np.argsort(-m)[:best]: O.append((float(np.exp(m[i])),kind,a,N[i],0.))
    if len(T[0]):
        m=vi-Z
        for i in np.argsort(-m)[:best]: O.append((float(np.exp(m[i])),'middle',0,T[0][i],0.))
    # the best whole readings
    X=[[(F[0],())]]+[[] for _ in range(n)]
    parts_by_k={k_:v_ for _,_,k_,v_,_ in parts}
    for k in range(1,n+1):
        if k in W.SUF: v=parts_by_k[k] if k in parts_by_k else sc(W.SUF[k],0)-lS; X[k]+=[(v[i],(('end',0,W.SUF[k][0][i]),)) for i in np.argsort(-v)[:best]]
    for b in range(1,n+1):
        for a in range(b):
            if (a,b-a) in WD: v=WD[a,b-a]; t=np.argsort(-v)[:best]; X[b]+=[(s+v[i],h+(('word',a,W.W[b-a][0][i]),)) for s,h in X[a][:keep] for i in t]
        X[b]=sorted(X[b],key=lambda z:-z[0])[:keep]
    R=[(s,h) for s,h in X[n]]
    for kind,a,k,v,N in pr: R+=[(s+v[i],h+(('start',a,N[i]),)) for s,h in X[a][:keep] for i in np.argsort(-v)[:best]]
    if len(T[0]): R+=[(vi[i],(('middle',0,T[0][i]),)) for i in np.argsort(-vi)[:best]]
    R=sorted(R,key=lambda z:-z[0])[:200]; return sorted(O,reverse=True),[(float(np.exp(s-Z)),h) for s,h in R],float(Z-cb[n])
def show(h): return ' '.join({'end':'-','start':'','word':'','middle':'-'}[k]+w+{'end':'','start':'-','word':'','middle':'-'}[k] for k,_,w in h)
def forms(slots):
    """a gap that may hold 0 to 2 letters gives one row for each number"""
    G=[range(s['gap'][0],s['gap'][1]+1) if 'gap' in s else (None,) for s in slots]
    for c in itertools.product(*G): yield [t for s,k in zip(slots,c) for t in ([s] if k is None else [dict(i=s.get('i'),filled=1) for _ in range(k)])]
def room(S,G):
    """log chance of the number of letters put into each gap, from its width in letter steps. The assumed step over n lost letters is n+1 of the row's own steps, give or take .19 of them for each; one gap in twenty may be a blank left by the writer. S: a form, G: the indices of slots that stand right before a gap"""
    K=[(j,s) for j,s in enumerate(S) if s.get('c') is not None]; D=[(b[1]['c']-a[1]['c'],b[0]-a[0]-1,a[1].get('i') in G) for a,b in zip(K,K[1:])]; o=[d for d,n,g in D if not g and n==0 and d>0]
    if not o: return 0.
    p=float(np.median(o)); t=0.
    for d,n,g in D:
        if g: sd=((.19*(n+1))**2+.15**2)**.5; t+=np.log(.95*np.exp(-((d/p-n-1)/sd)**2/2)/sd+.05*(.6 if n<d/p-1 else 0.)+1e-4)
    return float(t)
def count(A,W,least=4):
    """words, ends and starts of at least 4 visible letters whose every letter the shapes allow"""
    n=len(A); r=set();
    for L in range(least,n+1):
        for a in range(0,n-L+1):
            for kind,T in (('word',W.W.get(L)),('end',W.SUF.get(L) if a==0 else None),('start',W.PRE.get(L) if a+L==n else None)):
                if T is None: continue
                ok=A[np.arange(a,a+L)[None],T[1]].all(1)
                for i in np.flatnonzero(ok): r.add((kind,a,T[0][i]))
    T=W.inf(n)
    if n>=least and len(T[0]): r|={('middle',0,T[0][i]) for i in np.flatnonzero(A[np.arange(n)[None],T[1]].all(1))}
    return r
def run(row,W,shuffles=200,seed=0):
    P=[]; V=row.get('variants') or [row['slots']]; LW=[]
    for S,g in [(f,{v[j].get('i') for j in range(len(v)-1) if 'gap' in v[j+1]}) for v in V for f in forms(v)]:
        if len(S)<3 or len(S)>60: continue
        E=np.stack([shape(s,W.f) for s in S]); P.append((S,E)+fit(E,W)); LW.append(room(S,g) if ROOM else 0.)
    if not P: return dict(name=row.get('name'),error='needs 3 to 60 slots')
    z=np.array([p[4] for p in P])+np.array(LW); w=np.exp(z-LSB(z)); M=collections.defaultdict(float); Q=[]; PL={}
    for p,x in zip(P,w):
        I=[t.get('i') if t.get('i') is not None else j for j,t in enumerate(p[0])]; X=[t.get('x') for t in p[0]]
        for m,kind,a,t,g in p[2]:
            if len(t)>=3: K=(kind,I[a],I[a+len(t)-1],t); M[K]+=m*x; PL.setdefault(K,(X[a],X[a+len(t)-1],len(p[0])))
        Q+=[(q*x,h,len(p[0])) for q,h in p[3]]
    Q.sort(key=lambda q:-q[0]); C=sorted(((m,)+k for k,m in M.items()),reverse=True); j=int(w.argmax()); S,E=P[j][:2]; n=len(S); A=np.stack([allowed(s) for s in S]); fits=count(A,W); rng=np.random.default_rng(seed); known=[i for i,s in enumerate(S) if s.get('p') is not None or s.get('letters') or s.get('eye')]; cs=[];zs=[]
    KN=[[i for i,s in enumerate(p[0]) if s.get('p') is not None or s.get('letters') or s.get('eye')] for p in P]; top=max(p[4]+l for p,l in zip(P,LW)); ids=sorted({t.get('i') if t.get('i') is not None else i for p,k in zip(P,KN) for i,t in enumerate(p[0]) if i in k})
    for i in range(shuffles):       # until 17:30 UTC, Dec 24, only the cut that suits the line best was shuffled, so a row with signs that can be cut two ways, or a hole, beat its shuffles too easily. Now every cut is shuffled the same way and the best of them is taken, as for the line itself
        if len(P)==1: o=np.arange(n); o[known]=rng.permutation(known); zs.append(fit(E[o],W,best=1,keep=1)[2]+LW[0]); O_=o
        else:
            rk=dict(zip(ids,rng.permutation(len(ids)))); q=[]
            for c,(p,k) in enumerate(zip(P,KN)):
                o=np.arange(len(p[0])); o[k]=sorted(k,key=lambda x:rk[p[0][x].get('i') if p[0][x].get('i') is not None else x]); q.append(fit(p[1][o],W,best=1,keep=1)[2]+LW[c])
                if c==j: O_=o
            zs.append(max(q))
        if i<25: cs.append(len(count(A[O_],W)))
    out=dict(name=row.get('name'),slots=n,open_slots=n-len(known),allowed=[''.join(LET[i] for i in np.flatnonzero(a)) if a.sum()<24 else '?' for a in A],words=[],readings=[dict(share=round(q,4),text=show(h),length=l) for q,h,l in Q[:8]],fit_in_all=len(fits),fit_in_all_words=len({f for f in fits if f[0]=='word'}),shuffled_fit_mean=round(float(np.mean(cs)),1),greek_weight=round(float(P[j][4]),2),cuts=len(P),shuffled_as_good=f"{sum(x>=top-1e-9 for x in zs)} of {shuffles}")
    for m,kind,a,e,t in C:
        if len(t)<4 and not (n<=5 and len(t)>=3): continue
        x0,x1,_=PL[kind,a,e,t]; d=dict(share=round(m,4),kind=kind,place=f'{x0} to {x1} mm' if x0 is not None and x1 is not None else f'signs {a+1} to {e+1}',letters=t,herculaneum=W.herc.get(t,0) if kind=='word' else None,classical=W.pers.get(t,0) if kind=='word' else None)
        if kind!='word': d['for example']=W.hosts(t,kind)
        out['words'].append(d)
        if len(out['words'])>=10: break
    # which slot decides: the one whose letter the best readings disagree on most
    H=[]
    for i in range(n):
        L=collections.defaultdict(float); ex={}
        for q,h,l in Q:
            if l!=n: continue
            s=''.join(t for _,_,t in h); L[s[i]]+=q; ex.setdefault(s[i],show(h))
        t=sum(L.values()); p=np.array(list(L.values()))/max(t,1e-9); H.append((float(-(p*np.log2(p+1e-12)).sum()),i,sorted(((round(v/max(t,1e-9),2),c,ex[c]) for c,v in L.items()),reverse=True)[:4]))
    h=max(H); out['deciding_slot']=dict(slot=h[1]+1,x=S[h[1]].get('x'),if_it_is=[f'{c}: {e} ({v})' for v,c,e in h[2]])
    if row.get('mirrored'):
        r=run(dict(name='mirrored',slots=row['mirrored']),W,60,seed); out['mirrored']={k:r.get(k) for k in ('fit_in_all','greek_weight','shuffled_as_good')}; out['mirrored']['best']=[x['letters'] for x in r.get('words',[])[:3]]
    return out
def text(o):
    if 'error' in o: return f"{o['name']}: {o['error']}"
    L=[f"{o['name']}: {o['slots']} signs ({o['open_slots']} say nothing); allowed {' '.join(o['allowed'])}"]
    L+=[f"  {i+1}. {'-' if w['kind'] in ('end','middle') else ''}{w['letters']}{'-' if w['kind'] in ('start','middle') else ''}  {w['place']}, share {w['share']}"+(f", {w['herculaneum']} times in the papyrus texts, {w['classical']} in the general texts" if w['kind']=='word' else f", as in {', '.join(w['for example'])}") for i,w in enumerate(o['words'][:6])]
    L+=['  whole row: '+' | '.join(f"{r['text']} ({r['share']})" for r in o['readings'][:5]),f"  fit in all: {o['fit_in_all']} ({o['fit_in_all_words']} whole words of 4 letters or more); shuffled rows {o['shuffled_fit_mean']}; as Greek as this in {o['shuffled_as_good']} shuffled rows"+(f"; mirrored {o['mirrored']['fit_in_all']}, {o['mirrored']['shuffled_as_good']}, best {', '.join(o['mirrored']['best'])}" if o.get('mirrored') else ''),f"  sign {o['deciding_slot']['slot']} decides: "+'; '.join(o['deciding_slot']['if_it_is'])]
    return '\n'.join(L)
def folder(D,part=0,of=1,shuffles=120):
    """every row file of a folder: writes <name>.words.csv beside it"""
    import csv,glob; W=None
    for f in sorted(glob.glob(D+'/*.json'))[part::of]:
        o=f[:-5]+'.words.csv'
        if os.path.exists(o) and os.path.getmtime(o)>os.path.getmtime(f): continue
        W=W or Words(); d=json.load(open(f)); n=os.path.basename(f)[:-5]
        try: r=run(dict(name=n,variants=rowfile(d)),W,shuffles)
        except Exception as e: print(n,repr(e)); continue
        if 'error' in r: print(n,r['error']); continue
        t=o+'.part'; w=csv.writer(open(t,'w',newline='')); w.writerow(['rank','candidate','kind','signs','share_of_all_readings','times_in_herculaneum_texts','times_in_classical_texts','for_example'])
        for i,x in enumerate(r['words']): w.writerow([i+1,('-' if x['kind'] in ('end','middle') else '')+x['letters']+('-' if x['kind'] in ('start','middle') else ''),x['kind'],x['place'],x['share'],x['herculaneum'],x['classical'],' '.join(x.get('for example',[]))])
        w.writerow([]); w.writerow(['whole row','share_of_all_readings']); [w.writerow([x['text'],x['share']]) for x in r['readings'][:5]]; w.writerow([]); q=r['deciding_slot']
        for k,v in (('signs',r['slots']),('letters allowed',' '.join(r['allowed'])),('words, ends and starts of 4 letters or more that fit',r['fit_in_all']),('whole words of 4 letters or more that fit',r['fit_in_all_words']),('the same for shuffled rows, mean',r['shuffled_fit_mean']),('shuffled rows that look as Greek as this',r['shuffled_as_good']),('sign that decides',f"{q['slot']} (at {q['x']} mm): "+'; '.join(q['if_it_is']))): w.writerow([k,v])
        os.makedirs(D+'/fit',exist_ok=True); json.dump(r,open(f'{D}/fit/{n}.json','w'),ensure_ascii=False); w=None; os.replace(t,o); print(text(r)+'\n',flush=True)
def table(D):
    """WORDS.csv: one line a row and way up"""
    import csv,glob; R={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob(D+'/fit/*.json')}; O=[]
    for n,r in sorted(R.items()):
        d=json.load(open(f'{D}/{n}.json')); b,wu=n.rsplit('-',1)
        if d.get('control') or 'mirror' in wu: continue
        m=next((R[k] for k in (b+'-mirrored' if wu=='stored' else b+'-mirrored-turned',b+'-mirrored') if k in R),None); q=r['deciding_slot']; c=lambda x:('-' if x['kind'] in ('end','middle') else '')+x['letters']+('-' if x['kind'] in ('start','middle') else '')
        O.append([d.get('scroll'),b,d.get('way_up'),r['slots'],' | '.join(f"{c(x)} ({x['share']})" for x in r['words'][:5]),' | '.join(f"{x['text']} ({x['share']})" for x in r['readings'][:3]),r['fit_in_all'],m and m['fit_in_all'],r['shuffled_fit_mean'],r['shuffled_as_good'],m and m['shuffled_as_good'],f"{q['slot']} (at {q['x']} mm)",'; '.join(q['if_it_is'])])
    w=csv.writer(open(D+'/WORDS.csv.part','w',newline='')); w.writerow(['scroll','row','way_up','signs','best_five_with_share_of_all_readings','whole_row_best_three','how_many_fit','fit_mirrored','fit_shuffled_mean','shuffled_rows_as_greek_as_this','mirrored_row_against_its_shuffles','sign_that_decides','what_it_would_make']); [w.writerow(o) for o in O]; w=None; os.replace(D+'/WORDS.csv.part',D+'/WORDS.csv'); print(len(O),'rows in WORDS.csv')
if __name__=='__main__':
    if os.path.isdir(sys.argv[1]):
        if sys.argv[2:]==['table']: table(sys.argv[1])
        else: folder(sys.argv[1],*map(int,sys.argv[2:4]))
        sys.exit()
    d=json.load(open(sys.argv[1])); d=d if isinstance(d,list) else [d]; W=Words(); o=[run(r,W) for r in d]; print('\n\n'.join(map(text,o)))
    if len(sys.argv)>2: json.dump(o,open(sys.argv[2],'w'),ensure_ascii=False,indent=1)
