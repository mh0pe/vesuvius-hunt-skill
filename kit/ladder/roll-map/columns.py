"""A whole traced scroll laid out in columns and lines. AI work; no letters.
python3 columns.py lay   SCROLL POSDIR MAPDIR[,MAPDIR2] OUT      every sheet at its place in the roll, .2 mm a point, written side and back: OUT.npz
python3 columns.py gaps  OUT [processes]      bare gaps between columns: the best chain of gaps for every distance from 40 to 100 mm, against the same ink with its pieces put in another order; the upper half against the lower; the back
                  EXPECT=72,80 in front of it: also counts luck at a column distance known beforehand from one sheet; N=200 more tries
python3 columns.py lines OUT [processes]      line distance, height and strength in each column, front and back, against 40 times the same strips pushed up or down by lot; OUT-columns.csv
python3 columns.py picture OUT "PHerc. NNN" OUT.png      the roll in strips, gaps blue, lines red
S = mm along the papyrus, large = outside; text runs from large to small. Heights in mm."""
import sys,os,csv,json,numpy as np,cv2; from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); cv2.setNumThreads(1); mm=.2
def lay(sc,pd,md,out,step=300):
    from roll import Roll
    R=Roll(sc,pd,md); T=R.turns.values(); S1=int(np.ceil(max(R.S(t[0]) for t in T)/20)*20); S0=int(np.floor(min(R.S(t[1]) for t in T)/20)*20); z=[(a[1][a[2]].min(),a[1][a[2]].max()) for a in (R.pos(j) for j in R.J)]; h0=int(min(a for a,_ in z)//5*5); h1=int(max(b for _,b in z)//5*5+5)
    F=[];K=[]
    for s in range(S1,S0,-step):
        o,_,_=R.joined(max(s-step,S0),s,h0,h1,mm=mm,say=None); g=lambda a,b:np.where(np.minimum(a,b)>0,(a+b)/2,0); F.append(g(o[0],o[1])); K.append(g(o[2],o[3])); print(s,round(float((F[-1]>0).sum()*mm*mm/100),1),'cm2',flush=True)
    np.savez_compressed(out+'.npz',f=np.concatenate(F,1).astype('u1'),b=np.concatenate(K,1).astype('u1'),S1=S1,S0=S0,h0=h0,h1=h1,mm=mm,turn=np.array([R.c(R.turn_at(s)) for s in range(S1,S0,-10)]))
def load(o): d=np.load(o+'.npz'); return d['f'].astype('f4'),d['b'].astype('f4'),float(d['S1']),float(d['h0']),float(d['h1']),d
def cols(p,lo=None,hi=None):
    ok=p>0; v=p[ok]; lo=100 if lo is None else lo; hi=170 if hi is None else hi; ink=np.where(ok,np.clip((p-lo)/(hi-lo),0,1),0); H,n=len(p),p.shape[1]//5; return ink[:,:n*5].reshape(H,n,5).sum(2),ok[:,:n*5].reshape(H,n,5).sum(2)
def con(a,c,w=8,side=20):
    "at each mm of papyrus: how much less ink stands here, over w mm, than in the 20 mm on either side; band by band of 5 mm, so that missing papyrus is no gap"
    k=lambda m:np.convolve(m,np.ones(w),'same'); kk=np.ones(2*side+w); kk[side:side+w]=0; o=[];g=[]
    for i in range(0,len(a)-24,25):
        x,y=a[i:i+25].sum(0),c[i:i+25].sum(0); m,mc,n,nc=k(x),k(y),np.convolve(x,kk,'same'),np.convolve(y,kk,'same'); u=(mc>.5*125*w)&(nc>.4*250*side); o.append(np.where(u,n/np.maximum(nc,1)-m/np.maximum(mc,1),0)); g.append(u)
    o,g=np.array(o),np.array(g); s=o[g].std() if g.any() else 1; return (o*g).sum(0)/s/np.sqrt(np.maximum(g.sum(0),3)),g.sum(0)
def chain(v,m0,sg=2.5):
    n=len(v); D=np.arange(int(m0)-5,int(m0)+7); pen=.25*((D-m0)/sg)**2; B=v.astype(float).copy(); P=np.full(n,-1)
    for i in range(D[0],n):
        q=i-D; q=q[q>=0]; c=B[q]-pen[:len(q)]; j=int(c.argmax())
        if c[j]>0: B[i]=v[i]+c[j]; P[i]=i-D[j]
    e=n-D[-1]+int(B[-D[-1]:].argmax()); s=B[e]; o=[]
    while e>=0: o.append(e); e=P[e]
    return s,o[::-1]
M0=np.arange(40,101,2.)
def other(v,rng):
    cut=[0]
    while cut[-1]<len(v): cut.append(cut[-1]+int(rng.integers(30,91)))
    P=[np.arange(p,min(q,len(v))) for p,q in zip(cut[:-1],cut[1:])]; return v[np.concatenate([P[i] for i in rng.permutation(len(P))])]
def _null(a): v,s=a; r=np.random.default_rng(s); w=other(v,r); return [chain(w,m)[0] for m in M0]
def look(v,o,g):
    r=np.array([v[np.clip(np.array(o)+e,0,len(v)-1)].sum() for e in range(-31,32)]); q=np.delete(r,range(22,41)); return dict(same=round(float(r[31]),1),within4=round(float(r[27:36].max()),1),best_at_mm=int(r.argmax()-31),others_mean=round(float(q.mean()),1),others_spread=round(float(q.std()),1))
def gaps(out,np_=3,N=int(os.environ.get('N',60))):
    f,b,S1,h0,h1,d=load(out); a,c=cols(f); ab,cb=cols(b); v,g=con(a,c); vb,_=con(ab,cb); t=np.array([chain(v,m)[0] for m in M0]); tb=np.array([chain(vb,m)[0] for m in M0])
    with Pool(np_) as p: n=np.array(p.map(_null,[(v,s) for s in range(N)]))
    z=(t-n.mean(0))/n.std(0); zn=((n-n.mean(0))/n.std(0)).max(1); i=int(z.argmax()); s,o=max((chain(v,m) for m in np.arange(M0[i]-2,M0[i]+2.1,.5)),key=lambda q:q[0]); D=np.diff(o)
    print('columns: best distance %.0f mm, %.1f spreads over the other orders; luck reaches as much in %d of %d (over all distances)'%(M0[i],z[i],(zn>=z[i]).sum(),N));
    if os.environ.get('EXPECT'): e0,e1=map(float,os.environ['EXPECT'].split(',')); u=(M0>=e0)&(M0<=e1); q=((n-n.mean(0))/n.std(0))[:,u].max(1); print('  at the distance known before (%.0f to %.0f mm): %.1f, luck reaches as much in %d of %d'%(e0,e1,z[u].max(),(q>=z[u].max()).sum(),N))
    print('  by distance:',' '.join(f'{int(m)}:{q:.1f}' for m,q in zip(M0,z))); zb=(tb-n.mean(0))/n.std(0); print('  back at the same distance %.1f, its best %.1f at %d mm'%(zb[i],zb.max(),M0[zb.argmax()]))
    y=np.flatnonzero((f>0).mean(1)>.05); mid=int(np.median(np.repeat(y,((f[y]>0).mean(1)*100).astype(int)))); r={}
    top=np.zeros((len(a),1)); top[:mid-5]=1; low=np.zeros((len(a),1)); low[mid+5:]=1; vt,_=con(a*top,c*top); vl,_=con(a*low,c*low); bt,_=con(ab*top,cb*top); bl,_=con(ab*low,cb*low)
    for nm,x,w in (('upper half to lower half',vt,vl),('lower to upper',vl,vt),('front upper to back lower',vt,bl),('back upper to back lower',bt,bl)): r[nm]=look(w,chain(x,M0[i])[1],None); print('  gaps found on one part, looked up on the other:',nm,r[nm])
    json.dump(dict(distance=float(M0[i]),z=float(z[i]),luck=int((zn>=z[i]).sum()),of=N,z_by_distance=dict(zip(map(int,M0),z.round(2).tolist())),back=float(zb[i]),split=r,gap_S=[round(S1-k-.5,1) for k in o],contrast=[round(float(v[k]),1) for k in o]),open(out+'-gaps.json','w'),indent=1); print('  gaps at S',[round(S1-k-.5) for k in o])
def strips(a,c,i0,i1,w=3):
    n=(i1-i0)//w; A=a[:,i0:i0+n*w].reshape(len(a),n,w).sum(2); C=c[:,i0:i0+n*w].reshape(len(a),n,w).sum(2); ok=C>w*2; r=np.where(ok,A/np.maximum(C,1),0); k=np.ones(41)
    for j in range(n): m=np.convolve(r[:,j],k,'same')/np.maximum(np.convolve(ok[:,j]*1.,k,'same'),1e-6); r[:,j]=np.where(ok[:,j],r[:,j]-m,0)
    return r,ok
def comb(r,H,Ps):
    n=r.shape[1]; u=np.linspace(-.5,.5,n); s=np.sqrt((r**2).sum()); best=(-9.,0,0,0)
    if s==0: return best
    for P in Ps:
        Z=(r*np.exp(2j*np.pi*H[:,None]/P)).sum(0)
        for sl in (-1.5,-.75,0,.75,1.5):
            z=(Z*np.exp(-2j*np.pi*sl*u/P)).sum(); t=abs(z)/s*2**.5
            if t>best[0]: best=(t,P,sl,float(np.angle(z)/2/np.pi*P%P))
    return best
def _col(a):
    out,i,j,P0,P1=a; f,b,S1,h0,h1,d=load(out) if not hasattr(_col,'d') or _col.d[0]!=out else _col.d[1]; _col.d=(out,(f,b,S1,h0,h1,d)); H=h1-np.arange(len(f))*mm; Ps=np.arange(P0,P1+.01,.1); rng=np.random.default_rng(i+7); o=[]
    for p in (f,b):
        a_,c_=cols(p[:,i*5:j*5]); r,ok=strips(a_,c_,0,j-i); t=comb(r,H,Ps); n=[]
        for _ in range(40): q=np.stack([np.roll(r[:,k],int(rng.integers(-32,33))) for k in range(r.shape[1])],1); n.append(comb(q,H,Ps)[0])
        n=np.array(n); o+=[round(t[1],1),round(t[3],1),round(float((t[0]-n.mean())/(n.std()+1e-9)),1),int((n>=t[0]).sum())]
    return [round(S1-i),round(S1-j),round(float((f[:,i*5:j*5]>0).sum()*mm*mm/100),1)]+o
def lines(out,np_=3,P0=4.,P1=8.):
    G=json.load(open(out+'-gaps.json')); S1=load(out)[2]; k=[int(round(S1-s-.5)) for s in G['gap_S']]
    with Pool(np_) as p: R=p.map(_col,[(out,a+4,b-4,P0,P1) for a,b in zip(k[:-1],k[1:])])
    w=csv.writer(open(out+'-columns.csv','w')); w.writerow('column,S_left_mm,S_right_mm,papyrus_cm2,line_distance_mm,height_of_a_line_mm,strength,shuffles_as_good_of_40,back_distance_mm,back_height_mm,back_strength,back_as_good_of_40'.split(',')); [w.writerow([n]+r) for n,r in enumerate(R,1)]
    g=[r for r in R if r[2]>=8]; y=[r for r in g if r[6]==0]; print('columns with 8 cm2 or more:',len(g),'| lines at 0 of 40: front',len(y),'distance',sorted(r[3] for r in y),'| back',sum(r[10]==0 for r in g),'distance',sorted(r[7] for r in g if r[10]==0)); print('middle strength front',np.median([r[5] for r in g]),'back',np.median([r[9] for r in g])); print('strongest:',[(n,r[3],r[5]) for n,r in sorted(enumerate(R,1),key=lambda q:-q[1][5])[:10]])
def picture(out,title,png,W=700):
    from PIL import Image,ImageDraw,ImageFont
    def font(size):
        try: return ImageFont.truetype('DejaVuSans.ttf',size)
        except OSError: return ImageFont.load_default()
    f,b,S1,h0,h1,d=load(out); R=list(csv.DictReader(open(out+'-columns.csv'))); G=json.load(open(out+'-gaps.json'))['gap_S']; T=font; k=2.6; Hh=int((h1-h0)*k); E=float(d['S0']); rows=[]; a=max(G[0]+12,0) if G[0]+30<S1 else S1; a=S1 if S1-G[0]>14 else G[0]+12
    while a>E+15: rows.append((a,a-W)); q=[s for s in G if a-W+4<s<a-60]; a=(min(q)+8) if q and a-W>E else a-W
    im=Image.new('RGB',(int(W*k)+30,96+len(rows)*(Hh+58)),(255,255,255)); D=ImageDraw.Draw(im); D.text((14,10),f'{title}: the papyrus traced so far, laid out flat, {(S1-E)/1000:.1f} metres in {len(rows)} strips',fill=(20,20,20),font=T(25)); D.text((14,46),'Blue: bare gaps between columns, found by count. Red ticks: heights of lines, where the count shows them. Text runs from left to right, strip after strip. No letters are claimed.',fill=(80,80,80),font=T(17))
    for n,(a,b_) in enumerate(rows):
        x0,x1=int(round((S1-a)/mm)),int(round((S1-b_)/mm)); p=np.zeros((len(f),x1-x0),'f4'); u,v_=max(x0,0),min(x1,f.shape[1]); p[:,u-x0:v_-x0]=f[:,u:v_]; m=(p>0).astype('f4'); z=(int(W*k),Hh); q=cv2.resize(p*m,z,interpolation=cv2.INTER_AREA); g=cv2.resize(m,z,interpolation=cv2.INTER_AREA); q=np.where(g>.3,q/np.maximum(g,.01),0); v=np.where(g>.3,250*(1-np.clip((q-60)/95,0,1)),0); y=92+n*(Hh+58); im.paste(Image.fromarray(np.stack([np.where(g>.3,v,238),np.where(g>.3,v*.97,236),np.where(g>.3,v*.92,232)],2).astype('u1')),(14,y))
        for s in G:
            if b_<=s<=a: D.line([(14+(a-s)*k,y-4),(14+(a-s)*k,y+Hh+4)],fill=(40,90,220),width=2)
        for r in R:
            s0,s1=float(r['S_left_mm'])+4,float(r['S_right_mm'])-4; X0,X1=14+(a-s0)*k,14+(a-s1)*k
            if X0<10 or X1>20+W*k: continue
            D.text(((X0+X1)/2-10,y+Hh+6),r['column'],fill=(40,90,220),font=T(18))
            if int(r['shuffles_as_good_of_40'])==0:
                P=float(r['line_distance_mm']); h=h0+(float(r['height_of_a_line_mm'])-h0)%P
                while h<h1-1:
                    yy=int((h1-h)/mm); seg=f[max(0,yy-8):yy+8,int((S1-s0)/mm):int((S1-s1)/mm)]
                    if seg.size and (seg>0).mean()>.25: D.line([(X0+3,y+(h1-h)*k),(X0+11,y+(h1-h)*k)],fill=(215,40,30),width=2)
                    h+=P
    im.quantize(40,dither=Image.Dither.NONE).save(png,optimize=True); print(im.size,os.path.getsize(png))
if __name__=='__main__':
    a=sys.argv[1:]
    if len(a)<2: print(__doc__); sys.exit()
    dict(lay=lambda:lay(*a[1:5]),gaps=lambda:gaps(a[1],int(a[2]) if len(a)>2 else 3),lines=lambda:lines(a[1],int(a[2]) if len(a)>2 else 3),picture=lambda:picture(*a[1:4]))[a[0]]()
