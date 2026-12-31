"""Every sheet of a traced scroll at its place in the roll: distance along the papyrus and height, from the position files.
AI work.

python3 roll.py places SCROLL POSDIR                                    turn, distance, height and size of every sheet; the length of a turn is fitted from the sheets themselves
python3 roll.py picture SCROLL POSDIR MAPDIR[,MAPDIR2] S0 S1 h0 h1 OUT.png [px a mm]      a stretch of the roll, sheets outlined and named
python3 roll.py join SCROLL POSDIR MAPDIR[,MAPDIR2] S0 S1 h0 h1 OUTDIR j12,j40,...|all    sheets joined into one map at true size (V3, V5, front, back): OUTDIR/R__roll__{v3g,v5r1g}__{rev,fwd}__+0.png, for readlevel.py or any row count
python3 roll.py gaps SCROLL POSDIR MAPDIR j47 [POSDIR2:MAPDIR2:]j02[,j06]  does the first sheet's ink along the roll fit the columns of the others as numbered, or one or two turns off?

S = mm of papyrus from turn 6.5 outwards (large = outside; text runs from large to small, left to right in the pictures). Height in mm of the scan. MAPDIR holds <scroll>__<sheet>[-whole]__<v3g|v5r1g>__<rev|fwd>[__+0].png; depths -4, 0, +4 are averaged where they are there. Where two sheets claim one place, the first named wins (all: those with depths first, then the larger).
Positions: yx and dz are stored times 8; height = (z + dz/8) voxels; where a scroll is stored with low z on top, height is counted from the other end, so that the top of the picture is the top of the sheets as stored. Turn numbers between sheets can be off by one or two: use `gaps`.
ROLL_SCALE=<posdir> takes the length of a turn from another, better set of sheets.
"""
import sys,glob,os,json,re,numpy as np,cv2
cv2.setNumThreads(1); DEP=('+0','+4','-4')
class Roll:
    def __init__(s,scroll,posdir,mapdirs=(),depths=DEP,ref=None):
        s.sc=scroll; s.pd=posdir; s.md=[m for m in (mapdirs.split(',') if isinstance(mapdirs,str) else mapdirs) if m]; s.dep=depths; s.C={}
        s.J=sorted({re.search(r'_(j\d+)_pos',f).group(1) for f in glob.glob(f'{posdir}/{scroll}_j*_pos.npz')},key=lambda j:int(j[1:])); s.um=float(np.load(f'{posdir}/{scroll}_{s.J[0]}_pos.npz')['um']); s.mm=s.um*4/1000
        T=[]
        for j in s.J: t=np.load(f'{posdir}/{scroll}_{j}_pos.npz')['turn'].astype(float); T.append((t[0],t[-1],len(t)))
        T=np.array(T); s.turns={j:tuple(v[:2]) for j,v in zip(s.J,T)}; Z=[np.load(f'{posdir}/{scroll}_{j}_pos.npz')['z'] for j in s.J]; s.up=np.mean([z[-1]>z[0] for z in Z])>.5; s.top=max(float(z.max()) for z in Z)*s.um/1000+5; s.fit(ref)
    def fit(s,ref=None):
        "length of a turn by turn number: running middle value over the sheets, longer sheets weigh more; ref = another Roll whose scale is taken over"
        if ref is not None: s.tt,s.cc=ref.tt,ref.cc
        else:
            X=[];Y=[];W=[]; k=int(round(20/(8*s.um/1000)))
            for j in s.J:
                t=np.load(f'{s.pd}/{s.sc}_{j}_pos.npz')['turn'].astype(float)
                for i in range(0,len(t)-k,k):
                    d=t[i]-t[i+k]
                    if d>.15: X.append((t[i]+t[i+k])/2); Y.append(20/d); W.append(1.)
            X,Y,W=np.array(X),np.array(Y),np.array(W)/np.median(W); s.tt=np.arange(-3,max(X.max(),8)+3,.5); c=[]
            for t in s.tt:
                w=W*np.exp(-.5*((X-t)/2.)**2); o=np.argsort(Y); q=np.cumsum(w[o]); c.append(Y[o][np.searchsorted(q,q[-1]/2)] if q[-1]>3 else np.nan)
            c=np.array(c); g=np.isfinite(c); p=np.polyfit(s.tt[g],c[g],1); c=np.where(g,c,np.maximum(np.polyval(p,s.tt),5)); w=np.ones(9)/9; s.cc=np.convolve(np.pad(c,4,'edge'),w,'valid')
        s.I=np.concatenate([[0],np.cumsum((s.cc[1:]+s.cc[:-1])/2*np.diff(s.tt))]); s.I=s.I-np.interp(6.5,s.tt,s.I)
    def c(s,t): return np.interp(t,s.tt,s.cc)
    def S(s,t): return np.interp(np.asarray(t,float),s.tt,s.I)
    def turn_at(s,S_): return np.interp(S_,s.I,s.tt)
    def pos(s,j):
        q=np.load(f'{s.pd}/{s.sc}_{j}_pos.npz'); z=q['z'][:,None].astype('f8')+(q['dz']/8. if 'dz' in q.files else 0); ok=(q['yx']>0).all(-1); z=np.broadcast_to(z,ok.shape)*s.um/1000; return s.S(q['turn']),(s.top-z if s.up else z),ok
    def files(s,j,r,e):
        for m in s.md:
            F=[f for f in glob.glob(f'{m}/**/{s.sc}__{j}__{r}*__{e}*.png',recursive=True)+glob.glob(f'{m}/**/{s.sc}__{j}-whole__{r}*__{e}*.png',recursive=True)]; D=[f for f in F if f[-6:-4] in s.dep]
            if D or F: return D or F
        return []
    def maps(s,j,faces=('rev','fwd')):
        o=[]
        for e in faces:
            for r in ('v3g','v5r1g'):
                F=s.files(j,r,e)
                if not F: return None,0
                A=[cv2.imread(f,0).astype('f4') for f in F]; ok=np.min(A,0)>0; o.append(np.where(ok,np.maximum(np.mean(A,0),1),0).astype('f4'))
        return o,len(F)
    def joined(s,S0,S1,h0,h1,J='all',mm=None,faces=('rev','fwd'),say=print):
        mm=mm or s.mm; W,H=int((S1-S0)/mm),int((h1-h0)/mm); out=[np.zeros((H,W),'f4') for _ in range(2*len(faces))]; who=np.zeros((H,W),'i2'); K=[j for j in s.J if s.S(s.turns[j][0])>S0 and s.S(s.turns[j][1])<S1] if J=='all' else (J.split(',') if isinstance(J,str) else list(J)); I=[]
        for j in K:
            z=s.pos(j)[1]
            if z.max()<h0 or z.min()>h1: continue
            I.append((-len(s.files(j,'v3g','rev')) if J=='all' else 0,-z.size if J=='all' else 0,j))
        I=sorted(I) if J=='all' else I; info=[]
        for n,(_,_,j) in enumerate(I):
            M,nd=s.maps(j,faces)
            if M is None: continue
            sm,z,ok=s.pos(j); sm=np.minimum.accumulate(sm-np.arange(len(sm))*1e-6); u=S1-np.arange(W)*mm; v=h1-np.arange(H)*mm; xs=np.interp(-u,-sm,np.arange(len(sm)),left=-9,right=-9); mx=np.repeat((xs*2)[None],H,0).astype('f4'); my=np.full((H,W),-9,'f4')
            for i in np.flatnonzero(xs>=0):
                c=min(int(round(xs[i])),ok.shape[1]-1); g=np.flatnonzero(ok[:,c])
                if len(g)<8: continue
                my[:,i]=np.interp(-v,-np.minimum.accumulate(z[g,c]-np.arange(len(g))*1e-6),g*2.,left=-9,right=-9)
            put=None
            for f in range(len(M)):
                r=cv2.remap(M[f],mx,my,cv2.INTER_LINEAR,borderValue=0)
                if put is None: e=cv2.remap((M[f]>0).astype('f4'),mx,my,cv2.INTER_LINEAR,borderValue=0)>.99; put=e&(who==0)
                out[f][put]=np.maximum(r[put],1)
            who[put]=n+1; info.append(dict(sheet=j,id=n+1,depths=nd,cm2=round(float(put.sum())*mm*mm/100,2))); say and say(j,nd,'depths',info[-1]['cm2'],'cm2')
        return out,who,info
if __name__=='__main__':
    a=sys.argv[1:]
    if len(a)<3: print(__doc__); sys.exit()
    c,sc,pd=a[:3]; ref=os.environ.get('ROLL_SCALE'); R=Roll(sc,pd,a[3] if len(a)>3 and c!='places' else (),ref=Roll(sc,ref) if ref else None); print(f'{sc}: {len(R.J)} sheets, one turn = '+', '.join(f'{R.c(t):.0f} mm at {t}' for t in (5,10,20,30,40,60) if t<R.tt[-1]))
    if c=='places':
        for j in R.J: s_,z,ok=R.pos(j); print(j,'turn %.2f to %.2f'%R.turns[j],'S %.0f to %.0f'%(s_[0],s_[-1]),'height %.0f to %.0f'%(z[ok].min(),z[ok].max()),'cm2 %.1f'%(ok.sum()*(8*R.um/1000)**2/100))
    elif c=='picture':
        S0,S1,h0,h1=map(float,a[4:8]); k=float(a[9]) if len(a)>9 else 6; o,who,info=R.joined(S0,S1,h0,h1,mm=1/k,faces=('rev',)); p=np.where(np.minimum(*o)>0,(o[0]+o[1])/2,0); v=np.where(p>0,255*(1-np.clip((p-55)/115,0,1)),225).astype('u1'); v=cv2.cvtColor(v,cv2.COLOR_GRAY2BGR)
        for i in info:
            m=cv2.morphologyEx((who==i['id']).astype('u1'),cv2.MORPH_CLOSE,np.ones((9,9))); cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            if not cs: continue
            b=max(cs,key=cv2.contourArea); cv2.drawContours(v,[b],-1,(0,120,255) if i['depths']>1 else (60,160,60),1); x,y,_,_=cv2.boundingRect(b); cv2.putText(v,i['sheet'],(x+4,y+14),0,.45,(0,0,220),1)
        for s_ in range(int(S0)//20*20,int(S1)+1,20): x=int((S1-s_)*k); cv2.line(v,(x,0),(x,8),(0,0,255),2); cv2.putText(v,str(s_),(x+2,v.shape[0]-6),0,.45,(0,0,255),1)
        for h in range(int(h0)//10*10,int(h1)+1,10): y=int((h1-h)*k); cv2.line(v,(0,y),(8,y),(0,0,255),2); cv2.putText(v,str(h),(10,y+5),0,.45,(0,0,255),1)
        cv2.imwrite(a[8],v); print(a[8],v.shape)
    elif c=='join':
        S0,S1,h0,h1=map(float,a[4:8]); O=a[8]; os.makedirs(O,exist_ok=True); o,who,info=R.joined(S0,S1,h0,h1,a[9] if len(a)>9 else 'all')
        for f,n in zip(o,('v3g__rev','v5r1g__rev','v3g__fwd','v5r1g__fwd')): cv2.imwrite(f'{O}/R__roll__{n}__+0.png',f.clip(0,255).astype('u1'))
        np.savez_compressed(O+'/who.npz',who=who); json.dump(dict(scroll=sc,S0=S0,S1=S1,h0=h0,h1=h1,mm=R.mm,sheets=info),open(O+'/place.json','w')); print('mm a pixel',R.mm)
    elif c=='gaps':
        def prof(J,R=R,mm=.2):
            S1=max(R.S(R.turns[j][0]) for j in J)+90; S0=min(R.S(R.turns[j][1]) for j in J)-90; Z=[R.pos(j)[1] for j in J]; o,_,_=R.joined(S0,S1,min(z.min() for z in Z),max(z.max() for z in Z),J,mm=mm,faces=('rev',),say=None); p=np.where(np.minimum(*o)>0,(o[0]+o[1])/2,0); ok=(p>0).sum(0)*mm; i=(p>135).sum(0)*mm; w=np.ones(int(5/mm)); O=np.convolve(ok,w/len(w),'same'); I=np.convolve(i,w/len(w),'same'); return S1-np.arange(len(O))*mm,np.where(O>1.2,I/np.maximum(O,1e-6),np.nan)
        x,b=prof([a[4]]); g_=a[5].split(':'); X,t=prof(g_[-1].split(','),Roll(sc,g_[0],g_[1],ref=R) if len(g_)==3 else R); m=np.isfinite(b); x,b=x[m],np.minimum(b[m],.25); cc=float(R.c(R.turn_at(x.mean()))); print(f'{a[4]}: one turn here {cc:.1f} mm; likeness of the ink along the roll, sheet moved by so many turns (best within -4 to 10 mm):')
        for n in (-2,-1,0,1,2):
            best=(None,0)
            for e in np.arange(-4,11,1.):
                q=np.interp(x+n*cc+e,X[::-1],t[::-1],left=np.nan,right=np.nan); g=np.isfinite(q)
                if g.sum()>.5*len(x) and g.sum()*.2>20: r=float(np.corrcoef(np.minimum(q[g],.25),b[g])[0,1]); best=(r,e) if best[0] is None or r>best[0] else best
            print(f'  {n:+d}:','too little beside it' if best[0] is None else f'{best[0]:.2f} (at {best[1]:+.0f} mm)')
