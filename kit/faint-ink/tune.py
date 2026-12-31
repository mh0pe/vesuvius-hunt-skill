"""Tune the ink cutoffs of one map.
  python3 tune.py <V3 written side> <V5 written side> <V3 back> <V5 back> [out=folder] [name=word] [mm=.0384] [mirror] [turn] [x0= x1= y0= y1= mm] [rows]
All four maps of ONE surface, same frame, as the readers wrote them (0 = no papyrus, else 1 + 254 x score, one pixel = 4 voxels). Give the whole sheet: the yardstick is the sheet's own back; x0 to y1 (mm, in the frame as looked at) only cut the picture and the marks.
Writes <name>__faint__written.png and __faint__back.png (stored as the readers' maps are; 128 = the back's line, so programs that cut at .5 use it as it is), <name>__cutoffs.png (four cutoffs, written side over back), <name>__marks.csv (every mark of the recipe on both sides) and prints the table: papyrus marked and marks a cm2, written side against back.
rows: also looks for level or bent rows at every cutoff with the ladder task's bestcut.py, written side and back (a few minutes).
mirror, turn: how to look at it (mirrored; turned by 180 degrees). They change the picture, the crop and the marks' places, not the stored maps."""
import sys,os,csv,json; sys.dont_write_bytecode=True; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import numpy as np,cv2; from fasttreat import three
def low(p): return np.where(p['P'],1+254/(1+np.exp(-.25*np.clip(np.where(p['ink'],np.maximum(p['z'],4.112),np.minimum(p['z'],4.05))-4.112,-16,16))),0).round().astype('u1')
def tune(files,mm=.0384):
    "-> maps (written, back) as cut-at-.5 pictures, masks {cutoff:(written,back)}, papyrus, mean maps"
    A=[cv2.imread(f,0) if isinstance(f,str) else f for f in files]; bad=[f for f,a in zip(files,A) if a is None]
    if bad: sys.exit('cannot read '+str(bad))
    h,w=min(a.shape[0] for a in A),min(a.shape[1] for a in A)
    if any(abs(a.shape[0]-h)>2 or abs(a.shape[1]-w)>2 for a in A): sys.exit('the four maps differ in size: not one surface')
    A=[a[:h,:w] for a in A]; P=np.all([a>0 for a in A],0); A=[np.where(P,a,0).astype('u1') for a in A]; R,S=three(*A); f=[a.astype('f4') for a in A]; mean=[(f[0]+f[1])/2,(f[2]+f[3])/2]; both=[np.minimum(f[0],f[1]),np.minimum(f[2],f[3])]; t=lambda s: 1+254*s
    return dict(maps=[low(p) for p in R],P=P,mean=mean,A=A,seed=[p['seed'] for p in R],M={'usual (both readers .60)':[b>=t(.6) for b in both],'.50 of the mean':[m>=128 for m in mean],'.44 of the mean':[m>=t(.44)-.01 for m in mean],"the back's line":[p['ink'] for p in R]},own=100*float(S['ink'][P].mean()))
def marks(m,mm): n,l,s,c=cv2.connectedComponentsWithStats(m.astype('u1'),connectivity=8); return l,[(i,)+tuple(s[i])+tuple(c[i]) for i in range(1,n) if s[i,4]*mm*mm>=.25]
def main(a):
    F=[x for x in a if '=' not in x and x not in('mirror','turn','rows')]; o=dict(x.split('=',1) for x in a if '=' in x and x not in F)
    if len(F)!=4: sys.exit(__doc__)
    mm=float(o.get('mm',.0384)); out=o.get('out','.'); name=o.get('name') or os.path.basename(F[0]).split('__v3')[0]; os.makedirs(out,exist_ok=True); T=tune(F,mm); P=T['P']; cm=P.sum()*mm*mm/100
    if cm<.6: sys.exit('under .6 cm2 of papyrus: the back is too small a yardstick, use .50 and .44 only')
    for m,e in zip(T['maps'],('written','back')): cv2.imwrite(f'{out}/{name}__faint__{e}.png',m)
    see=lambda z: (lambda y: y[::-1,::-1] if 'turn' in a else y)(z[:,::-1] if 'mirror' in a else z)
    px=lambda k,d: int(float(o[k])/mm) if k in o else d
    c=np.s_[px('y0',0):px('y1',P.shape[0]),px('x0',0):px('x1',P.shape[1])]; N={}; print(f'{name}: {cm:.1f} cm2\n{"cutoff":26s} written %  back %   marks a cm2: written  back')
    for k,(w,b) in T['M'].items():
        r=[100*float(x[P].mean()) for x in(w,b)]+[len(marks(x,mm)[1])/cm for x in(w,b)]; N[k]=[round(x,2) for x in r]; print(f'{k:26s} {r[0]:8.2f} {r[1]:7.2f} {r[2]:20.2f} {r[3]:6.2f}')
    print(f"the back held to the written side's own line: {T['own']:.2f} %"); q=see(P)[c]; row=[]; tall=q.shape[1]<2.2*q.shape[0]
    if not q.any(): sys.exit('no papyrus in that cut')
    for k,(w,b) in T['M'].items():
        for x,e,m,s in((w,'written side',T['mean'][0],T['seed'][0]),(b,'back',T['mean'][1],T['seed'][1])):
            g=np.where(see(P),244-70*np.clip((see(m)/255-.25)/.25,0,1),255); g=np.where(see(x),25,g)[c].astype('u1'); z=min(1.,(560 if tall else 1900)/g.shape[1]); g=cv2.resize(g,None,fx=z,fy=z,interpolation=cv2.INTER_AREA); W=max(g.shape[1],330); t=np.full((24,W),255,'u1'); cv2.putText(t,f'{e}, {k}',(4,17),cv2.FONT_HERSHEY_SIMPLEX,.45,0,1,cv2.LINE_AA); row+=[t,np.pad(g,((0,6),(0,W-g.shape[1])),constant_values=255)]
    b=np.full((22,row[0].shape[1]),255,'u1'); b[8:12,:int(10/mm*z)]=0; S_=[np.vstack(row[i:i+2]) for i in range(0,len(row),2)]; pic=np.vstack([np.hstack(S_[0::2]),np.hstack(S_[1::2])]) if tall else np.vstack(S_); cv2.imwrite(f'{out}/{name}__cutoffs.png',np.vstack([pic,np.pad(b[:,:pic.shape[1]],((0,0),(0,max(0,pic.shape[1]-b.shape[1]))),constant_values=255)]))
    with open(f'{out}/{name}__marks.csv','w',newline='') as fh:
        w=csv.writer(fh); w.writerow('side,x_mm,y_mm,width_mm,height_mm,area_mm2,v3,v5,also_at_usual'.split(','))
        for e,i in(('written',0),('back',1)):
            l,K=marks(see(T['M']["the back's line"][i])[c].copy(),mm); v3,v5=see(T['A'][2*i])[c],see(T['A'][2*i+1])[c]; u=see(T['M']['usual (both readers .60)'][i])[c]
            for j,x,y,ww,hh,ar,cx,cy in K: s=np.s_[y:y+hh,x:x+ww]; g=l[s]==j; w.writerow([e]+[round(float(v),2) for v in(cx*mm,cy*mm,ww*mm,hh*mm,ar*mm*mm,(v3[s][g].mean()-1)/254,(v5[s][g].mean()-1)/254)]+['yes' if u[s][g].any() else 'no'])
    json.dump(dict(name=name,cm2=round(cm,2),files=F,percent_and_marks_a_cm2=N,back_own=round(T['own'],2)),open(f'{out}/{name}__numbers.json','w'),indent=1)
    if 'rows' in a:
        sys.path.insert(0,H+'/../ladder/bent-rows'); import bestcut as BC; J=[]
        for e,i in(('written side',0),('back',1)):
            m=see(T['mean'][i])[c].copy(); f=see(T['maps'][i])[c].astype('f4').copy(); r=BC.run(m,mm,None,int(o.get('shuffles',99)),cuts=('usual','.50','.44')); s=BC.run(f,mm,None,int(o.get('shuffles',99)),cuts=('.50',)); print(e,'rows: shuffles that do as well, by cutoff:',dict(r['each'],**{"the back's line":s['each']['.50'] if s else None}) if r else 'too few marks','| step',r and round(r['step'],1),'mm; best of the three cutoffs, paid for:',r and r['as_good'])
if __name__=='__main__': main(sys.argv[1:])
