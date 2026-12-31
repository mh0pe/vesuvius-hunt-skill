# where two sheets claim the same place of the roll, do they show the same ink? overlap.py SCROLL POSDIR MAPDIR OUT
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); import numpy as np,cv2,pickle,itertools,csv; from roll import Roll; from multiprocessing import Pool
sc,pd,md,out=sys.argv[1:5]; R=Roll(sc,pd,(md,)); mm=.2; T=max(R.S(t[0]) for t in R.turns.values())+10
def ras(j):
    a,b=R.S(R.turns[j][0]),R.S(R.turns[j][1]); S1=np.ceil(a+2); S0=np.floor(b-2); z=R.pos(j)[1]; h0,h1=np.floor(z.min()),np.ceil(z.max())
    try: o,_,_=R.joined(S0,S1,h0,h1,j,mm=mm,say=None)
    except Exception as e: return j,None
    f=np.where(np.minimum(o[0],o[1])>0,(o[0]+o[1])/2,0); return j,(f.astype('f4'),S1,S0,h0,h1)
if __name__=='__main__':
    with Pool(2) as p: D={j:v for j,v in p.imap_unordered(ras,R.J,chunksize=4) if v is not None}
    print(len(D),'sheets',flush=True); o=[]
    def cut(j,s1,s0,lo,hi):
        f,S1,S0,h0,h1=D[j]; x=int(round((S1-s1)/mm)); y=int(round((h1-hi)/mm)); w=int(round((s1-s0)/mm)); h=int(round((hi-lo)/mm)); g=np.zeros((h,w),'f4'); q=f[max(y,0):y+h,max(x,0):x+w]; g[max(-y,0):max(-y,0)+q.shape[0],max(-x,0):max(-x,0)+q.shape[1]]=q; return g
    def cc(a,b):
        m=(a>0)&(b>0); n=m.sum()
        if n<2500: return None
        u,v=a[m]-a[m].mean(),b[m]-b[m].mean(); return float((u*v).sum()/np.sqrt((u*u).sum()*(v*v).sum()+1e-9)),n*mm*mm/100
    for a,b in itertools.combinations(sorted(D),2):
        _,A1,A0,ah0,ah1=D[a]; _,B1,B0,bh0,bh1=D[b]; s1,s0,lo,hi=min(A1,B1),max(A0,B0),max(ah0,bh0),min(ah1,bh1)
        if s1-s0<5 or hi-lo<3: continue
        g=cut(a,s1,s0,lo,hi); r0=cc(g,cut(b,s1,s0,lo,hi))
        if r0 is None: continue
        best=(r0[0],0,0)
        for dx in range(-30,31,2):
            for dy in range(-4,5,2):
                r=cc(g,cut(b,s1+dx*mm,s0+dx*mm,lo+dy*mm,hi+dy*mm))
                if r and r[1]>.6*r0[1] and r[0]>best[0]: best=(r[0],dx*mm,dy*mm)
        o.append((a,b,round(r0[1],1),round(r0[0],2),round(best[0],2),round(best[1],1),round(best[2],1),round((s1+s0)/2),round((lo+hi)/2)))
    w=csv.writer(open(out,'w')); w.writerow('sheet_a,sheet_b,shared_cm2,likeness_as_laid,best_likeness,best_dS_mm,best_dh_mm,S,height'.split(',')); w.writerows(o); q=np.array([(r[2],r[4]) for r in o]); print(len(o),'pairs',q[:,0].sum().round(),'cm2; same ink (best .4 and more): pairs',(q[:,1]>=.4).sum(),'cm2',q[q[:,1]>=.4,0].sum().round())
