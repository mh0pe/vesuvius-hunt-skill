# two sheets at one place (same turn number and height): how far apart do they really lie in the scan? gapdist.py POSDIR overlap.csv OUT.csv
import sys,csv,numpy as np,glob,re; pd,ov,out=sys.argv[1:4]; P={}
def g(j):
    if j not in P:
        q=np.load(glob.glob(f'{pd}/*_{j}_pos.npz')[0]); um=float(q['um']); P[j]=(q['turn'].astype(float),q['z'].astype(float),q['yx'].astype('f4')/8*um/1000,(q['yx']>0).all(-1),um)
    return P[j]
R=list(csv.DictReader(open(ov))); o=[]
for r in R:
    ta,za,xa,oa,um=g(r['sheet_a']); tb,zb,xb,ob,_=g(r['sheet_b']); I,J=np.nonzero(oa[::3,::3]); I*=3; J*=3
    if tb[0]<tb[-1]: jb=np.searchsorted(tb,ta[J])
    else: jb=len(tb)-np.searchsorted(tb[::-1],ta[J])
    ib=np.searchsorted(zb,za[I]) if zb[0]<zb[-1] else len(zb)-np.searchsorted(zb[::-1],za[I]); k=(jb>0)&(jb<len(tb)-1)&(ib>0)&(ib<len(zb)-1); I,J,ib,jb=I[k],J[k],ib[k],jb[k]; k=ob[ib,jb]; I,J,ib,jb=I[k],J[k],ib[k],jb[k]
    if len(I)<20: continue
    a,b=xa[I,J],xb[ib,jb]; d=np.hypot(*(a-b).T); r['points']=len(I); r['apart_mm']=round(float(np.median(d)),2); r['apart_low']=round(float(np.percentile(d,25)),2); r['apart_high']=round(float(np.percentile(d,75)),2); o.append(r)
w=csv.DictWriter(open(out,'w'),list(o[0])); w.writeheader(); w.writerows(o)
L=np.array([(float(r['best_likeness']),r['apart_mm'],float(r['shared_cm2']),float(r['S'])) for r in o]); print(len(o),'pairs')
for a,b in ((0,.05),(.05,.1),(.1,.2),(.2,.5),(.5,1),(1,2),(2,99)): q=(L[:,1]>=a)&(L[:,1]<b); print('apart %.2f-%.2f mm: %d pairs %.0f cm2, middle likeness %.2f, same ink %d'%(a,b,q.sum(),L[q,2].sum(),np.median(L[q,0]) if q.any() else 0,(L[q,0]>=.4).sum()))
