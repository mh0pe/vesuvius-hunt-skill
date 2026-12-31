"""What lies around a place, on a wider surface: strokes on the written side and on the back outside the old place.   python3 nearby.py <items json> <out json>
items: {"key","v3w","v5w","v3b","v5b" (png: written side, back; same grid), "old": png or npz mask of the old place or null, "mm"}
stroke: mean of both ink readers at 0.5 or more, one spot of 0.5 mm2 or more, 1.2 mm or longer, 0.25 to 1.0 mm wide (the tuned form of the faint-ink task, not the old 0.7 on both)"""
import sys,json,numpy as np,cv2; from scipy.ndimage import label,distance_transform_edt as edt; from concurrent.futures import ProcessPoolExecutor as PP
def strokes(q,ok,mm):
    L,n=label(q&ok); R=[]; sz=np.bincount(L.ravel())
    for i in range(1,n+1):
        a=sz[i]*mm*mm
        if a<.5: continue
        y,x=np.nonzero(L==i); M=np.zeros((np.ptp(y)+3,np.ptp(x)+3),bool); M[y-y.min()+1,x-x.min()+1]=True; w=1.7*float(np.percentile(edt(M)[M],97))*mm; l=a/w
        if l>=1.2 and .25<=w<=1.: R.append((int(y.mean()),int(x.mean()),round(l,1),round(w,2)))
    return R
def one(it):
    I=[cv2.imread(it[k],0) for k in ('v3w','v5w','v3b','v5b')]; I=[i if i.shape==I[1].shape else cv2.resize(i,I[1].shape[::-1]) for i in I]; mm=it.get('mm',.0374); ok=(I[0]>0)&(I[1]>0); W=(I[0].astype('f4')+I[1])/2; B=(I[2].astype('f4')+I[3])/2
    if it.get('old'): z=np.load(it['old']); ok&=~(z['start']>0)
    w=(W>=128)&ok; b=(B>=128)&ok; t=(B>=.35*254+1)&ok; cm=ok.sum()*mm*mm/100; sw,sb=strokes(w,ok,mm),strokes(b,ok,mm)
    return dict(key=it['key'],cm2=round(float(cm),2),ink_written=round(100*float(w.sum()/max(ok.sum(),1)),1),ink_back=round(100*float(b.sum()/max(ok.sum(),1)),1),strokes_written=len(sw),strokes_back=len(sb),length_written=round(sum(s[2] for s in sw),1),length_back=round(sum(s[2] for s in sb),1),through=round(100*float((w&t).sum()/max(w.sum(),1))),where=sw)
if __name__=='__main__':
    with PP(4) as x: R=list(x.map(one,json.load(open(sys.argv[1]))))
    json.dump(R,open(sys.argv[2],'w'))
    for r in R: print(' '.join(f'{k}={v}' for k,v in r.items() if k!='where'))
