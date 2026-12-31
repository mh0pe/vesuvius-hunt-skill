"""Bent papyrus: where every place of a flat sheet or of its ink map lies on the straightened papyrus.
needs numpy, opencv. A bend file belongs to one laying of one sheet (flat-4 of 332, flat-5 of the others) and to every map drawn on it (map pixel = 4 voxels, two pixels a grid step, `straight` maps of 332 too).

    from bendkit import Bend
    b=Bend('sheet_bend.npz')
    along,down=b.at(x,y)              # map pixels -> millimetres on the straightened papyrus: a line of writing is down = constant, a left column edge along = constant
    b.slope(x,y), b.lean(x,y)         # degrees; + = turned against the clock as the map is stored: the row climbs to the right / uprights lean to the left
    b.stretch(x,y)                    # papyrus length for a page length of 1, along and down (1.05 = the page shows the letter 5% too narrow / too low)
    b.clear(x,y)                      # how plainly the level fibres show there; under 0.3 the value is carried over from the neighbourhood
    b.row(x,y,length)                 # map pixels of the baseline through (x,y), length millimetres to both sides
    b.inverse(along,down)             # the way back: millimetres -> map pixels
    pic,mm=b.straight(map)            # the whole map moved onto the straightened papyrus (for looking; 0 = nothing), same pixel size
python3 bendkit.py <bend.npz> <map.png> <out.png>      the last one from the command line
"""
import sys,numpy as np,cv2
def _fill(F):
    k=np.isfinite(F);
    if k.all(): return F.astype('f4')
    d,i=cv2.distanceTransformWithLabels((~k).astype('u1'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); m=np.zeros(i.max()+1,int); yy,xx=np.nonzero(k); m[i[yy,xx]]=np.arange(len(yy)); j=m[i]; return F[yy[j],xx[j]].astype('f4')
class Bend:
    def __init__(s,f,px=32.):
        q=np.load(f); s.q={k:q[k] for k in q.files}; s.px=px; s.mm=float(q['mm_per_cell']); s.k=np.isfinite(q['down']); h,w=s.k.shape; s.shape=(h,w); r,c=np.arange(h)[:,None]*s.mm,np.arange(w)[None]*s.mm
        s.dd=_fill(q['down']-r); s.da=_fill(q['along']-c); s.F={n:_fill(q[n]) for n in ('slope','lean','stretch_along','stretch_down','clear')}
    def _v(s,F,x,y): x,y=np.broadcast_arrays(np.asarray(x,'f4'),np.asarray(y,'f4')); sh=x.shape; g=lambda a:np.atleast_2d(a.reshape(1,-1) if a.ndim<2 else a).astype('f4'); o=[]; X,Y=g(x),g(y); n=30000; return np.concatenate([cv2.remap(F,(X[:,i:i+n]+.5)/s.px-.5,(Y[:,i:i+n]+.5)/s.px-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for i in range(0,X.shape[1],n)],1).reshape(sh)
    def at(s,x,y): x,y=np.asarray(x,'f4'),np.asarray(y,'f4'); return s._v(s.da,x,y)+((x+.5)/s.px-.5)*s.mm,s._v(s.dd,x,y)+((y+.5)/s.px-.5)*s.mm
    def slope(s,x,y): return s._v(s.F['slope'],x,y)
    def lean(s,x,y): return s._v(s.F['lean'],x,y)
    def clear(s,x,y): return s._v(s.F['clear'],x,y)
    def stretch(s,x,y): return s._v(s.F['stretch_along'],x,y),s._v(s.F['stretch_down'],x,y)
    def inverse(s,along,down,rounds=60):
        a,d=np.broadcast_arrays(np.asarray(along,'f4'),np.asarray(down,'f4')); f=s.px/s.mm; x,y=(a/s.mm+.5)*s.px-.5,(d/s.mm+.5)*s.px-.5; x,y=x-np.median(s.da)*f,y-np.median(s.dd)*f
        for _ in range(rounds):
            A,D=s.at(x,y); x,y=x+(a-A)*f*.7,y+(d-D)*f*.7
        return x,y
    def row(s,x,y,length=30.,step=.5): a,d=s.at(np.float32(x),np.float32(y)); t=np.arange(-length,length+step,step,'f4'); return s.inverse(a+t,np.full(len(t),float(d),'f4'))
    def straight(s,im):
        a,d=s.q['along'][s.k],s.q['down'][s.k]; a0,d0=a.min()-s.mm,d.min()-s.mm; p=s.mm/s.px; W,H=int((a.max()+s.mm-a0)/p)+1,int((d.max()+s.mm-d0)/p)+1; q=8; X,Y=np.meshgrid(a0+np.arange(0,W+q,q)*p,d0+np.arange(0,H+q,q)*p); x,y=s.inverse(X,Y); mx,my=np.meshgrid(np.arange(W,dtype='f4')/q,np.arange(H,dtype='f4')/q); up=lambda z:cv2.remap(z.astype('f4'),mx,my,cv2.INTER_LINEAR); x,y=up(x),up(y); k=cv2.resize(s.k.astype('u1'),None,fx=s.px,fy=s.px,interpolation=cv2.INTER_NEAREST) if im is None else (im>0).astype('u1'); w=cv2.remap(k.astype('f4'),x,y,cv2.INTER_LINEAR); o=cv2.remap(im.astype('f4'),x,y,cv2.INTER_LINEAR)/np.maximum(w,1e-3); return np.where(w>.5,np.clip(np.round(o),1,255),0).astype('u1'),(float(a0),float(d0),p)
if __name__=='__main__': b=Bend(sys.argv[1]); o,m=b.straight(cv2.imread(sys.argv[2],-1)); cv2.imwrite(sys.argv[3],o); print(o.shape,'left and top edge, mm a pixel:',m)
