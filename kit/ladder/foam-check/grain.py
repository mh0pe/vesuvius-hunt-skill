"""how grainy is the raw papyrus under a mark. pixel = 2 voxels (17 to 19 um), three double layers round the face"""
import numpy as np,cv2; from scipy.ndimage import gaussian_filter as G
def field(L): return np.mean([np.sqrt(G((l-G(l,2.5))**2,3)) for l in L.astype('f4')],0)
def place(g,mm,b,y0,x0,rng,n=500,win=None):
    "g grain, mm papyrus mask (both 2-voxel pixels), b mark shape, its corner. -> grain, elsewhere median, share as grainy"
    H,W=g.shape; h,w=b.shape
    if b.sum()<20 or y0<0 or x0<0 or y0+h>H or x0+w>W: return None
    q=mm[y0:y0+h,x0:x0+w]
    if q[b].mean()<.8: return None
    t=float(g[y0:y0+h,x0:x0+w][b&q].mean()); ya,yb,xa,xb=0,H-h,0,W-w
    if win: ya,yb,xa,xb=max(0,y0-win),min(H-h,y0+win),max(0,x0-win),min(W-w,x0+win)
    N=[]; k=0; idx=np.argwhere(b)
    while len(N)<n and k<20*n:
        k+=1; Y,X=int(rng.integers(ya,yb+1)),int(rng.integers(xa,xb+1))
        if abs(Y-y0)<h*.7 and abs(X-x0)<w*.7: continue
        q=mm[Y:Y+h,X:X+w]
        if q[b].mean()<.8: continue
        N.append(g[Y:Y+h,X:X+w][b&q].mean())
    if len(N)<60: return None
    N=np.array(N); return t,float(np.median(N)),float((N>=t).mean()),len(N)
