# directions of the level and the upright fibres from the histograms of slope.py: est(hist, area, sigma in cells) -> angle (degrees, + = climbs to the right as shown; upright: + = its top leans to the left, turned the same way), clearness
import numpy as np; from scipy.ndimage import gaussian_filter as G
HW=7.
def est(H,c,sg=1.,R=24,prior=None,hw=None):
    hw=hw or HW
    S=np.stack([G(H[...,i],sg) for i in range(H.shape[-1])],-1) if sg else H; S=G(S,(0,0,.6),mode='wrap'); off=np.arange(-R-14,R+15,2); i=((off+c+90)//2)%90; off=(off+c)//2*2+1.-c; v=S[...,i]; med=np.median(S,-1)+1e-9    # off: middle of each bin, for odd R too
    p=0 if prior is None else np.nan_to_num(prior)[...,None]; w=np.where(np.abs(off-p)<=R,v,0); a=off[w.argmax(-1)]; pk=w.max(-1)
    lo=np.minimum(np.take_along_axis(v,np.clip(w.argmax(-1)-8,0,len(off)-1)[...,None],-1),np.take_along_axis(v,np.clip(w.argmax(-1)+8,0,len(off)-1)[...,None],-1))[...,0]
    for _ in range(10):
        d=off-a[...,None]; t=np.maximum(v-lo[...,None],0)*np.maximum(0,1-(d/hw)**2)**2; a=a+(t*d).sum(-1)/np.maximum(t.sum(-1),1e-9)*1.3
    return a,(pk-lo)/med
if __name__=='__main__':
    import sys
    a=[np.load(x) for x in sys.argv[1:3]]; A=a[0]['area']; k=A>.6
    for c,n in ((0,'level'),(90,'upright')):
        o=[est(q['hist'],c) for q in a]; m=k&(o[0][1]>.15)&(o[1][1]>.15); d=o[0][0]-o[1][0]; print(n,'cells',m.sum(),'of',k.sum(),'clear',[round(float(np.median(x[1][k])),2) for x in o],'sd of angle',[round(float(np.std(x[0][m])),2) for x in o],'corr',np.corrcoef(o[0][0][m],o[1][0][m])[0,1].round(3),'difference median',np.median(d[m]).round(2),'abs 50 90 %',np.percentile(np.abs(d[m]),[50,90]).round(2))
