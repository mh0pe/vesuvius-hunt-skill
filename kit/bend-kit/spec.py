# direction of long thin lines: power spectrum of windows, every radius counted alike, read along directions (0 = level, + = climbs to the right as shown)
import numpy as np,cv2,scipy.fft as sf
N=96; ST=32; ANG=np.arange(-90,90,2)+1.; R0,R1=8,42 # pixel = 4 voxels, window about 3.6 mm (tapered), cell 1.2 mm
_w=np.hanning(N+2)[1:-1]; TAPER=np.outer(_w,_w).astype('f4')
fy=np.fft.fftfreq(N)*N; fx=np.arange(N//2+1); FY,FX=np.meshgrid(fy,fx,indexing='ij'); RR=np.hypot(FX,FY); RI=np.round(RR).astype(int); CNT=np.bincount(RI.ravel()).astype('f4')
# reading points: line direction t -> its power lies on the frequency direction square to it
r=np.arange(R0,R1+1,1.); T=np.radians(ANG); X=np.outer(r,np.sin(T)); Y=np.outer(r,np.cos(T)) # a line climbing by t has the normal (sin t, cos t) in x right, y down
s=np.where(X<0,-1,1); X,Y=X*s,Y*s; MX=X.astype('f4'); MY=(Y+N//2).astype('f4')
def spec(im,cover=.55):
    """im: picture with 0 = nothing; windows centred on cells of ST pixels -> (rows, columns, 90), share covered"""
    m=(im>0).astype('f4'); b=lambda x,q:cv2.GaussianBlur(x,(0,0),q); bg=b(im,4)/np.maximum(b(m,4),1e-3); t=np.where(im>0,im-bg,0).astype('f4'); sd=np.sqrt(b(t*t,8)/np.maximum(b(m,8),1e-3))+1e-3; t=np.clip(t/sd,-3,3); H,W=im.shape; h,w=-(-H//ST),-(-W//ST); p=(N-ST)//2; t=np.pad(t,((p,N),(p,N))); mm=np.pad(m,((p,N),(p,N))); O=np.zeros((h,w,len(ANG)),'f4'); A=np.zeros((h,w),'f4')
    for y in range(h):
        c=np.array([mm[y*ST:y*ST+N,x*ST:x*ST+N].mean() for x in range(w)]); A[y]=[mm[y*ST+p:y*ST+p+ST,x*ST+p:x*ST+p+ST].mean() for x in range(w)]; xs=np.flatnonzero(c>cover)
        if not len(xs): continue
        q=np.stack([t[y*ST:y*ST+N,x*ST:x*ST+N]*TAPER for x in xs]); P=np.abs(sf.rfft2(q,workers=1))**2
        for j,x in enumerate(xs):
            pr=np.bincount(RI.ravel(),P[j].ravel(),len(CNT))/CNT; Q=np.fft.fftshift(P[j],0).astype('f4'); o=cv2.remap(Q,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); O[y,x]=(o/np.maximum(pr[R0:R1+1,None],1e-6)).mean(0)
    return O,A
