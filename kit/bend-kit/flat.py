"""Read packed sheet geometry for bend.py and slope.py. Positions are z,y,x in voxels."""
import numpy as np
def nrm(Y,ok):
    Y=np.where(ok[...,None],Y,0); gy=np.zeros_like(Y); gx=np.zeros_like(Y); gy[1:-1]=Y[2:]-Y[:-2]; gx[:,1:-1]=Y[:,2:]-Y[:,:-2]; n=np.cross(gy,gx); v=ok.copy(); v[1:-1]&=ok[2:]&ok[:-2]; v[:,1:-1]&=ok[:,2:]&ok[:,:-2]; v[[0,-1]]=False; v[:,[0,-1]]=False; return n,v
def read(f):
    q=np.load(f); ok=q['yx'][...,0]>0; zz=np.repeat(q['z'][:,None],ok.shape[1],1)+(q['dz']/8. if 'dz' in q.files else 0); V=np.concatenate([zz[...,None],q['yx']/8.],-1).astype('f4'); b=lambda k:np.unpackbits(q[k])[:ok.size].reshape(ok.shape).astype(bool); return np.where(ok[...,None],V,np.nan),ok,b('bridged'),b('doubt'),q['turn']
