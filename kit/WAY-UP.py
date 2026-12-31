"""Which way up a surface stands: python3 WAY-UP.py <positions npz with pos_xyz_every4> <centre line npy: z,y,x> <winding -1 or 1>"""
import sys,numpy as np
P=np.load(sys.argv[1])['pos_xyz_every4'].astype('f8'); C=np.load(sys.argv[2]); w=int(sys.argv[3]); ok=(P>0).all(-1); x,y,z=P[...,0],P[...,1],P[...,2]; cy,cx=np.interp(z,C[:,0],C[:,1]),np.interp(z,C[:,0],C[:,2])
F=np.where(ok[...,None],P,np.nan); n=np.cross(np.gradient(F,axis=1),np.gradient(F,axis=0)); s=np.nanmean(np.sign(n[...,0]*(x-cx)+n[...,1]*(y-cy)))      # +1: the stored picture is the view from the axis; -1: mirror it
t=np.where(ok,np.arctan2(y-cy,x-cx),np.nan); d=np.nanmedian((np.diff(t,axis=1)+np.pi)%(2*np.pi)-np.pi)*(1 if s>0 else -1)      # angle gained going right in the picture as read
print('view from the axis' if s>0 else 'mirror it to read',round(float(s),2),'| going right as read turns',round(float(d),4),'a step | the text stands the right way up','as stored' if d*w<0 else 'turned by 180 degrees')
