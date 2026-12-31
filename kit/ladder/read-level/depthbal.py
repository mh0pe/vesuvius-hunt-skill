"""which depths carry the front's writing: strong ink (over .55, mean of V3 and V5) front and back at each depth. python3 depthbal.py DIR SCROLL mm [sheet ...]"""
import cv2,glob,os,sys,numpy as np
from multiprocessing import Pool
D,s,mm=sys.argv[1:4]; mm=float(mm)
def one(j):
    r=[]
    for d in ('-8','-4','+0','+4','+8'):
        q=[]
        for e in ('rev','fwd'): A=[cv2.imread(f,0).astype('f4') for f in glob.glob(f'{D}/{s}__{j}__*__{e}__{d}.png')]; q.append((np.mean(A,0)>140).sum()*mm*mm if A else np.nan)
        r.append(q)
    return j,np.array(r)
if __name__=='__main__':
    J=sys.argv[4:] or sorted({os.path.basename(f).split('__')[1] for f in glob.glob(f'{D}/{s}__*__v3g__rev__+0.png')})
    with Pool(2) as p:
        for j,r in p.map(one,J):
            f=r[:,0]; b=r[:,1]; bad=[d for d,x,y in zip((-8,-4,0,4,8),f,b) if y>.5*x and y>1]; print(j,'front',' '.join(f'{x:.0f}' for x in f),'| back',' '.join(f'{x:.0f}' for x in b),'| back comes in at '+str(bad) if bad else '')
