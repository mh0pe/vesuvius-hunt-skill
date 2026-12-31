"""Greek order over one large sheet, all rows, both faces, four ways: python3 sheetorder.py <file of readall.py> ..."""
import sys,json,os,zlib; from lad import *
G=Greek(H+'/lm_all.pkl'); N=('right way up','turned','mirrored','mirrored, turned')
for f in sys.argv[1:]:
    d=json.load(open(f)); o={}
    for sd in ('rev','fwd'):
        for w,R in d[sd].items():
            if not R: continue
            Q=[np.maximum(np.array(x['q']),.001) for x in R]; g=[np.concatenate([[False],np.diff(x['at'])/x['size']>5.4]) for x in R]; S=np.array(G.order(Q,g,1000,rng=np.random.default_rng(zlib.crc32(f'{f}{sd}{w}'.encode())),full=True)); z=S.sum(0); r=[round((1+int((x[1:]>=x[0]).sum()))/1001,3) for x in S]
            o[f'{sd} {N[int(w)]}']=dict(rows=len(R),signs=sum(map(len,Q)),per_sign=round(float(sum(q.max(1).sum() for q in Q)/sum(map(len,Q))),2),size=R[0]['size'],longest=max(map(len,Q)),chance=round((1+int((z[1:]>=z[0]).sum()))/1001,4),best_rows=sorted(r)[:3])
    json.dump(o,open(f[:-5]+'.order','w'),ensure_ascii=False); print(os.path.basename(f)); [print('   ',k,v) for k,v in o.items()]
