"""down the ladder again: on a sheet whose rows keep an even distance, look at every place where a row should be. python3 nextrow.py <items json> <out csv> [chance limit]
For each expected row: how long the papyrus is there, dark share in the row at the counting cutoff (.5) and at the looking one (.3), and the same between the rows"""
import sys,json,csv; from lad import *
def look(m,ok,mm,g,h=3.0,q=.2):
    sh=(max(8,int(m.shape[1]*mm/q)),max(8,int(m.shape[0]*mm/q))); rs=lambda z: cv2.resize(z.astype('f4'),sh,interpolation=cv2.INTER_AREA); L=[rot(rs((m>=c)&ok),g['angle'])[0] for c in (.5,.3)]; p,M=rot(rs(ok),g['angle']); I=cv2.invertAffineTransform(M if M.shape==(2,3) else M[:2]); s=int(round(g['pitch']/q)); hh=int(h/q); f=int(round((g['first']-h/2)/q)); R=[]
    while f-s>-hh: f-=s
    for y in range(f,p.shape[0],s):
        a,b=max(0,y),min(p.shape[0],y+hh)
        if b-a<hh*.6: continue
        c=np.flatnonzero(p[a:b].mean(0)>.5); A=p[a:b].sum()+1e-6; ga=np.r_[max(0,a-(s-hh)//1):a,b:min(p.shape[0],b+(s-hh))]; Ag=p[ga].sum()+1e-6
        if len(c)<15: continue
        r=[float(z[a:b].sum()/A) for z in L]+[float(z[ga].sum()/Ag) for z in L]; x0,x1=c[0],c[-1]; yc=(a+b)/2; e=[I@np.array([x,yc,1.]) for x in (x0,x1)]
        R.append(dict(mid=round(float(yc*q),1),x0=round(float(e[0][0]*q),1),y0=round(float(e[0][1]*q),1),x1=round(float(e[1][0]*q),1),y1=round(float(e[1][1]*q),1),papyrus_mm=round(len(c)*q,1),dark5=round(r[0],3),dark3=round(r[1],3),gap5=round(r[2],3),gap3=round(r[3],3)))
    return R
if __name__=='__main__':
    lim=float(sys.argv[3]) if len(sys.argv)>3 else .05; w=csv.writer(open(sys.argv[2],'w',newline='')); w.writerow('scroll,surface,side,rows_mm_apart,slant,chance,back_chance,row,x0_mm,y0_mm,x1_mm,y1_mm,papyrus_mm,dark_at_.5,dark_at_.3,between_.5,between_.3,state'.split(','))
    for it in json.load(open(sys.argv[1])):
        g=it['grid'];
        if not g or g['chance']>lim: continue
        a,ok=load(it,('v3w','v5w')); m=np.mean(a,0)/255
        for i,r in enumerate(look(m,ok,it['mm'],g)):
            st='row' if r['dark5']>=max(.03,2*r['gap5']) else 'faint row' if r['dark3']>=max(.05,2*r['gap3']) else 'dark, not a clean row' if r['dark5']>=.03 else 'no marks yet'
            w.writerow([it['scroll'],it['key'].split('__')[1],it['face'],g['pitch'],g['angle'],g['chance'],it.get('back_chance'),i+1]+[r[k] for k in ('x0','y0','x1','y1','papyrus_mm','dark5','dark3','gap5','gap3')]+[st])
