# are the lines of a column plan pen strokes or level fibres? python3 kinds.py OUT COLUMNS.csv [procs]
import sys,csv,numpy as np,cv2; from multiprocessing import Pool; from columns import load,strips,comb
cv2.setNumThreads(1); Ps=np.arange(4,8.01,.1)
def kinds(p): ok=p>0; i=np.where(ok,np.clip((p-100)/70,0,1),0).astype('f4'); return ok,i,cv2.morphologyEx(i,cv2.MORPH_OPEN,np.ones((5,1),'u1'))
def fit(r,s,s0,H):
    Z=[(r*np.exp(2j*np.pi*H[:,None]/P)).sum(0) for P in Ps]; b=(-1,)
    for P,z0 in zip(Ps,Z):
        for k in (-.02,-.01,0,.01,.02):
            z=(z0*np.exp(-2j*np.pi*k*(s-s0)/P)).sum()
            if abs(z)>b[0]: b=(abs(z),P,k,np.angle(z))
    return b
def rank(r,s,s0,f,H):
    _,P,k,ph=f; q=np.sqrt((r**2).sum())
    if q==0: return 0.,59
    z=((r*np.exp(2j*np.pi*H[:,None]/P)).sum(0)*np.exp(-2j*np.pi*k*(s-s0)/P)).sum()/q*2**.5; g=np.real(z*np.exp(-1j*(ph+np.linspace(0,2*np.pi,61)[:-1]))); return round(float(g[0]),1),int((g[1:]>=g[0]).sum())
def one(a):
    n,x0,x1=a; W=(x1-x0)//5; out=[]
    for ok,i,t in F:
        H=h1-np.arange(len(i))*mm; g=lambda m,u0,w:m[:,u0:u0+w*5].reshape(len(m),w,5).sum(2).astype(float); rng=np.random.default_rng(n+3)
        r,_=strips(g(t,x0,W),g(ok,x0,W),0,W); c=comb(r,H,Ps); z=np.array([comb(np.stack([np.roll(r[:,j],int(rng.integers(-32,33))) for j in range(r.shape[1])],1),H,Ps)[0] for _ in range(40)]); out+=[round(c[1],1),round(float((c[0]-z.mean())/(z.std()+1e-9)),1),int((z>=c[0]).sum())]
        r,_=strips(g(i,x0,W),g(ok,x0,W),0,W); m=r.shape[1]//2; s=np.arange(r.shape[1])*3.; p=((r[:,:m],s[:m]),(r[:,m:],s[m:]))
        for u,v in ((0,1),(1,0)): out+=list(rank(*p[v],0.,fit(*p[u],0.,H),H))
    return n,out
if __name__=='__main__':
    o,cs=sys.argv[1:3]; f,b,S1,h0,h1,d=load(o); mm=.2; F=[kinds(f),kinds(b)]; R=[r for r in csv.DictReader(open(cs)) if float(r['papyrus_cm2'])>=8]; A=[(int(r['column']),int((S1-float(r['S_left_mm']))*5),int((S1-float(r['S_right_mm']))*5)) for r in R]; A=[(n,max(x,0),y) for n,x,y in A]
    with Pool(int(sys.argv[3]) if len(sys.argv)>3 else 2) as p: Q=dict(p.map(one,A,chunksize=1))
    h=['tall_mm','tall_strength','tall_as_good_of_40','half1','half1_as_good_of_59','half2','half2_as_good_of_59']; w=csv.writer(open(o+'-kinds.csv','w')); w.writerow(['column','cm2','plan_mm','plan_strength','plan_as_good']+h+['back_'+x for x in h])
    for r in R: w.writerow([r['column'],r['papyrus_cm2'],r['line_distance_mm'],r['strength'],r['shuffles_as_good_of_40']]+Q[int(r['column'])])
    q=np.array([Q[int(r['column'])] for r in R],float); plan=np.array([int(r['shuffles_as_good_of_40'])==0 for r in R]); T=lambda k:q[:,k+2]==0; U=lambda k:(q[:,k+4]<=5)&(q[:,k+6]<=5); nn=[int(r['column']) for r in R]
    print(o.split('/')[-1],len(R),'columns of 8 cm2 | plan says lines',plan.sum()); [print('  ',e,'tall',T(k).sum(),'half on half',U(k).sum(),'both',(T(k)&U(k)).sum(),[(n,r['line_distance_mm'],q[i][k],q[i][k+1]) for i,(n,r) in enumerate(zip(nn,R)) if T(k)[i] and U(k)[i]]) for e,k in (('front',0),('back',7))]; print('   of the plan\'s: tall',(T(0)&plan).sum(),'half',(U(0)&plan).sum(),'both',(T(0)&U(0)&plan).sum())
