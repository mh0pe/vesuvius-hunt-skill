# the column decoder again, compiled: same model as cdec.py, much faster
import sys; import numpy as np,pickle,numba as nb; import __main__
from numba import njit
LET='ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ'; IX={c:i for i,c in enumerate(LET)}; N=7; P25=np.array([25**i for i in range(0,8)],np.int64)
def pack(lm):
    U=[];C=[];K=[];CC=[];TT=[];ou=[0];ok=[0]
    for k in range(N): u,c=lm.G[k]; U.append(u.astype(np.int64));C.append(c.astype('f8'));K.append(lm.K[k].astype(np.int64));CC.append(lm.C[k].astype('f8'));TT.append(lm.T[k].astype('f8'));ou.append(ou[-1]+len(u));ok.append(ok[-1]+len(lm.K[k]))
    return np.concatenate(U),np.concatenate(C),np.array(ou),np.concatenate(K),np.concatenate(CC),np.concatenate(TT),np.array(ok),lm.uni.astype('f8')
@njit(cache=True)
def bs(a,lo,hi,x):
    while lo<hi:
        m=(lo+hi)>>1
        if a[m]<x: lo=m+1
        else: hi=m
    return lo
@njit(cache=True)
def nxt(code,L,out):
    U,C,ou,K,CC,TT,ok,uni=L
    p=np.empty(24)
    for i in range(24): p[i]=uni[i]
    h=np.int64(0); mul=np.int64(1); c=code
    for k in range(2,8):
        z=c%25; c//=25
        if z==0: break
        h+=z*mul; mul*=25; i=bs(K,ok[k-1],ok[k],h)
        if i>=ok[k] or K[i]!=h: break
        Cn=CC[i];T=TT[i]; j=bs(U,ou[k-1],ou[k],h*25); q=np.zeros(24)
        while j<ou[k] and U[j]<h*25+25:
            r=U[j]-h*25
            if r>0: q[r-1]=C[j]
            j+=1
        for m in range(24): p[m]=(q[m]+T*p[m])/(Cn+T)
    for m in range(24): out[m]=np.log(p[m])
@njit(cache=True)
def lae(a,b):
    if a<b: a,b=b,a
    return a+np.log1p(np.exp(b-a)) if b>-1e8 else a
@njit(cache=True)
def forward(E,line,u,WA,L,beta,K,gap,brk,sd,U0,SU,U1,SV,lm_u0):
    T=len(E); A=np.full((T,K),-1e9); C=np.zeros((T,K),np.int64); X=np.zeros((T,K,24),np.float32); AF=np.full(T,-1e9); R=np.full(T,-1e9); nl=line.max()+1; KB=250; BA=np.full((nl,KB),-1e9); BC=np.zeros((nl,KB),np.int64); BX=np.zeros((nl,KB,24),np.float32); has=np.zeros(nl,np.bool_)
    M5=np.int64(25**5); W2=np.zeros((24,24));
    for a in range(24):
        for b in range(24): W2[a,b]=(WA[a]+WA[b])/2
    HS=1<<14; keys=np.full(HS,-1,np.int64); vals=np.zeros(HS); used=np.empty(HS,np.int64); tmp=np.empty(24)
    for t in range(T):
        g=R[t-1] if t>0 else -1e9
        if t-26>=0: g=lae(g,AF[t-26])
        R[t]=g; mx=-1e9
        base0=(0. if t==0 else -1.); s0=lae(base0,g-gap)
        for z in range(24):
            v=E[t,z]+lm_u0[z]+s0
            if v>mx: mx=v
        best=mx
        for k in range(6,33):
            q=t-k
            if q<0 or line[q]!=line[t]: break
            for i in range(K):
                a=A[q,i]
                if a<-1e8: break
                l=C[q,i]%25-1
                for z in range(24):
                    d=(k*.2-W2[l,z])/sd; pen=-.5*d*d
                    if pen<-4.: pen=-4.
                    v=a+pen+E[t,z]+beta*X[q,i,z]
                    if v>best: best=v
        cut=best-11.; nu=0
        # hash accumulate
        for z in range(24):
            v=E[t,z]+lm_u0[z]+s0
            if v<cut: continue
            code=np.int64(z+1); h=(code*np.int64(11400714819323198485&0x7fffffffffffffff)>>40)&(HS-1)
            while keys[h]!=-1 and keys[h]!=code: h=(h+1)&(HS-1)
            if keys[h]==-1: keys[h]=code; vals[h]=v; used[nu]=h; nu+=1
            else: vals[h]=lae(vals[h],v)
        for k in range(6,33):
            q=t-k
            if q<0 or line[q]!=line[t]: break
            for i in range(K):
                a=A[q,i]
                if a<-1e8: break
                cq=C[q,i]; l=cq%25-1
                for z in range(24):
                    d=(k*.2-W2[l,z])/sd; pen=-.5*d*d
                    if pen<-4.: pen=-4.
                    v=a+pen+E[t,z]+beta*X[q,i,z]
                    if v<cut: continue
                    code=(cq%M5)*25+z+1; h=(code*np.int64(11400714819323198485&0x7fffffffffffffff)>>40)&(HS-1)
                    while keys[h]!=-1 and keys[h]!=code: h=(h+1)&(HS-1)
                    if keys[h]==-1:
                        if nu<HS//2: keys[h]=code; vals[h]=v; used[nu]=h; nu+=1
                    else: vals[h]=lae(vals[h],v)
        lp=line[t]-1
        if brk<1e8 and lp>=0 and has[lp] and abs(u[t]-U0)<3.4:
            pu=-.5*((u[t]-U0)/SU)**2-brk
            for i in range(KB):
                a=BA[lp,i]
                if a<-1e8: break
                cq=BC[lp,i]
                for z in range(24):
                    v=a+E[t,z]+beta*BX[lp,i,z]+pu
                    if v<cut: continue
                    code=(cq%M5)*25+z+1; h=(code*np.int64(11400714819323198485&0x7fffffffffffffff)>>40)&(HS-1)
                    while keys[h]!=-1 and keys[h]!=code: h=(h+1)&(HS-1)
                    if keys[h]==-1:
                        if nu<HS//2: keys[h]=code; vals[h]=v; used[nu]=h; nu+=1
                    else: vals[h]=lae(vals[h],v)
        cv=np.empty(nu); ck=np.empty(nu,np.int64)
        for i in range(nu): cv[i]=vals[used[i]]; ck[i]=keys[used[i]]; keys[used[i]]=-1
        o=np.argsort(-cv)[:K]; af=-1e9
        for i in range(len(o)):
            A[t,i]=cv[o[i]]; C[t,i]=ck[o[i]]; nxt(ck[o[i]],L,tmp); X[t,i]=tmp; af=lae(af,cv[o[i]])
        AF[t]=af
        if t==T-1 or line[t+1]!=line[t]:
            q=t; nu=0
            while q>=0 and line[q]==line[t]:
                if u[q]>U1-14:
                    w=-.5*((u[q]-U1)/SV)**2
                    if w<-4.: w=-4.
                    for i in range(K):
                        a=A[q,i]
                        if a<-1e8: break
                        v=a+w; code=C[q,i]; h=(code*np.int64(11400714819323198485&0x7fffffffffffffff)>>40)&(HS-1)
                        while keys[h]!=-1 and keys[h]!=code: h=(h+1)&(HS-1)
                        if keys[h]==-1:
                            if nu<HS//2: keys[h]=code; vals[h]=v; used[nu]=h; nu+=1
                        else: vals[h]=lae(vals[h],v)
                q-=1
            if nu>0:
                cv=np.empty(nu); ck=np.empty(nu,np.int64)
                for i in range(nu): cv[i]=vals[used[i]]; ck[i]=keys[used[i]]; keys[used[i]]=-1
                o=np.argsort(-cv)[:KB]; has[line[t]]=True
                for i in range(len(o)): BA[line[t],i]=cv[o[i]]; BC[line[t],i]=ck[o[i]]; nxt(ck[o[i]],L,tmp); BX[line[t],i]=tmp
    return A,C,X,AF,R,BA,BC,BX,has
@njit(cache=True)
def pickc(v,n):
    m=-1e18
    for i in range(n):
        if v[i]>m: m=v[i]
    s=0.
    for i in range(n): s+=np.exp(v[i]-m)
    r=np.random.random()*s; c=0.
    for i in range(n):
        c+=np.exp(v[i]-m)
        if c>=r: return i
    return n-1
@njit(cache=True)
def sampler(F,E,line,u,WA,beta,K,gap,brk,sd,U0,SU,U1,SV,lm_u0,NS,seed):
    np.random.seed(seed); A,C,X,AF,R,BA,BC,BX,has=F; T=len(E); M5=np.int64(25**5); out=np.full((NS,3000,2),-1,np.int32); V=np.empty(60000); Q=np.empty(60000,np.int32); J=np.empty(60000,np.int32)
    for s in range(NS):
        t=pickc(AF,T); j=0; n=0
        for i in range(K): V[i]=A[t,i]
        j=pickc(V,K)
        while n<2998:
            code=C[t,j]; z=code%25-1; out[s,n,0]=t; out[s,n,1]=z; n+=1; m=0
            if code<25:
                V[m]=E[t,z]+lm_u0[z]+(0. if t==0 else -1.); Q[m]=-1; m+=1
                if R[t]>-1e8: V[m]=E[t,z]+lm_u0[z]+R[t]-gap; Q[m]=-2; m+=1
            pre=code//25     # the five letters before
            for k in range(6,33):
                q=t-k
                if q<0 or line[q]!=line[t]: break
                for i in range(K):
                    if A[q,i]<-1e8: break
                    if C[q,i]%M5==pre and pre>0:
                        l=C[q,i]%25-1; d=(k*.2-(WA[l]+WA[z])/2)/sd; pen=-.5*d*d
                        if pen<-4.: pen=-4.
                        V[m]=A[q,i]+pen+E[t,z]+beta*X[q,i,z]; Q[m]=q; J[m]=i; m+=1
            lp=line[t]-1
            if brk<1e8 and lp>=0 and has[lp] and abs(u[t]-U0)<3.4 and pre>0:
                pu=-.5*((u[t]-U0)/SU)**2-brk
                for i in range(250):
                    if BA[lp,i]<-1e8: break
                    if BC[lp,i]%M5==pre: V[m]=BA[lp,i]+E[t,z]+beta*BX[lp,i,z]+pu; Q[m]=-3; J[m]=i; m+=1
            if m==0: break
            i=pickc(V,m)
            if Q[i]==-1: break
            if Q[i]==-2:
                out[s,n,0]=t-13; out[s,n,1]=24; n+=1; t=pickc(AF,t-25)
                for i in range(K): V[i]=A[t,i]
                j=pickc(V,K); continue
            if Q[i]==-3:
                cq=BC[lp,J[i]]; q=t-1
                while line[q]==line[t]: q-=1
                m=0
                while q>=0 and line[q]==lp:
                    if u[q]>U1-14:
                        w=-.5*((u[q]-U1)/SV)**2
                        if w<-4.: w=-4.
                        for i in range(K):
                            if A[q,i]<-1e8: break
                            if C[q,i]==cq: V[m]=A[q,i]+w; Q[m]=q; J[m]=i; m+=1
                    q-=1
                if m==0: break
                i=pickc(V,m)
            t=Q[i]; j=J[i]
    return out
class Dec:
    def __init__(s,lmf,wid): from lm import load_model; s.lm=load_model(lmf); s.L=pack(s.lm); s.WA=np.array([wid[c] for c in LET])
    def run(s,LP,line,u,N=200,beta=.5,gamma=3.0,K=60,gap=5.,brk=.5,seed=0,floor=-7.):
        E=(np.maximum(LP[:,:24],floor)+gamma).astype('f8'); line=(line-line.min()).astype(np.int64); u=u.astype('f8'); a=(s.WA,beta,K,gap,brk,.45,2.3,1.0,57.5,3.6,beta*np.log(s.lm.uni)); F=forward(E,line,u,s.WA,s.L,*a[1:]); o=sampler(F,E,line,u,*a,N,seed); S=[]
        for q in o:
            n=int((q[:,0]>=0).sum()); p=q[:n][::-1]; S.append((''.join('·' if z==24 else LET[z] for z in p[:,1]),p[:,0].tolist()))
        return S
def runs2(S,th=.6,minL=5):
    """longest strings along the typical paths that at least th of the samples share, letters in the same places"""
    from collections import Counter; n=len(S); occ=Counter()
    for s,p in S[:150]:
        for c,f in zip(s,p): occ[(c,f//4)]+=1
    sc=lambda z:sum(occ[(c,f//4)]+.5*(occ[(c,f//4-1)]+occ[(c,f//4+1)]) for c,f in zip(*z) if c!='·')/max(1,len(z[0]))**.5
    base=sorted(range(n),key=lambda i:-sc(S[i]))[:12]; o=[]; P=[(np.array([IX.get(c,24) for c in s]),np.array(p)) for s,p in S]
    for b in base:
        s,p=S[b]; m=len(s); I=np.full((n,m),-1)
        for i,(si,pi) in enumerate(P):
            j=np.searchsorted(pi,np.array(p)-7);
            for d in range(4):
                jj=np.minimum(j+d,len(pi)-1); ok=(I[i]<0)&(abs(pi[jj]-np.array(p))<=7)&(si[jj]==P[b][0]); I[i][ok]=jj[ok]
        cont=(I[:,1:]==I[:,:-1]+1)&(I[:,:-1]>=0)&(I[:,1:]>=0); i=0; last=-1
        for i in range(m):
            if s[i]=='·': continue
            a=I[:,i]>=0
            if a.mean()<th: continue
            j=i
            while j+1<m and s[j+1]!='·':
                z=a&cont[:,j]
                if z.mean()<th: break
                a=z; j+=1
            if j-i+1>=minL and j>last:
                last=j; ps=np.array([np.median([P[k][1][I[k,q]] for k in np.flatnonzero(a)[:60]]) for q in range(i,j+1)]).astype(int); o.append((float(a.mean()),s[i:j+1],ps))
    o.sort(key=lambda r:-len(r[1])); K=[]
    for r in o:
        if not any(r[1] in k[1] and r[2][0]>=k[2][0]-8 and r[2][-1]<=k[2][-1]+8 for k in K): K.append(r)
    return sorted(K,key=lambda q:q[2][0])
