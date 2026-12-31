# the larger reader: residual network on the 64x64 piece (11 px per mm), same inputs and outputs as the small one
import sys; import jax,jax.numpy as jnp,numpy as np,pickle
W=(48,96,192,256); DN=('NHWC','HWIO','NHWC')
def init2(seed,nc=25,W=W):
    r=np.random.default_rng(seed); c=lambda k,a,b,s=2.: (r.normal(size=(k,k,a,b))*np.sqrt(s/(k*k*a))).astype('f4'); P=dict(stem=c(5,1,W[0]),blocks=[],g=[]); a=W[0]
    for j,w in enumerate(W):
        for t in range(2):
            b=dict(a=c(3,a,w),b=c(3,w,w,.02),ga=np.ones(a,'f4'),ba=np.zeros(a,'f4'),gb=np.ones(w,'f4'),bb=np.zeros(w,'f4'))
            if a!=w: b['s']=c(1,a,w,1.)
            P['blocks'].append(b); a=w
    P['w1']=(r.normal(size=(a*10,384))*np.sqrt(2/(a*10))).astype('f4'); P['b1']=np.zeros(384,'f4'); P['w2']=(r.normal(size=(384,nc))*.01).astype('f4'); P['b2']=np.zeros(nc,'f4'); return P
def cv(x,w,s=1): return jax.lax.conv_general_dilated(x,w,(s,s),'SAME',dimension_numbers=DN)
def nm(x,g,b): m2=x.mean((1,2,3),keepdims=True); s=jnp.sqrt(((x-m2)**2).mean((1,2,3),keepdims=True)+1e-5); return (x-m2)/s*g+b
def fwd2(P,x,key=None,drop=0.):
    x=cv((x[...,None]-.25)*3,P['stem'],2); i=0
    for j in range(len(W)):
        for t in range(2):
            b=P['blocks'][i]; i+=1; h=jax.nn.relu(nm(x,b['ga'],b['ba']) if i>1 else x); s=x if 's' not in b else cv(x,b['s'])
            y=jax.nn.relu(nm(cv(h,b['a']),b['gb'],b['bb'])); x=s+cv(y,b['b'])
        if j<2: x=jax.lax.reduce_window(x,-jnp.inf,jax.lax.max,(1,2,2,1),(1,2,2,1),'SAME')
    n=x.shape[1]; e=[0,(n+1)//3,n-(n+1)//3,n]; f=[x[:,e[a]:e[a+1],e[c]:e[c+1]].max((1,2)) for a in range(3) for c in range(3)]; x=jax.nn.relu(jnp.concatenate([x.mean((1,2))]+f,-1))
    if key is not None and drop>0: k1,k2=jax.random.split(key); x=x*jax.random.bernoulli(k1,1-drop,x.shape)/(1-drop)
    x=jax.nn.relu(x@P['w1']+P['b1'])
    if key is not None and drop>0: x=x*jax.random.bernoulli(k2,1-drop,x.shape)/(1-drop)
    return x@P['w2']+P['b2']
_f=jax.jit(lambda P,x: jax.nn.log_softmax(fwd2(P,x)))
def predict2(P,X,bs=4096,avg=((0,0),)):
    """log-probabilities; X n,64,64 in 0..255"""
    o=[]
    for i in range(0,len(X),bs):
        x=np.asarray(X[i:i+bs],'f4')/255; k=len(x); x=np.concatenate([x,np.zeros((bs-k,64,64),'f4')]) if k<bs else x; o.append(np.asarray(sum(jnp.exp(_f(P,jnp.roll(x,s,(1,2)))) for s in avg)/len(avg))[:k])
    return np.log(np.concatenate(o)+1e-9)
