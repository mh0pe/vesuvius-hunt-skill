import lzma
import os
from pathlib import Path
import pickle

import numpy as np


def language_dir():
    """All generated language files live together, apart from the reader weights."""
    return Path(os.environ.get("HUNT_LANGUAGE_DIR") or Path(__file__).resolve().parent).expanduser()


def language_asset(name):
    path = language_dir() / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}. Run language/build_assets.py with --jsonl "
                                "and set HUNT_LANGUAGE_DIR if using a custom output folder.")
    return path



LET='ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ'; IX={c:i+1 for i,c in enumerate(LET)}; B=25; N=7
def enc(s): return np.array([IX.get(c,0) for c in s],np.int64)


class LM:
    """interpolated Witten-Bell character model without word breaks"""
    def __init__(s,texts,weights,n=N):
        s.n=n; s.K=[];s.C=[];s.T=[]; a=np.concatenate([np.concatenate([enc(t),[0]*n]) for t in texts]); w=np.concatenate([np.full(len(t)+n,q) for t,q in zip(texts,weights)]).astype('f8')
        code=np.zeros(len(a),np.int64); ok=np.ones(len(a),bool); s.G=[]
        for k in range(1,n+1):   # code of the k letters ending at i
            code=code+np.concatenate([np.zeros(k-1,np.int64),a[:len(a)-k+1]])*B**(k-1) if k>1 else a.copy(); z=np.concatenate([np.zeros(k-1,np.int64),a[:len(a)-k+1]]); ok&=z>0
            u,i=np.unique(code[ok],return_inverse=True); c=np.bincount(i,weights=w[ok]); s.G.append((u,c))
            ctx=u//1; h=(u-(u%B)); hu,hi=np.unique(h//B,return_inverse=True) # context = older letters
            s.K.append(hu); s.C.append(np.bincount(hi,weights=c)); s.T.append(np.bincount(hi).astype('f8'))
        s.uni=np.array([s.G[0][1][np.searchsorted(s.G[0][0],j)] if j in s.G[0][0] else .5 for j in range(1,25)]); s.uni/=s.uni.sum()
    def next(s,ctx):
        """ctx: array m x (n-1) of codes, oldest first, 0=unknown; returns m x 24 log-probs"""
        m=len(ctx); P=np.tile(s.uni,(m,1)); h=np.zeros(m,np.int64); good=np.ones(m,bool)
        for k in range(2,s.n+1):
            z=ctx[:,-(k-1)]; good=good&(z>0); h=h+z*B**(k-2);
            i=np.searchsorted(s.K[k-1],h); i=np.minimum(i,len(s.K[k-1])-1); f=good&(s.K[k-1][i]==h)
            if not f.any(): break
            u,c=s.G[k-1]; q=(h[f][:,None]*B+np.arange(1,25)); j=np.minimum(np.searchsorted(u,q),len(u)-1); cc=np.where(u[j]==q,c[j],0.); C=s.C[k-1][i[f]][:,None]; T=s.T[k-1][i[f]][:,None]; P[f]=(cc+T*P[f])/(C+T); good=f
        return np.log(P)
    def score(s,t,start=0):
        a=enc(t); x=np.zeros((len(a),s.n-1),np.int64)
        for i in range(len(a)): q=a[max(0,i-s.n+1):i]; x[i,s.n-1-len(q):]=q
        return float(s.next(x)[np.arange(len(a)),a-1][start:].sum())


def load_model(path):
    """Read a trusted local model. Prefer the generated model for the default path."""
    path = Path(path)
    if path == Path(__file__).resolve().with_name("lm_all.pkl"):
        path = language_dir() / "lm_all.pkl"
        if not path.is_file() or path.with_suffix(".pkl.xz").is_file():
            path = language_asset("lm_all.pkl.xz")
    elif not path.is_file() and path.name == "lm_all.pkl":
        path = path.with_name("lm_all.pkl.xz")
    with (lzma.open if path.suffix == ".xz" else open)(path, "rb") as stream:
        return pickle.load(stream)
