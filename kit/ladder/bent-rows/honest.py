"""An honest chance number for faint maps. bentrow.lots() moves only the marks over .12 and drops the faint haze below; the true map keeps its haze, so on faint maps nearly every shuffled copy looks emptier and scores lower.
Here the haze under .12 is left out of the true map as well. import bentrow as B, fastrow, honest; fastrow.patch(B); honest.patch(B); then B.analyse(...) as before."""
import numpy as np
LIMIT=.12
def patch(B):
    if getattr(B,'coarse_all',None): return
    B.coarse_all=B.coarse
    def coarse(a,mm): v,ok=B.coarse_all(a,mm); return np.where(v>LIMIT,v,0).astype('f4'),ok
    B.coarse=coarse
