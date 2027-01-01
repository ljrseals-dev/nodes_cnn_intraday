"""Adapters for the existing intermarket walk-forward feature pipeline."""
import numpy as np

def causal_windows(features,end_indices,window=32):
    """Create N,C,W windows ending at explicitly supplied feature-row indices."""
    f=np.asarray(features,dtype=float); ends=np.asarray(end_indices,dtype=int)
    if f.ndim!=2 or window<=0 or ends.ndim!=1: raise ValueError("invalid feature/window inputs")
    if len(ends) and ((ends<window-1).any() or (ends>=len(f)).any()): raise ValueError("window end outside available history")
    return np.stack([f[e-window+1:e+1].T for e in ends]) if len(ends) else np.empty((0,f.shape[1],window))

def validate_fusion_alignment(intermarket,candle_windows,labels,timestamps):
    """Fail closed unless fusion rows share one strictly increasing timeline."""
    x=np.asarray(intermarket); c=np.asarray(candle_windows); y=np.asarray(labels); t=np.asarray(timestamps); n=len(y)
    if x.ndim!=2 or c.ndim!=3 or len(x)!=n or len(c)!=n or len(t)!=n: raise ValueError("intermarket, candle, label and timestamp rows must align")
    if not np.isfinite(x).all() or not np.isfinite(c).all(): raise ValueError("non-finite fusion inputs")
    if n>1 and not np.all(t[1:]>t[:-1]): raise ValueError("timestamps must be strictly increasing and unique")
    return x,c,y,t
