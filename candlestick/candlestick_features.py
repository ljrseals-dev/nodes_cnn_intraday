"""Causal OHLCV candlestick features. NumPy is the only runtime dependency."""
from __future__ import annotations
import numpy as np

FEATURE_NAMES=("body","upper_wick","lower_wick","range","close_location","body_fraction","upper_wick_fraction","lower_wick_fraction","direction","doji","hammer","shooting_star","marubozu","bullish_engulfing","bearish_engulfing")

def extract_candlestick_features(ohlcv,*,zero_range_value=0.0,invalid="raise",return_valid=False):
    """Return (n,15) features aligned to OHLCV rows; no future rows are read.

    Input columns: open, high, low, close, volume. Engulfing uses only the
    immediately previous candle. invalid='mask' returns NaN rows and optionally
    a validity mask. Zero-range ratios use zero_range_value.
    """
    a=np.asarray(ohlcv,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]<5: raise ValueError("ohlcv must have shape (n,>=5)")
    a=a[:,:5]; finite=np.isfinite(a).all(axis=1); o,h,l,c,v=a.T
    geometry=(h>=np.maximum(o,c))&(l<=np.minimum(o,c))&(h>=l)&(v>=0)&(o>0)&(h>0)&(l>0)&(c>0)
    valid=finite&geometry
    if invalid not in ("raise","mask"): raise ValueError("invalid must be 'raise' or 'mask'")
    if invalid=="raise" and not valid.all(): raise ValueError(f"invalid OHLCV rows at indices {np.flatnonzero(~valid)[:10].tolist()}")
    n=len(a); out=np.zeros((n,len(FEATURE_NAMES)),dtype=np.float64)
    if n==0: return (out,valid) if return_valid else out
    body=np.abs(c-o); rng=h-l; upper=h-np.maximum(o,c); lower=np.minimum(o,c)-l
    safe=np.where(rng>0,rng,1.0); clv=np.where(rng>0,(c-l)/safe,zero_range_value)
    bf,uf,lf=body/safe,upper/safe,lower/safe; direction=np.sign(c-o)
    doji=(bf<=.1).astype(float)
    hammer=((lower>=2*np.maximum(body,1e-12))&(upper<=np.maximum(body,1e-12))&(clv>=.5)).astype(float)
    shooting=((upper>=2*np.maximum(body,1e-12))&(lower<=np.maximum(body,1e-12))&(clv<=.5)).astype(float)
    marubozu=((bf>=.9)&(uf<=.05)&(lf<=.05)).astype(float)
    bull=np.zeros(n); bear=np.zeros(n)
    if n>1:
        po,pc=o[:-1],c[:-1]; pb=pc<po; pu=pc>po; cb=c[1:]>o[1:]; cs=c[1:]<o[1:]
        bull[1:]=(pb&cb&(o[1:]<=pc)&(c[1:]>=po)).astype(float)
        bear[1:]=(pu&cs&(o[1:]>=pc)&(c[1:]<=po)).astype(float)
    out[:]=np.column_stack((body,upper,lower,rng,clv,bf,uf,lf,direction,doji,hammer,shooting,marubozu,bull,bear))
    if invalid=="mask": out[~valid]=np.nan
    return (out,valid) if return_valid else out
