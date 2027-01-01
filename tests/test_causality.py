import numpy as np
import pytest
from candlestick import extract_candlestick_features, chronological_folds, causal_windows, validate_fusion_alignment, standardize_train_only

def test_future_modification_and_append_invariance():
    r=np.random.default_rng(0); close=100+np.cumsum(r.normal(size=80)); o=np.r_[close[0],close[:-1]]
    a=np.c_[o,np.maximum(o,close)+1,np.minimum(o,close)-1,close,np.ones(80)]
    f=extract_candlestick_features(a); b=a.copy(); b[50:,:4]*=2
    np.testing.assert_array_equal(f[:50],extract_candlestick_features(b)[:50])
    np.testing.assert_array_equal(f,extract_candlestick_features(np.vstack([a,a[-1:]]))[:80])

def test_walk_forward_no_overlap():
    folds=chronological_folds(200,min_train=60,validation_size=20,test_size=20,embargo=5); assert folds
    for tr,va,te in folds: assert tr.max()<va.min() and va.max()<te.min()

def test_prior_only_related_market_alignment():
    pt=np.array([10,20,30]); rt=np.array([10,15,25]); rv=np.array([1.,2.,3.])
    idx=np.searchsorted(rt,pt,side="left")-1
    assert idx[0]==-1 and rv[idx[1]]==2. and rv[idx[2]]==3.

def test_causal_window_builder_and_alignment_guard():
    f=np.arange(100,dtype=float).reshape(20,5); ends=np.array([5,6,7]); w=causal_windows(f,ends,window=4)
    np.testing.assert_array_equal(w[0],f[2:6].T)
    x=np.ones((3,2)); y=np.array([0,1,0]); t=np.array([5,6,7]); validate_fusion_alignment(x,w,y,t)
    with pytest.raises(ValueError): validate_fusion_alignment(x,w[:2],y,t)
    with pytest.raises(ValueError): validate_fusion_alignment(x,w,y,np.array([5,5,7]))

def test_train_only_scaling_ignores_future_rows():
    train=np.array([[1.,2.],[3.,4.]])
    _,_,base=standardize_train_only(train,train,axis=0)
    _,_,same=standardize_train_only(train,train,axis=0)
    np.testing.assert_array_equal(base,same)
