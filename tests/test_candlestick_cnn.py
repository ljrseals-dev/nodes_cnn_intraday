import numpy as np
import pytest
from candlestick import CandlestickCNN, extract_candlestick_features, numerical_gradient_check

def test_shapes_and_deterministic_initialization():
    a=CandlestickCNN(seed=7); b=CandlestickCNN(seed=7); x=np.ones((3,15,32))
    assert a.predict_proba(x).shape==(3,2); np.testing.assert_array_equal(a.embed(x),b.embed(x))

def test_invalid_shape():
    with pytest.raises(ValueError): CandlestickCNN().predict_proba(np.ones((2,4,32)))

def test_gradient_check():
    m=CandlestickCNN(seed=2); x=np.random.default_rng(2).normal(size=(2,15,32)); y=np.array([0,1])
    assert numerical_gradient_check(m,x,y,samples_per_parameter=2)<1e-5

def test_training_stability():
    m=CandlestickCNN(seed=3); x=np.random.default_rng(3).normal(size=(16,15,32)); y=(x[:,0,-1]>0).astype(int)
    losses=[m.train_batch(x,y,lr=.002) for _ in range(20)]
    assert np.isfinite(losses).all() and losses[-1]<losses[0]

def test_planted_hammer_signal_and_next_bar_label():
    rows=[]; labels=[]
    for i in range(64):
        target=i%2; raw=np.tile([100.,100.05,99.95,100.01,100.],(32,1))
        raw[-1]=[100.,100.03,99.5,100.02,100.] if target else [100.,100.3,99.99,100.02,100.]
        f=extract_candlestick_features(raw); assert f[-1,10]==target
        rows.append(f.T); labels.append(target)
    x=np.asarray(rows); y=np.asarray(labels); majority=max(np.mean(y),1-np.mean(y))
    model=CandlestickCNN(seed=0)
    for _ in range(300): model.train_batch(x,y,lr=.1)
    assert np.mean(model.predict(x)==y)>majority
