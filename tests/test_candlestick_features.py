import numpy as np
import pytest
from candlestick import extract_candlestick_features, FEATURE_NAMES

def bars():
    return np.array([[10,11,9,10.5,100],[10.5,11,8,8.5,120],[8.4,10.8,8,10.7,130],[10,10,10,10,0]],float)

def test_shape_zero_range_and_alignment():
    x=extract_candlestick_features(bars()); assert x.shape==(4,len(FEATURE_NAMES)); assert np.isfinite(x).all(); assert x[3,3]==0

def test_future_tamper_and_append_invariance():
    a=bars(); base=extract_candlestick_features(a); changed=a.copy(); changed[3,:4]*=4
    np.testing.assert_array_equal(base[:3],extract_candlestick_features(changed)[:3])
    appended=extract_candlestick_features(np.vstack([a,[10,12,9,11,200]]))
    np.testing.assert_array_equal(base,appended[:len(a)])

def test_invalid_raise_or_mask():
    a=bars(); a[1,1]=7
    with pytest.raises(ValueError): extract_candlestick_features(a)
    x,mask=extract_candlestick_features(a,invalid="mask",return_valid=True); assert not mask[1] and np.isnan(x[1]).all()

def test_bullish_engulfing_uses_previous_candle():
    a=np.array([[10,10.5,8,8.5,1],[8.4,11,8,10.8,1]],float)
    assert extract_candlestick_features(a)[1,13]==1
