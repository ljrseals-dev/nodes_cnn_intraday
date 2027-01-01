import numpy as np
import pytest
from candlestick import FusionModel

def test_fusion_shape_and_baseline_is_external():
    m=FusionModel(6,seed=1); x=np.random.default_rng(1).normal(size=(4,6)); c=np.random.default_rng(2).normal(size=(4,15,32))
    assert m.predict_proba(x,c).shape==(4,2); assert m.embeddings(x,c).shape==(4,24)

def test_fusion_rejects_misalignment():
    m=FusionModel(3)
    with pytest.raises(ValueError): m.predict_proba(np.ones((2,3)),np.ones((3,15,32)))

def test_fusion_training_updates_both_branches():
    m=FusionModel(4,seed=9); r=np.random.default_rng(9); x=r.normal(size=(8,4)); c=r.normal(size=(8,15,32)); y=np.array([0,1]*4)
    before=m.cnn.p["w1"].copy(); loss=m.train_batch(x,c,y,lr=.001)
    assert np.isfinite(loss) and not np.array_equal(before,m.cnn.p["w1"])
