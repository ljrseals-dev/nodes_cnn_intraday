import numpy as np
from candlestick import CandlestickCNN, numerical_gradient_check

def test_all_parameter_gradients_finite_and_close():
    m=CandlestickCNN(seed=4); x=np.random.default_rng(4).normal(size=(2,15,32)); y=np.array([0,1])
    _,g=m.loss_and_gradients(x,y); assert all(np.isfinite(v).all() for v in g.values())
    assert numerical_gradient_check(m,x,y,epsilon=1e-6,samples_per_parameter=4)<1e-5
