import numpy as np
import pytest
from candlestick import evaluate_strategy_returns

def test_strategy_costs_turnover_drawdown_and_buy_hold_are_reported():
    p=np.array([.9,.9,.1,.1]); r=np.array([.01,-.02,.03,-.01])
    m=evaluate_strategy_returns(p,r,transaction_cost_bps=2,slippage_bps=1)
    assert m["turnover_units"]==3.0
    assert m["transaction_and_slippage_cost"]==pytest.approx(.0009)
    assert m["max_drawdown"]<=0 and "buy_hold_total_return" in m and "net_total_return" in m

def test_financial_eval_rejects_invalid_inputs():
    with pytest.raises(ValueError): evaluate_strategy_returns([.2,.3],[.01])
