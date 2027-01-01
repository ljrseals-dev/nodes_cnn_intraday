# Candlestick NumPy module

Core runtime dependency: **NumPy only**. This package is additive; it does not replace `model.py`, `train.py`, `train_numpy.py`, `linear_baseline.py`, or `intermarket_wf.py`.

## Features

`extract_candlestick_features(ohlcv)` accepts rows `[open, high, low, close, volume]` and returns 15 columns aligned to the same rows. Body is `abs(close-open)`; upper/lower wick are high minus max(open,close) and min(open,close) minus low; range is high-low; close-location is `(close-low)/(high-low)`; proportions divide body/wicks by range; direction is `sign(close-open)`. Doji uses body/range <= 0.10; hammer and shooting-star use a 2x dominant wick and an opposite wick no longer than the body; marubozu uses body/range >= 0.90 and each wick/range <= 0.05. Engulfing requires opposite prior/current body directions and full real-body containment. These are geometric heuristics, not authoritative market labels. Zero-range ratios are zero. Invalid OHLCV rows raise by default; `invalid='mask'` returns NaN feature rows and can return a validity mask.

## CNN

Input is `(N, 15, 32)` by default. Architecture: valid Conv1D 8 filters/kernel 5 + ReLU; valid Conv1D 16 filters/kernel 3 + ReLU; non-overlapping average pool size 2; flatten; dense 8-dimensional ReLU embedding; two-class logits. `loss_and_gradients` implements exact reverse-mode derivatives for both convolutions, ReLU, average pooling, dense layers and softmax cross-entropy. `train_batch` uses SGD with optional decoupled weight decay. Initialization is deterministic by seed.

## Fusion and intermarket adapter

`FusionModel(intermarket_dim)` receives a row-aligned intermarket matrix and OHLCV-derived feature windows. It applies an intermarket MLP, concatenates its hidden representation with the CNN embedding, then classifies. Its training step backpropagates through both branches. It does not import or mutate the existing intermarket baseline. Use `causal_windows` to build windows ending at explicitly selected indices and `validate_fusion_alignment` to fail closed on row-count mismatch, non-finite data, duplicate timestamps or non-increasing time. The caller remains responsible for mapping the filtered output of `intermarket_wf.features(...)` back to source timestamps correctly.

## Validation and limitations

Helpers provide chronological folds with embargo, macro classification metrics, and finite-difference gradient checking. Set embargo at least as large as the maximum overlapping input/label horizon. Tests cover feature alignment, future-tamper invariance, deterministic initialization, gradients, synthetic hammer learning and fusion dimensions. The example uses synthetic data only. No result establishes predictive value or profitability. Transaction costs, slippage, turnover, drawdown and buy-and-hold comparison require a separately specified execution/backtest model and real data.


## Walk-forward and financial diagnostics

`standardize_train_only` fits channel/feature means and standard deviations only on the training fold; validation and test arrays are transformed with those frozen values. `evaluate_strategy_returns` is a separate directional diagnostic that reports gross/net cumulative return, buy-and-hold return, max drawdown, turnover, combined transaction/slippage cost, mean net bar return and unannualized Sharpe. It charges costs on position changes, including initial entry. The example uses illustrative 1 bp transaction cost and 1 bp slippage on synthetic returns; this is not a realistic execution-cost estimate and is not evidence of profitability.
