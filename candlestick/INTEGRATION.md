# Intermarket integration contract

The existing `intermarket_wf.features(primary, related)` returns `(F, y)`. It builds primary returns/volatility/range features and uses related-market rows strictly before each primary date (`searchsorted(..., side="left") - 1`). It filters unavailable early observations and removes the last row because it has no next-day label.

The fusion branch does not alter this baseline. It consumes `F` and candle windows with identical row ordering. The caller must reconstruct the source primary-day indices for the exact filtering rule and then call `validate_fusion_alignment(F, X, y, timestamps)`. Do not infer alignment from array lengths alone.

In the current synthetic example, all related markets share the primary daily timestamps. Therefore the existing intermarket feature rows correspond to source day indices 22 through n-2. The CNN additionally needs 32 bars, so the first 9 rows are dropped from both branches. This mapping is specific to that synthetic generator and must be recalculated for real feeds, missing sessions, holidays, mixed bar intervals, or asynchronous markets.

Fit scalers and models inside each chronological training fold only. Set the embargo at least as large as the maximum input-window plus target-overlap horizon. The baseline remains a separate comparator; fusion results never overwrite baseline predictions or weights.
