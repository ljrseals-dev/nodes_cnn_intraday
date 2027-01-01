"""Synthetic walk-forward comparison using the repository's existing intermarket feature/training path."""
import numpy as np
from candlestick import (extract_candlestick_features, CandlestickCNN, FusionModel,
                         classification_metrics, chronological_folds, causal_windows,
                         validate_fusion_alignment)
from intermarket_wf import train as intermarket_train, features as intermarket_features, synthetic as intermarket_synthetic

def main(seed=7):
    n=1200
    primary,related=intermarket_synthetic(.8,n=n,seed=seed)
    days,ohlcv=primary
    F,y=intermarket_features(primary,related)
    # intermarket_wf.features uses prior-day related data and removes its first
    # 22 unavailable rows plus the final row without a next-day target.
    source_ends=np.arange(22,n-1)
    # CNN needs a full 32-bar candle window; trim both branches identically.
    ends=source_ends[source_ends>=31]
    keep=ends-22
    F,y=F[keep],y[keep]
    candle_features=extract_candlestick_features(ohlcv)
    X=causal_windows(candle_features,ends,window=32)
    validate_fusion_alignment(F,X,y,ends)
    folds=chronological_folds(len(y),min_train=350,validation_size=75,test_size=75,embargo=32)
    if not folds: raise RuntimeError("synthetic example did not produce walk-forward folds")
    results={name:[] for name in ("existing intermarket baseline","candlestick-only","fusion","majority-class")}
    for fold,(tr,va,te) in enumerate(folds,1):
        _,baseline=intermarket_train(F[tr],y[tr],F[va],y[va],hidden=8,wd=.01,seed=seed+fold)
        candle=CandlestickCNN(seed=seed+fold)
        for _ in range(5): candle.train_batch(X[tr],y[tr],lr=.001)
        fusion=FusionModel(F.shape[1],seed=seed+fold)
        for _ in range(5): fusion.train_batch(F[tr],X[tr],y[tr],lr=.001)
        preds={"existing intermarket baseline":(baseline(F[te])>.5).astype(int),
               "candlestick-only":candle.predict(X[te]),
               "fusion":fusion.predict(F[te],X[te]),
               "majority-class":np.full(len(te),int(np.mean(y[tr])>=.5))}
        for name,pred in preds.items():
            metric=classification_metrics(y[te],pred); results[name].append(metric)
            print(f"fold={fold} model={name} metrics={metric}")
    for name,fold_results in results.items():
        print(f"summary model={name}")
        for key in ("accuracy","precision_macro","recall_macro","f1_macro"):
            values=np.array([m[key] for m in fold_results],dtype=float)
            print(f"  {key}: mean={values.mean():.6f} variance={values.var():.8f}")
    print(f"Identical chronological folds: {len(folds)}; train-only fitting; 32-bar embargo.")
    print("SYNTHETIC ONLY; classification metrics are not trading performance or evidence of profitability.")

if __name__=="__main__": main()
