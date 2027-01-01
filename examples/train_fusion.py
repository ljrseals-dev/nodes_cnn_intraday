"""Synthetic walk-forward comparison; not market data or a profitability test."""
import numpy as np
from candlestick import (extract_candlestick_features,CandlestickCNN,FusionModel,
    classification_metrics,chronological_folds,causal_windows,validate_fusion_alignment,
    standardize_train_only,evaluate_strategy_returns)
from intermarket_wf import train as intermarket_train,features as intermarket_features,synthetic as intermarket_synthetic

def main(seed=7):
    n=1200; primary,related=intermarket_synthetic(.8,n=n,seed=seed); days,ohlcv=primary
    F,y=intermarket_features(primary,related)
    source_ends=np.arange(22,n-1); ends=source_ends[source_ends>=31]; keep=ends-22; F,y=F[keep],y[keep]
    candle_features=extract_candlestick_features(ohlcv); X=causal_windows(candle_features,ends,window=32)
    next_returns=ohlcv[ends+1,3]/ohlcv[ends,3]-1.0
    validate_fusion_alignment(F,X,y,ends)
    folds=chronological_folds(len(y),min_train=350,validation_size=75,test_size=75,embargo=32)
    if not folds: raise RuntimeError("synthetic example did not produce walk-forward folds")
    results={name:[] for name in ("existing intermarket baseline","candlestick-only","fusion","majority-class")}
    for fold,(tr,va,te) in enumerate(folds,1):
        _,_,Ftr,Fva,Fte=standardize_train_only(F[tr],F[tr],F[va],F[te],axis=0)
        _,_,Xtr,Xva,Xte=standardize_train_only(X[tr],X[tr],X[va],X[te],axis=(0,2))
        _,baseline=intermarket_train(Ftr,y[tr],Fva,y[va],hidden=8,wd=.01,seed=seed+fold)
        candle=CandlestickCNN(seed=seed+fold)
        for _ in range(5): candle.train_batch(Xtr,y[tr],lr=.001)
        fusion=FusionModel(F.shape[1],seed=seed+fold)
        for _ in range(5): fusion.train_batch(Ftr,Xtr,y[tr],lr=.001)
        probs={"existing intermarket baseline":baseline(Fte),"candlestick-only":candle.predict_proba(Xte)[:,1],"fusion":fusion.predict_proba(Fte,Xte)[:,1],"majority-class":np.full(len(te),.51 if np.mean(y[tr])>=.5 else .49)}
        for name,p in probs.items():
            metric=classification_metrics(y[te],(p>.5).astype(int)); results[name].append(metric)
            print(f"fold={fold} model={name} metrics={metric}")
            print(f"fold={fold} model={name} financial_diagnostic={evaluate_strategy_returns(p,next_returns[te],transaction_cost_bps=1,slippage_bps=1)}")
    for name,fold_results in results.items():
        print(f"summary model={name}")
        for key in ("accuracy","precision_macro","recall_macro","f1_macro"):
            values=np.array([m[key] for m in fold_results],dtype=float)
            print(f"  {key}: mean={values.mean():.6f} variance={values.var():.8f}")
    print(f"Identical chronological folds: {len(folds)}; train-only scaling; 32-bar embargo.")
    print("Synthetic-only; transaction/slippage assumptions are illustrative; no real-market or profitability claim.")
if __name__=="__main__": main()
