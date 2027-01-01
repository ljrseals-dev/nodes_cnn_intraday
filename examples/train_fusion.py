"""Synthetic walk-forward comparison; this is not market data or a PnL backtest."""
import numpy as np
from candlestick import extract_candlestick_features, CandlestickCNN, FusionModel, classification_metrics, chronological_folds
from intermarket_wf import train as intermarket_train

def main(seed=7):
    rng=np.random.default_rng(seed); n=900
    close=100+np.cumsum(rng.normal(0,.5,n)); op=np.r_[close[0],close[:-1]]+rng.normal(0,.1,n)
    raw=np.c_[op,np.maximum(op,close)+rng.uniform(.05,.5,n),np.minimum(op,close)-rng.uniform(.05,.5,n),close,rng.uniform(100,1000,n)]
    f=extract_candlestick_features(raw); w=32; ends=np.arange(w-1,n-1)
    X=np.stack([f[i-w+1:i+1].T for i in ends]); y=(np.diff(close)[w-1:]>0).astype(int)
    inter=rng.normal(size=(len(y),6))
    folds=chronological_folds(len(y),min_train=250,validation_size=50,test_size=50,embargo=w)
    if not folds: raise RuntimeError("synthetic example did not produce walk-forward folds")
    results={name:[] for name in ("existing intermarket baseline","candlestick-only","fusion","majority-class")}
    for fold,(tr,va,te) in enumerate(folds,1):
        _,baseline=intermarket_train(inter[tr],y[tr],inter[va],y[va],hidden=8,wd=.01,seed=seed+fold)
        candle=CandlestickCNN(seed=seed+fold)
        for _ in range(5): candle.train_batch(X[tr],y[tr],lr=.001)
        fusion=FusionModel(inter.shape[1],seed=seed+fold)
        for _ in range(5): fusion.train_batch(inter[tr],X[tr],y[tr],lr=.001)
        preds={"existing intermarket baseline":(baseline(inter[te])>.5).astype(int),"candlestick-only":candle.predict(X[te]),"fusion":fusion.predict(inter[te],X[te]),"majority-class":np.full(len(te),int(np.mean(y[tr])>=.5))}
        for name,pred in preds.items():
            metric=classification_metrics(y[te],pred); results[name].append(metric)
            print(f"fold={fold} model={name} metrics={metric}")
    for name,fold_results in results.items():
        print(f"summary model={name}")
        for key in ("accuracy","precision_macro","recall_macro","f1_macro"):
            values=np.array([m[key] for m in fold_results],dtype=float)
            print(f"  {key}: mean={values.mean():.6f} variance={values.var():.8f}")
    print(f"Identical chronological folds: {len(folds)}; train-only fitting; {w}-bar embargo.")
    print("SYNTHETIC ONLY; classification metrics are not trading performance or evidence of profitability.")
if __name__=="__main__": main()
