"""Synthetic walk-forward comparison; this is not market data or a PnL backtest."""
import numpy as np
from candlestick import extract_candlestick_features, CandlestickCNN, FusionModel, classification_metrics
from intermarket_wf import train as intermarket_train

def main(seed=7):
    rng=np.random.default_rng(seed); n=600
    close=100+np.cumsum(rng.normal(0,.5,n)); op=np.r_[close[0],close[:-1]]+rng.normal(0,.1,n)
    raw=np.c_[op,np.maximum(op,close)+rng.uniform(.05,.5,n),np.minimum(op,close)-rng.uniform(.05,.5,n),close,rng.uniform(100,1000,n)]
    f=extract_candlestick_features(raw); w=32; ends=np.arange(w-1,n-1)
    X=np.stack([f[i-w+1:i+1].T for i in ends]); y=(np.diff(close)[w-1:]>0).astype(int)
    inter=rng.normal(size=(len(y),6)); a=int(.6*len(y)); b=int(.7*len(y))
    tr=slice(0,a); va=slice(a,b); te=slice(b,None)
    _,baseline=intermarket_train(inter[tr],y[tr],inter[va],y[va],hidden=8,wd=.01,seed=seed)
    candle=CandlestickCNN(seed=seed)
    for _ in range(5): candle.train_batch(X[tr],y[tr],lr=.001)
    fusion=FusionModel(inter.shape[1],seed=seed)
    for _ in range(5): fusion.train_batch(inter[tr],X[tr],y[tr],lr=.001)
    majority=np.full(len(y[te]),int(np.mean(y[tr])>=.5))
    for name,pred in (("existing intermarket baseline",(baseline(inter[te])>.5).astype(int)),("candlestick-only",candle.predict(X[te])),("fusion",fusion.predict(inter[te],X[te])),("majority-class",majority)):
        print(name,classification_metrics(y[te],pred))
    print("Identical chronological fold: train 60%, validation 10%, test 30%.")
    print("SYNTHETIC ONLY; classification metrics are not trading performance or evidence of profitability.")
if __name__=="__main__": main()
