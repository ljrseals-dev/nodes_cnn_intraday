"""Dual-branch NumPy fusion model; baseline estimators remain external/untouched."""
import numpy as np
from .candlestick_cnn import CandlestickCNN

class FusionModel:
    def __init__(self,intermarket_dim,candle_channels=15,window=32,hidden=16,seed=0):
        if intermarket_dim<=0 or hidden<=0: raise ValueError("dimensions must be positive")
        self.cnn=CandlestickCNN(candle_channels,window,seed)
        r=np.random.default_rng(seed+1)
        self.p={"wi":r.normal(0,np.sqrt(2/intermarket_dim),(hidden,intermarket_dim)),"bi":np.zeros(hidden),"wf":r.normal(0,np.sqrt(2/(hidden+8)),(2,hidden+8)),"bf":np.zeros(2)}
    def _features(self,intermarket,candles):
        x=np.asarray(intermarket,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.p["wi"].shape[1] or not np.isfinite(x).all(): raise ValueError("invalid intermarket feature matrix")
        emb=self.cnn.embed(candles)
        if len(x)!=len(emb): raise ValueError("branches must be row-aligned")
        h=np.maximum(x@self.p["wi"].T+self.p["bi"],0)
        return np.concatenate([h,emb],axis=1),h
    def predict_proba(self,intermarket,candles):
        z,_=self._features(intermarket,candles); logits=z@self.p["wf"].T+self.p["bf"]; logits-=logits.max(1,keepdims=True); e=np.exp(logits); return e/e.sum(1,keepdims=True)
    def predict(self,intermarket,candles): return self.predict_proba(intermarket,candles).argmax(1)
    def embeddings(self,intermarket,candles): return self._features(intermarket,candles)[0]
    def train_batch(self,intermarket,candles,y,lr=1e-2,weight_decay=0.0):
        x=np.asarray(intermarket,dtype=float); y=np.asarray(y,dtype=np.int64); joined,h=self._features(x,candles)
        if y.shape!=(len(joined),) or ((y<0)|(y>1)).any(): raise ValueError("binary labels must align with batch")
        logits=joined@self.p["wf"].T+self.p["bf"]; logits-=logits.max(1,keepdims=True); e=np.exp(logits); q=e/e.sum(1,keepdims=True); n=len(y)
        loss=float(-np.log(np.maximum(q[np.arange(n),y],1e-15)).mean())
        d=q.copy(); d[np.arange(n),y]-=1; d/=n
        gwf=d.T@joined; gbf=d.sum(0); dj=d@self.p["wf"]
        dh=dj[:,:h.shape[1]]*(h>0); de=dj[:,h.shape[1]:]
        gwi=dh.T@x; gbi=dh.sum(0); cg=self.cnn.embedding_gradients(candles,de)
        for k,g in (("wf",gwf),("bf",gbf),("wi",gwi),("bi",gbi)):
            if k.startswith("w"): self.p[k]*=(1-lr*weight_decay)
            self.p[k]-=lr*g
        for k,g in cg.items():
            if k.startswith("w"): self.cnn.p[k]*=(1-lr*weight_decay)
            self.cnn.p[k]-=lr*g
        return loss
