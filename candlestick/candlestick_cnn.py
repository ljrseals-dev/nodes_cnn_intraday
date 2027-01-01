"""Small NumPy 1-D CNN with explicit exact reverse-mode derivatives."""
from __future__ import annotations
import numpy as np

class CandlestickCNN:
    """Conv1D(8,k5)-ReLU-Conv1D(16,k3)-ReLU-average-pool-flatten-8-2."""
    def __init__(self,in_channels=15,window=32,seed=0,embedding_dim=8,classes=2):
        if in_channels<=0 or window<8 or embedding_dim<=0 or classes<2: raise ValueError("invalid model dimensions")
        self.in_channels,self.window,self.embedding_dim,self.classes=in_channels,window,embedding_dim,classes
        pool_len=(window-5+1-3+1)//2
        r=np.random.default_rng(seed)
        def init(shape,fan): return r.normal(0,np.sqrt(2.0/fan),shape)
        self.p={"w1":init((8,in_channels,5),in_channels*5),"b1":np.zeros(8),"w2":init((16,8,3),8*3),"b2":np.zeros(16),"we":init((embedding_dim,16*pool_len),16*pool_len),"be":np.zeros(embedding_dim),"wo":init((classes,embedding_dim),embedding_dim),"bo":np.zeros(classes)}
    @staticmethod
    def _conv(x,w,b):
        v=np.lib.stride_tricks.sliding_window_view(x,w.shape[2],axis=2)
        return np.einsum("nclk,ock->nol",v,w,optimize=True)+b[None,:,None],v
    @staticmethod
    def _conv_back(g,v,w,input_len):
        dx=np.zeros((g.shape[0],w.shape[1],input_len),dtype=np.float64)
        for k in range(w.shape[2]): dx[:,:,k:k+g.shape[2]]+=np.einsum("nol,oc->ncl",g,w[:,:,k],optimize=True)
        return dx,np.einsum("nol,nclk->ock",g,v,optimize=True),g.sum((0,2))
    def _forward(self,x,cache=False):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim!=3 or x.shape[1]!=self.in_channels or x.shape[2]!=self.window: raise ValueError(f"expected (batch,{self.in_channels},{self.window})")
        z1,v1=self._conv(x,self.p["w1"],self.p["b1"]); a1=np.maximum(z1,0)
        z2,v2=self._conv(a1,self.p["w2"],self.p["b2"]); a2=np.maximum(z2,0)
        if a2.shape[2]%2: raise ValueError("second convolution output length must be even")
        pooled=.5*(a2[:,:,0::2]+a2[:,:,1::2]); flat=pooled.reshape(len(x),-1)
        pre=flat@self.p["we"].T+self.p["be"]; emb=np.maximum(pre,0)
        logits=emb@self.p["wo"].T+self.p["bo"]
        return (logits,emb,(x,v1,z1,a1,v2,z2,a2,pooled,flat,pre,emb)) if cache else (logits,emb)
    @staticmethod
    def _softmax(z):
        z=z-z.max(axis=1,keepdims=True); e=np.exp(z); return e/e.sum(axis=1,keepdims=True)
    def predict_proba(self,x): return self._softmax(self._forward(x)[0])
    def predict(self,x): return self.predict_proba(x).argmax(axis=1)
    def embed(self,x): return self._forward(x)[1]
    def _back_embedding(self,c,demb):
        dpre=demb*(c[-2]>0); gwe=dpre.T@c[-3]; gbe=dpre.sum(0)
        dpool=(dpre@self.p["we"]).reshape(c[-4].shape)
        da2=np.zeros_like(c[6]); da2[:,:,0::2]=.5*dpool; da2[:,:,1::2]=.5*dpool
        dz2=da2*(c[5]>0); da1,g2,gb2=self._conv_back(dz2,c[4],self.p["w2"],c[3].shape[2])
        dz1=da1*(c[2]>0); _,g1,gb1=self._conv_back(dz1,c[1],self.p["w1"],c[0].shape[2])
        return {"w1":g1,"b1":gb1,"w2":g2,"b2":gb2,"we":gwe,"be":gbe}
    def loss_and_gradients(self,x,y):
        y=np.asarray(y,dtype=np.int64); logits,_,c=self._forward(x,True)
        if y.ndim!=1 or len(y)!=len(logits) or ((y<0)|(y>=self.classes)).any(): raise ValueError("invalid labels")
        n=len(y); q=self._softmax(logits); loss=-np.log(np.maximum(q[np.arange(n),y],1e-15)).mean()
        d=q.copy(); d[np.arange(n),y]-=1; d/=n
        grads={"wo":d.T@c[-1],"bo":d.sum(0)}
        grads.update(self._back_embedding(c,d@self.p["wo"]))
        return float(loss),grads
    def embedding_gradients(self,x,embedding_gradient):
        _,_,c=self._forward(x,True); de=np.asarray(embedding_gradient,dtype=np.float64)
        if de.shape!=c[-1].shape: raise ValueError("embedding gradient shape mismatch")
        return self._back_embedding(c,de)
    def train_batch(self,x,y,lr=1e-2,weight_decay=0.0):
        if lr<=0 or weight_decay<0: raise ValueError("invalid optimizer settings")
        loss,g=self.loss_and_gradients(x,y)
        for k in self.p:
            if k.startswith("w"): self.p[k]*=(1-lr*weight_decay)
            self.p[k]-=lr*g[k]
        return loss
    def state_dict(self): return {k:v.copy() for k,v in self.p.items()}
