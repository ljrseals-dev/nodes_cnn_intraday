"""Small reusable validation helpers; no training data is fetched implicitly."""
import numpy as np

def chronological_folds(n,*,min_train,validation_size,test_size,embargo=0):
    """Build expanding chronological train/validation/test folds with explicit embargo."""
    if min(n,min_train,validation_size,test_size)<=0 or embargo<0: raise ValueError("invalid fold dimensions")
    folds=[]; start=min_train
    while start+2*embargo+validation_size+test_size<=n:
        val=np.arange(start+embargo,start+embargo+validation_size)
        test=np.arange(val[-1]+1+embargo,val[-1]+1+embargo+test_size)
        folds.append((np.arange(start),val,test)); start+=test_size
    return folds

def classification_metrics(y_true,y_pred,classes=2):
    y=np.asarray(y_true,dtype=int); p=np.asarray(y_pred,dtype=int)
    if y.shape!=p.shape or y.ndim!=1: raise ValueError("labels and predictions must be matching vectors")
    cm=np.zeros((classes,classes),dtype=int)
    for a,b in zip(y,p):
        if not(0<=a<classes and 0<=b<classes): raise ValueError("class index out of range")
        cm[a,b]+=1
    rows=[]
    for k in range(classes):
        tp=cm[k,k]; fp=cm[:,k].sum()-tp; fn=cm[k,:].sum()-tp
        precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        rows.append((precision,recall,f1))
    return {"accuracy":float(np.mean(y==p)) if len(y) else 0.,"precision_macro":float(np.mean([r[0] for r in rows])),"recall_macro":float(np.mean([r[1] for r in rows])),"f1_macro":float(np.mean([r[2] for r in rows])),"confusion_matrix":cm,"class_distribution":np.bincount(y,minlength=classes)}

def numerical_gradient_check(model,x,y,*,epsilon=1e-6,samples_per_parameter=3,seed=0):
    _,grads=model.loss_and_gradients(x,y); rng=np.random.default_rng(seed); worst=0.
    for name,param in model.p.items():
        for _ in range(samples_per_parameter):
            idx=tuple(rng.integers(0,s) for s in param.shape); old=param[idx]
            param[idx]=old+epsilon; hi=model.loss_and_gradients(x,y)[0]
            param[idx]=old-epsilon; lo=model.loss_and_gradients(x,y)[0]
            param[idx]=old; worst=max(worst,abs((hi-lo)/(2*epsilon)-grads[name][idx]))
    return float(worst)

def standardize_train_only(train,*datasets,axis=0,epsilon=1e-8):
    """Standardize arrays using statistics fitted only on the training array."""
    train=np.asarray(train,dtype=float)
    if train.size==0 or not np.isfinite(train).all(): raise ValueError("training data must be non-empty and finite")
    mean=train.mean(axis=axis,keepdims=True); scale=train.std(axis=axis,keepdims=True)
    scale=np.where(scale>epsilon,scale,1.0)
    out=[]
    for data in datasets:
        x=np.asarray(data,dtype=float)
        if not np.isfinite(x).all(): raise ValueError("data must be finite")
        out.append((x-mean)/scale)
    return (mean,scale,*out)

def evaluate_strategy_returns(probabilities,next_returns,*,threshold=.5,transaction_cost_bps=1.0,slippage_bps=0.0):
    """Separate directional diagnostic on decimal one-bar returns; never annualizes."""
    p=np.asarray(probabilities,dtype=float); r=np.asarray(next_returns,dtype=float)
    if p.ndim!=1 or r.shape!=p.shape or len(p)==0 or not np.isfinite(p).all() or not np.isfinite(r).all(): raise ValueError("probabilities and returns must be matching finite vectors")
    if ((p<0)|(p>1)).any() or not np.isfinite([threshold,transaction_cost_bps,slippage_bps]).all() or not(0<=threshold<=1) or transaction_cost_bps<0 or slippage_bps<0 or (r<=-1).any(): raise ValueError("invalid probability, return, threshold or cost input")
    pos=np.where(p>=threshold,1.0,-1.0); turnover=np.abs(np.diff(pos,prepend=0.0))
    costs=turnover*((transaction_cost_bps+slippage_bps)/10000.0)
    gross=pos*r; net=gross-costs; equity=np.cumprod(1.0+net)
    peak=np.maximum.accumulate(np.r_[1.0,equity])[1:]; drawdown=equity/peak-1.0
    buy_hold=np.cumprod(1.0+r)
    return {"gross_total_return":float(np.prod(1.0+gross)-1.0),"net_total_return":float(equity[-1]-1.0),"buy_hold_total_return":float(buy_hold[-1]-1.0),"max_drawdown":float(drawdown.min()),"turnover_units":float(turnover.sum()),"transaction_and_slippage_cost":float(costs.sum()),"mean_net_bar_return":float(net.mean()),"unannualized_sharpe":float(net.mean()/(net.std()+1e-12))}
