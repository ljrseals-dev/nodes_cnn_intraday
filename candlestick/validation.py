"""Reusable chronological-split and classification validation helpers."""
import numpy as np

def chronological_folds(n,*,min_train,validation_size,test_size,embargo=0):
    if min(n,min_train,validation_size,test_size)<=0 or embargo<0: raise ValueError("invalid fold dimensions")
    folds=[]; start=min_train
    while start+2*embargo+validation_size+test_size<=n:
        val=np.arange(start+embargo,start+embargo+validation_size); test=np.arange(val[-1]+1+embargo,val[-1]+1+embargo+test_size)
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
        rows.append((precision,recall,2*precision*recall/(precision+recall) if precision+recall else 0.))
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
