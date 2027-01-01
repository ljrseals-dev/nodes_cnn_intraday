"""Intermarket walk-forward, per the Master Prompt.
python intermarket_wf.py primary.json related1.json ...   (none: synthetic controls)
Related values are taken from dates strictly BEFORE the primary date (no leak).
Search is a local exhaustive grid, a stand-in for Brute Genius. Not financial advice."""
import itertools, sys
import numpy as np, sympy as sp
from log_writer import RunLog
from nodes_forecast import load

a_, b_ = sp.symbols("ret_p ret_r")
MOM = sp.lambdify((a_, b_), a_ - b_, "numpy")          # symbolic feature
GRID = list(itertools.product((8,32), (8,32), (.01,.1), (False,True)))  # window, hidden, wd, use_related

def daily(path):
    days, a = load(path)
    keys, idx = np.unique(days, return_inverse=True)
    out = []
    for i in range(len(keys)):
        x = a[idx == i]
        out.append((x[0,0], x[:,1].max(), x[:,2].min(), x[-1,3], x[:,4].sum()))
    return keys, np.array(out)

def ret_vol(c):
    r = np.r_[0.0, np.diff(np.log(c))]
    v = np.array([r[max(0,t-19):t+1].std() for t in range(len(r))])
    return r, v

def features(primary, related):
    d, p = primary
    r, v = ret_vol(p[:,3])
    cols, ok = [r, v, np.log(p[:,1]/p[:,2])], np.arange(len(d)) >= 21
    for rd, x in related:
        rr, rv = ret_vol(x[:,3])
        j = np.searchsorted(rd, d, side="left") - 1
        ok &= j >= 21
        j = np.maximum(j, 0)
        cols += [rr[j], rv[j], MOM(r, rr[j])]
    y = (np.r_[np.diff(p[:,3]), 0] > 0).astype(int)
    return np.stack(cols, 1)[ok][:-1], y[ok][:-1]

def train(A, y, Av, yv, hidden, wd, seed=0, epochs=15, lr=1e-3):
    """hidden=0 gives logistic regression."""
    g = np.random.default_rng(seed)
    n = A.shape[1]
    p = ([g.normal(0, n**-.5, (hidden,n)), np.zeros(hidden), g.normal(0, hidden**-.5, hidden), np.zeros(1)]
         if hidden else [np.zeros(n), np.zeros(1)])
    def fwd(X):
        h = np.tanh(X @ p[0].T + p[1]) if hidden else X
        return 1/(1+np.exp(-(h @ p[-2] + p[-1]))), h
    m, s, t, best = [0*w for w in p], [0*w for w in p], 0, (9e9, None)
    for _ in range(epochs):
        order = g.permutation(len(y))
        for k in range(0, len(y), 64):
            i = order[k:k+64]; X = A[i]; q, h = fwd(X); e = (q - y[i])/len(i); t += 1
            if hidden:
                d = np.outer(e, p[2]) * (1-h**2)
                grads = [d.T @ X, d.sum(0), h.T @ e, e.sum(keepdims=True)]
            else:
                grads = [X.T @ e, e.sum(keepdims=True)]
            for n_, gr in enumerate(grads):
                m[n_] = .9*m[n_] + .1*gr; s[n_] = .999*s[n_] + .001*gr**2
                p[n_] = p[n_]*(1-lr*wd) - lr*(m[n_]/(1-.9**t))/(np.sqrt(s[n_]/(1-.999**t))+1e-8)
        q = np.clip(fwd(Av)[0], 1e-7, 1-1e-7)
        loss = -np.mean(yv*np.log(q) + (1-yv)*np.log(1-q))
        if loss < best[0]:
            best = (loss, [w.copy() for w in p])
    p[:] = best[1]
    return best[0], lambda X: fwd(X)[0]

def walk_forward(F, y, label, first=750, size=150, emb=32):
    hits = {"search": [], "logistic": [], "majority": []}
    log = RunLog(dict(seed=0, data=label, grid=len(GRID), first=first, size=size))
    fold, t = 0, first
    while t + 2*(emb+size) <= len(y):
        va = np.arange(t+emb, t+emb+size); te = va + size + emb
        Z = (F - F[:t].mean(0)) / (F[:t].std(0) + 1e-9)         # train-only scaling
        def win(ends, w, rel):
            X = Z if rel else Z[:,:3]
            return np.stack([X[e-w+1:e+1].ravel() for e in ends])
        best = None
        for w, h, wd, rel in GRID:
            tr = np.arange(w-1, t)
            loss, f = train(win(tr,w,rel), y[tr], win(va,w,rel), y[va], h, wd)
            if best is None or loss < best[0]:
                best = (loss, f, w, rel)
        loss, f, w, rel = best
        tr = np.arange(31, t)
        _, lf = train(win(tr,32,True), y[tr], win(va,32,True), y[va], 0, .1)
        res = {"search": np.mean((f(win(te,w,rel)) > .5) == y[te]),
               "logistic": np.mean((lf(win(te,32,True)) > .5) == y[te]),
               "majority": np.mean(y[te] == int(y[:t].mean() > .5))}   # from train only
        for k in res: hits[k].append(res[k])
        fold += 1
        log.write(0, None, float(loss), {k: float(v) for k,v in res.items()}, f"fold {fold} test")
        t += size
    if not fold:
        raise SystemExit("need about 1,100 or more aligned days")
    print(f"{label}: folds={fold} " + " ".join(f"{k}={np.mean(v):.1%}" for k,v in hits.items()))

def synthetic(signal, n=2000, seed=0):
    g = np.random.default_rng(seed)
    rel = g.normal(0, .01, (3,n))
    r = g.normal(0, .01, n)
    r[2:] += signal * rel[0,:-2]        # related market 1 leads by two days
    days = np.datetime64("2018-01-01") + np.arange(n)
    mk = lambda x: (days.astype(str), np.stack([c := 100*np.exp(np.cumsum(x)), c*1.005, c*.995, c, np.ones(n)], 1))
    return mk(r), [mk(x) for x in rel]

if __name__ == "__main__":
    files = sys.argv[1:]
    if len(files) > 1:
        walk_forward(*features(daily(files[0]), [daily(f) for f in files[1:]]), "real")
    elif files:
        raise SystemExit("give a primary file and at least one related file")
    else:
        pri, rel = synthetic(.8)
        F, y = features(pri, rel)
        cut = 1500
        pri2 = (pri[0], pri[1].copy()); pri2[1][cut:] *= 3
        assert np.array_equal(F[:cut-30], features(pri2, rel)[0][:cut-30]), "LEAK"
        walk_forward(F, y, "synthetic planted signal 0.8")
        walk_forward(*features(*synthetic(0.0)), "synthetic control")
