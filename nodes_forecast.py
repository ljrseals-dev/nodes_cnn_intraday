"""Next-day open/high/low/close/volume forecast with Vegas tunnel + harmonic signal.
python nodes_forecast.py candles.json      (no file: synthetic demo)
Research only. NumPy only. Past-only inputs; settings chosen on validation."""
import itertools, json, sys
from datetime import datetime, timezone
import numpy as np
from dataset import synthetic_ohlcv

TKEYS = ("timestamp", "open_time", "time", "date", "ts")
COLS = ("open", "high", "low", "close", "volume")
RATIOS = {  # AB/XA, BC/AB, CD/BC, AD/XA
    "Gartley":   ((.55,.68),(.382,.886),(1.13,1.618),(.70,.87)),
    "Bat":       ((.35,.55),(.382,.886),(1.618,2.618),(.83,.94)),
    "Butterfly": ((.70,.87),(.382,.886),(1.618,2.24),(1.20,1.68)),
    "Crab":      ((.35,.68),(.382,.886),(2.24,3.618),(1.50,1.72))}

def day_of(t):
    if isinstance(t, str) and not t.replace(".", "").isdigit():
        return t[:10]
    s = float(t)
    return datetime.fromtimestamp(s/1000 if s > 1e11 else s, timezone.utc).date().isoformat()

def load(path):
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        k = next(k for k in TKEYS if k in raw)
        raw = [dict(zip((k,)+COLS, r)) for r in zip(raw[k], *(raw[c] for c in COLS))]
    if isinstance(raw[0], dict):
        k = next(k for k in TKEYS if k in raw[0])
        raw = [[r[k]] + [r[c] for c in COLS] for r in raw]
    raw.sort(key=lambda r: r[0] if isinstance(r[0], str) else float(r[0]))
    a = np.array([[float(v) for v in r[1:6]] for r in raw])
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("values must be finite and above zero")
    return [day_of(r[0]) for r in raw], a

def equation(a):
    """PLACEHOLDER price equation per candle (typical price). Replace with yours."""
    return (a[:,1] + a[:,2] + a[:,3]) / 3

def ema(x, n):
    out = x.copy()
    for t in range(1, len(x)):
        out[t] = out[t-1] + 2/(n+1) * (x[t]-out[t-1])
    return out

def harmonic(h, l, k=5):
    """+1/-1 on the bar where point D is confirmed (D + k bars)."""
    sig, names, piv = np.zeros(len(h), int), {}, []
    for t in range(k, len(h)-k):
        for price, kind, src, best in ((h[t],"H",h,max), (l[t],"L",l,min)):
            if price != best(src[t-k:t+k+1]):
                continue
            if piv and piv[-1][1] == kind:
                if best(price, piv[-1][0]) != price:
                    continue
                piv[-1] = (price, kind)
            else:
                piv.append((price, kind))
            if len(piv) < 5:
                continue
            x,a,b,c,d = [p[0] for p in piv[-5:]]
            legs = abs(a-x), abs(b-a), abs(c-b), abs(d-c)
            if min(legs) == 0:
                continue
            r = (legs[1]/legs[0], legs[2]/legs[1], legs[3]/legs[2], abs(a-d)/legs[0])
            for name, spec in RATIOS.items():
                if all(lo <= v <= hi for v, (lo,hi) in zip(r, spec)):
                    sig[t+k] = 1 if kind == "L" else -1
                    names[t+k] = name
                    break
    return sig, names

def mode(x, bins=20):
    n, e = np.histogram(x, bins)
    i = n.argmax()
    return (e[i] + e[i+1]) / 2

def daily(days, a):
    eq, c = equation(a), a[:,3]
    e1, e2, f = ema(c, 144), ema(c, 169), ema(c, 12)   # book ch.15: 12 EMA filter
    trend = np.where((c > np.maximum(e1,e2)) & (f > np.maximum(e1,e2)), 1,
                     np.where((c < np.minimum(e1,e2)) & (f < np.minimum(e1,e2)), -1, 0))
    trend[:169] = 0
    sig, names = harmonic(a[:,1], a[:,2])
    keys, D = sorted(set(days)), []
    arr = np.array(days)
    for d in keys:
        i = np.where(arr == d)[0]
        x = eq[i]
        D.append((a[i[0],0], a[i,1].max(), a[i,2].min(), c[i[-1]], a[i,4].sum(),
                  x.mean(), np.median(x), mode(x), trend[i[-1]],
                  sig[i][sig[i] != 0][-1] if sig[i].any() else 0))
    return keys, np.array(D, float), names

CENTER = {"mean": np.mean, "median": np.median, "mode": mode}
ANCHOR = {"close": 3, "day_mean": 5, "day_median": 6, "day_mode": 7}

def predict(D, t, col, look, center, anchor, filt):
    """Forecast day t+1 from days <= t: (point, low10, high90)."""
    base = D[:, 4 if col == 4 else ANCHOR[anchor]]
    j = np.arange(max(0, t-look), t)            # targets j+1 <= t
    if filt:
        s = {"trend": 8, "harmonic": 9}[filt]
        m = j[D[j,s] == D[t,s]]
        if len(m) >= 10:
            j = m
    r = np.log(D[j+1,col] / base[j])
    return tuple(base[t]*np.exp(v) for v in
                 (CENTER[center](r), np.quantile(r,.1), np.quantile(r,.9)))

def score(D, ts, col, cfg):
    p = np.array([predict(D, t, col, *cfg) for t in ts])
    y = D[ts+1, col]
    err = float(np.mean(np.abs(p[:,0]-y) / y))
    return err, float(np.mean((y >= p[:,1]) & (y <= p[:,2])))

def main(path=None):
    if path:
        days, a = load(path)
    else:
        a = synthetic_ohlcv(24*500, 0)
        days = [day_of(1700006400 + 3600*i) for i in range(len(a))]
        print("SYNTHETIC DEMO: not market data")
    keys, D, _ = daily(days, a)
    if len(D) < 200:
        raise SystemExit("need at least 200 complete days")
    n = len(D)
    val = np.arange(int(n*.6), int(n*.8))
    test = np.arange(int(n*.8)+1, n-1)
    grid = list(itertools.product((20,60,120,250), CENTER, ANCHOR, (None,"trend","harmonic")))
    print(f"{n} days, {len(grid)} settings per target. Forecast for the day after {keys[-1]}")
    for col, name in enumerate(("open","high","low","close","volume")):
        g = grid if col < 4 else [x for x in grid if x[2] == "close"]
        best = min(g, key=lambda cfg: score(D, val, col, cfg)[0])
        err, cover = score(D, test, col, best)
        naive = np.mean(np.abs(D[test, 3 if col == 0 else col] - D[test+1,col]) / D[test+1,col])
        p, lo, hi = predict(D, n-1, col, *best)
        print(f"{name:6} {p:,.2f}  [{lo:,.2f} .. {hi:,.2f}]  test err {err:.2%} "
              f"vs naive {naive:.2%} {'better' if err < .95*naive else 'no clear edge'}, range hit {cover:.0%}")
    print("latest day price mean/median/mode: " + " / ".join(f"{v:,.2f}" for v in D[-1,5:8]))
    t, h = int(D[-1,8]), int(D[-1,9])
    print("SIGNAL:", {1:"BUY",-1:"SELL"}.get(h, "WAIT") if h == t else "WAIT",
          f"(tunnel {t:+d}, harmonic today {h:+d})")

if __name__ == "__main__":
    main(*sys.argv[1:2])
