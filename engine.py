import numpy as np
import pandas as pd
import news as nw
from core import ema_day, rsi_day, vwap_day, sim_symbol, atr_pct_day, liq_day

SLIP = 0.0003
WARMUP = 30
FLAT_MIN = 15 * 60 + 50
ALLOC = 0.20
INF = 10**9


def prep(df, items=None):
    df = df.copy()
    df.index = df.index.tz_convert("America/New_York")
    df = df.between_time("09:30", "15:59")
    if len(df) < 500:
        return None
    idx = df.index
    n = len(df)
    ncnt, nsent = nw.align(idx.as_unit("ns").asi8, items)
    mod = (idx.hour * 60 + idx.minute).to_numpy().astype(np.int32)
    day = ((idx.normalize().tz_localize(None) - pd.Timestamp("2000-01-01")).days).to_numpy().astype(np.int32)
    h, l, c, v = (df[k].to_numpy(dtype=np.float64) for k in ("high", "low", "close", "volume"))
    vwap = vwap_day(h, l, c, v, day)
    atrp = atr_pct_day(h, l, c, day, 14)
    liq = liq_day(c, v, day, 20)
    s = pd.Series(np.where(mod < FLAT_MIN, np.arange(n), -1))
    flat = s.groupby(day).transform("max").to_numpy().astype(np.int32)
    first = pd.Series(np.arange(n)).groupby(day).transform("min").to_numpy()
    bar = (np.arange(n) - first).astype(np.int32)
    f = np.float32
    return {"o": df["open"].to_numpy(dtype=f), "h": h.astype(f), "l": l.astype(f), "c": c.astype(f), "vwap": vwap.astype(f), "atrp": atrp.astype(f), "liq": liq.astype(f), "ncnt": ncnt, "nsent": nsent,
            "mod": mod, "day": day, "bar": bar, "flat": flat, "n": n}


def simulate(S, p, syms, day_lo, day_hi, slip=SLIP):
    chunks = []
    for sym in syms:
        d = dict(S[sym])
        for k in ("o", "h", "l", "c", "vwap", "atrp", "liq"):
            d[k] = d[k].astype(np.float64)
        c, day = d["c"], d["day"]
        ef = ema_day(c, day, p["ema_f"])
        es = ema_day(c, day, p["ema_s"])
        rs = rsi_day(c, day, p["rsi_len"])
        out = np.empty(d["n"] // 3 + 10)
        k = sim_symbol(d["o"], d["h"], d["l"], c, d["vwap"], d["mod"], day, d["bar"], d["flat"], ef, es, rs,
                       d["atrp"], d["liq"], d["ncnt"], d["nsent"], float(p["rsi_buy"]), float(p["rsi_sell"]), p["take_atr"], p["stop_atr"],
                       int(p["max_hold"]), int(p["t_start"]), int(p["t_end"]), float(p["min_liq"]),
                       int(p["news_mode"]), float(p["news_thr"]),
                       int(day_lo), int(day_hi), WARMUP, FLAT_MIN, slip, 5.0, out)
        chunks.append(out[:k])
    return np.concatenate(chunks) if chunks else np.array([])


def stats(r):
    if len(r) == 0:
        return {"n": 0, "mean": 0.0, "win": 0.0, "pf": 0.0, "t": -99.0}
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    sd = r.std() or 1e-9
    return {"n": int(len(r)), "mean": float(r.mean()), "win": float((r > 0).mean()),
            "pf": float(w / l) if l > 0 else 99.0, "t": float(r.mean() / sd * np.sqrt(len(r)))}


def sample(rng):
    ef = int(rng.integers(8, 31))
    return {
        "take_atr": float(rng.choice([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])),
        "stop_atr": float(rng.choice([0.5, 0.75, 1.0, 1.5, 2.0])),
        "rsi_len": int(rng.choice([2, 3, 4, 5])),
        "rsi_buy": int(rng.choice([5, 10, 15, 20, 25, 30, 35])),
        "rsi_sell": int(rng.choice([55, 60, 65, 70, 75, 80, 85])),
        "ema_f": ef,
        "ema_s": int(rng.integers(ef + 10, 101)),
        "max_hold": int(rng.choice([10, 15, 20, 30, 45, 60])),
        "t_start": int(rng.choice([600, 630, 660])),
        "t_end": int(rng.choice([840, 900, 930])),
        "min_liq": float(rng.choice([0, 5000, 20000, 50000])),
        "news_mode": int(rng.choice([0, 0, 1, 2, 3])),
        "news_thr": float(rng.choice([0.05, 0.15, 0.3])),
    }


def mutate(p, rng):
    q = dict(p)
    fresh = sample(rng)
    for k in rng.choice(list(p), size=int(rng.integers(1, 3)), replace=False):
        q[k] = fresh[k]
    if q["ema_s"] < q["ema_f"] + 5:
        q["ema_s"] = q["ema_f"] + 10
    return q


def search(S, trials=6000, refine=150, top_k=12, split=0.7, min_trades=150, search_syms=200, seed=0, log=print):
    from tqdm.auto import tqdm
    rng = np.random.default_rng(seed)
    syms = sorted(S)
    rng.shuffle(syms)
    A = syms[:search_syms]
    B = syms[search_syms:search_syms + 250]
    days = np.unique(np.concatenate([np.unique(S[s]["day"]) for s in syms]))
    cut = int(days[int(len(days) * split)])
    top = int(days[-1]) + 1
    log(f"{len(days)} days, {len(A)} search symbols, {len(B)} holdout symbols")
    A0 = A[:15]
    A1 = A[:40]
    d0 = int(days[int(len(days) * split * 0.4)])
    c0 = []
    for _ in tqdm(range(trials), desc="screen1"):
        p = sample(rng)
        t0 = stats(simulate(S, p, A0, 0, d0))
        if t0["n"] >= max(10, min_trades // 12):
            c0.append((p, t0["t"]))
    c0.sort(key=lambda x: x[1], reverse=True)
    cands = []
    for p, _ in tqdm(c0[:1000], desc="screen2"):
        t1 = stats(simulate(S, p, A1, 0, cut))
        if t1["n"] >= min_trades // 4:
            cands.append((p, t1["t"]))
    cands.sort(key=lambda x: x[1], reverse=True)
    pool = []
    for p, _ in tqdm(cands[:250], desc="full"):
        tr = stats(simulate(S, p, A, 0, cut))
        if tr["n"] >= min_trades:
            pool.append((p, tr))
    pool.sort(key=lambda x: x[1]["t"], reverse=True)
    best = pool[:top_k]
    for p0, _ in tqdm(list(best), desc="refine"):
        for _ in range(refine):
            q = mutate(p0, rng)
            tr = stats(simulate(S, q, A, 0, cut))
            if tr["n"] >= min_trades:
                pool.append((q, tr))
    pool.sort(key=lambda x: x[1]["t"], reverse=True)
    out = []
    for p, tr in pool[:20]:
        out.append({"params": p, "train": tr,
                    "val_same": stats(simulate(S, p, A, cut, top)),
                    "val_new": stats(simulate(S, p, B, cut, top)),
                    "stress": stats(simulate(S, p, B, cut, top, slip=SLIP * 2))})
    out.sort(key=lambda r: min(r["val_same"]["mean"], r["val_new"]["mean"]) if r["train"]["mean"] > 0 else -1, reverse=True)
    return out
