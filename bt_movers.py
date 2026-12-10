import os
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET = ZoneInfo("America/New_York")
SLIP = 0.0025
SIZE = 1000.0
MIN_EVENT = 0.40
MAX_EVENTS = 120
DAYS_BACK = 45

VARIANTS = {
    "old_1.2pct": dict(floor=0.003, target=0.012, tstart=0.006, tdrop=0.0035, peak=False, uncapped=False),
    "wide_nofilter": dict(floor=0.03, target=0.07, tstart=0.03, tdrop=0.015, peak=False, uncapped=True),
    "wide_antipeak": dict(floor=0.03, target=0.07, tstart=0.03, tdrop=0.015, peak=True, uncapped=True),
    "mid_antipeak": dict(floor=0.015, target=0.04, tstart=0.02, tdrop=0.01, peak=True, uncapped=True),
}


def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def sim(df, prev_close, p):
    c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    n = len(c)
    if n < 40:
        return [], None
    e5, e12 = ema(c, 5), ema(c, 12)
    trades = []
    pos = None
    cool = -99
    day_high = np.maximum.accumulate(c)
    hi_idx = np.zeros(n, int)
    for i in range(n):
        hi_idx[i] = i if c[i] >= day_high[i] else hi_idx[i - 1]
    for i in range(20, n):
        px = c[i]
        if pos is not None:
            pos["peak"] = max(pos["peak"], px)
            gain = px / pos["entry"] - 1
            pk = pos["peak"] / pos["entry"] - 1
            sell = False
            if gain >= p["floor"] + SLIP * 2:
                if gain >= p["target"]:
                    sell = True
                elif pk >= p["tstart"] and (pos["peak"] - px) / pos["peak"] >= p["tdrop"]:
                    sell = True
            if sell:
                out = px * (1 - SLIP)
                trades.append(dict(pnl=(out / pos["entry"] - 1) * SIZE, kind="sold", bars=i - pos["i"]))
                pos = None
                cool = i
            continue
        if i - cool < 3:
            continue
        dm = px / prev_close - 1
        if dm < 0.025 or (not p["uncapped"] and dm > 0.80):
            continue
        if px < 1.0:
            continue
        mom = px / c[i - 8] - 1
        if mom < 0.0015:
            continue
        if px < day_high[i] * (1 - 0.03):
            continue
        if not (e5[i] > e12[i] and px > e5[i]):
            continue
        if p["peak"]:
            run15 = px / c[i - 15] - 1
            if run15 > 0.25:
                continue
            since_hi = i - hi_idx[i]
            low10 = c[i - 10:i + 1].min()
            if px / low10 - 1 > 0.18:
                continue
            avg_v = v[max(0, i - 30):i].mean() + 1
            rng = (df["high"].iloc[i] - df["low"].iloc[i]) / px
            if v[i] > 6 * avg_v and rng > 0.04:
                continue
            if dm > 1.0 and since_hi == 0 and mom > 0.08:
                continue
            if day_high[i] / low10 - 1 < 0.01:
                continue
        pos = dict(entry=px * (1 + SLIP), peak=px, i=i)
    if pos is not None:
        trades.append(dict(pnl=(c[-1] * (1 - SLIP) / pos["entry"] - 1) * SIZE, kind="bag", bars=n - pos["i"]))
    return trades, None


def summarize(name, allt):
    sold = [t for t in allt if t["kind"] == "sold"]
    bags = [t for t in allt if t["kind"] == "bag"]
    r = sum(t["pnl"] for t in sold)
    b = sum(t["pnl"] for t in bags)
    wins = sum(1 for t in sold if t["pnl"] > 0)
    print("%-16s sold=%4d win=%4d realized=%9.0f bags=%3d bagMTM=%9.0f total=%9.0f" % (name, len(sold), wins, r, len(bags), b, r + b))


def main():
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetAssetsRequest
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import DataFeed

    key = os.environ["ALPACA_API_KEY"]
    sec = os.environ["ALPACA_SECRET_KEY"]
    tc = TradingClient(key, sec, paper=True)
    acct = tc.get_account()
    print("ACCOUNT equity=%s cash=%s" % (acct.equity, acct.cash), flush=True)
    dc = StockHistoricalDataClient(key, sec)
    assets = tc.get_all_assets(GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY))
    syms = [a.symbol for a in assets if a.tradable and a.symbol.isalpha() and len(a.symbol) <= 5]
    print("universe", len(syms), flush=True)
    end = datetime.now(timezone.utc) - timedelta(minutes=20)
    start = end - timedelta(days=DAYS_BACK)
    events = []
    t0 = time.time()
    for k in range(0, len(syms), 150):
        chunk = syms[k:k + 150]
        try:
            bars = dc.get_stock_bars(StockBarsRequest(symbol_or_symbols=chunk, timeframe=TimeFrame.Day, start=start, end=end, feed=DataFeed.IEX)).df
        except Exception as e:
            print("daily err", k, str(e)[:80], flush=True)
            continue
        if bars.empty:
            continue
        for s, g in bars.groupby(level=0):
            g = g.droplevel(0)
            cl = g["close"].to_numpy(float)
            vo = g["volume"].to_numpy(float)
            for j in range(1, len(g)):
                if cl[j - 1] >= 1.0 and cl[j] / cl[j - 1] - 1 >= MIN_EVENT and vo[j] >= 50000:
                    events.append((s, g.index[j].date(), cl[j - 1], cl[j] / cl[j - 1] - 1))
        if time.time() - t0 > 900:
            break
    events.sort(key=lambda e: e[1], reverse=True)
    print("events", len(events), flush=True)
    events = events[:MAX_EVENTS]
    results = {k: [] for k in VARIANTS}
    used = 0
    for s, d, pc, mv in events:
        s0 = datetime(d.year, d.month, d.day, 4, 0, tzinfo=ET).astimezone(timezone.utc)
        s1 = datetime(d.year, d.month, d.day, 20, 0, tzinfo=ET).astimezone(timezone.utc)
        try:
            mb = dc.get_stock_bars(StockBarsRequest(symbol_or_symbols=s, timeframe=TimeFrame.Minute, start=s0, end=s1, feed=DataFeed.IEX)).df
        except Exception as e:
            continue
        if mb.empty:
            continue
        mb = mb.droplevel(0).reset_index(drop=True)
        if len(mb) < 60:
            continue
        used += 1
        for name, p in VARIANTS.items():
            tr, _ = sim(mb, pc, p)
            results[name].extend(tr)
    print("events simulated", used, "of", len(events), flush=True)
    for name in VARIANTS:
        summarize(name, results[name])
    for name in VARIANTS:
        sold = [t["pnl"] for t in results[name] if t["kind"] == "sold"]
        if sold:
            print(name, "avg_sold=%.1f median=%.1f max=%.0f" % (np.mean(sold), np.median(sold), max(sold)))


if __name__ == "__main__":
    main()
