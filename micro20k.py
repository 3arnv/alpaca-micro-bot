import os
import signal
import csv
import time
import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import timedelta
from alpaca.data.enums import DataFeed

SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "XLK", "SMH", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "NFLX", "COST", "JPM", "PLTR", "COIN"]
BANKROLL = 10000
ALLOC = 0.08
MAX_POS = 10
MIN_PROFIT = 0.0025
RSI_LEN = 8
RSI_MAX = 82
FAST = 6
SLOW = 18
WARMUP = 32
SAMPLE_SEC = 10
COOLDOWN_MIN = 1
MAX_SPREAD = 0.0007
MOM_MIN = 0.0004
BRK_LEN = 30
VOL_MULT = 1.3
LOG = "micro20k_trades.csv"
ET = ZoneInfo("America/New_York")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("micro20k")

KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]
trading = TradingClient(KEY, SECRET, paper=True)
data = StockHistoricalDataClient(KEY, SECRET)


def rsi(c, n):
    d = np.diff(c)
    up = np.clip(d, 0, None)
    dn = np.clip(-d, 0, None)
    a = 1.0 / n
    u = 0.0
    w = 0.0
    for x, y in zip(up, dn):
        u = a * x + (1 - a) * u
        w = a * y + (1 - a) * w
    return 100.0 - 100.0 / (1.0 + u / (w if w > 0 else 1e-9))


def ema(c, n):
    return pd.Series(c).ewm(span=n, adjust=False).mean().to_numpy()


def session(now):
    wd = now.weekday()
    m = now.hour * 60 + now.minute
    if wd == 5:
        return None
    if wd == 4 and m >= 1200:
        return None
    if wd == 6 and m < 1200:
        return None
    if m >= 1200 or m < 240:
        return "overnight"
    return "day"


def quotes(sess):
    feed = DataFeed.OVERNIGHT if sess == "overnight" else DataFeed.IEX
    r = data.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=SYMBOLS, feed=feed))
    out = {}
    for s, q in r.items():
        if q.bid_price and q.ask_price and q.ask_price >= q.bid_price > 0:
            if (q.ask_price - q.bid_price) / q.ask_price <= MAX_SPREAD:
                out[s] = (float(q.bid_price), float(q.ask_price))
    return out


def volume_ratio():
    out = {}
    try:
        st = datetime.now(timezone.utc) - timedelta(minutes=40)
        r = data.get_stock_bars(StockBarsRequest(symbol_or_symbols=SYMBOLS, timeframe=TimeFrame.Minute, start=st, feed=DataFeed.IEX))
        for sym, bars in r.data.items():
            vv = [float(b.volume) for b in bars]
            if len(vv) >= 12:
                base = np.mean(vv[-21:-2]) if len(vv) > 21 else np.mean(vv[:-2])
                out[sym] = (np.mean(vv[-3:-1]) / base) if base > 0 else 0.0
    except Exception as e:
        log.warning("bars failed %s", e)
    return out


def note(side, sym, qty, price, why):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "side", "symbol", "qty", "price", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), side, sym, qty, round(price, 4), why])


def _hang(a, b):
    raise TimeoutError("hung call")


def main():
    signal.signal(signal.SIGALRM, _hang)
    hist = {s: [] for s in SYMBOLS}
    last_buy = {}
    bad = {}
    vr = {}
    vr_at = 0
    log.info("micro20k started bankroll=%s profit-only exits", BANKROLL)
    while True:
        t0 = time.time()
        signal.alarm(40)
        try:
            now = datetime.now(ET)
            sess = session(now)
            if sess is None:
                log.info("market closed for the weekend, sleeping")
                signal.alarm(0)
                time.sleep(900)
                continue
            acct = trading.get_account()
            eq = float(acct.equity)
            cash = float(acct.cash)
            q = quotes(sess)
            for s, (bd, ak) in q.items():
                hist[s].append((bd + ak) / 2)
                hist[s] = hist[s][-200:]
            for o in trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN)):
                if (datetime.now(timezone.utc) - o.submitted_at).total_seconds() > 120:
                    try:
                        trading.cancel_order_by_id(o.id)
                    except Exception:
                        pass
            if sess == "day" and time.time() - vr_at > 60:
                vr = volume_ratio()
                vr_at = time.time()
            pos = {p.symbol: p for p in trading.get_all_positions() if p.asset_class.value == "us_equity"}
            open_syms = {o.symbol for o in trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))}
            for s, p in pos.items():
                if s in open_syms or s not in q:
                    continue
                avg = float(p.avg_entry_price)
                bid = q[s][0]
                if bid >= avg * (1 + MIN_PROFIT):
                    try:
                        trading.submit_order(LimitOrderRequest(symbol=s, qty=int(float(p.qty)), side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=round(bid, 2), extended_hours=True))
                        note("sell", s, p.qty, bid, "profit %.2f%%" % ((bid / avg - 1) * 100))
                        log.info("SELL %s @%.2f profit %.2f%%", s, bid, (bid / avg - 1) * 100)
                    except Exception as e:
                        log.warning("sell failed %s %s", s, e)
            slots = MAX_POS - len(pos) - len([x for x in open_syms if x not in pos])
            if slots > 0:
                cands = []
                for s, h in hist.items():
                    if s in pos or s in open_syms or s not in q or len(h) < WARMUP:
                        continue
                    if s in bad and time.time() < bad[s]:
                        continue
                    if s in last_buy and time.time() - last_buy[s] < COOLDOWN_MIN * 60:
                        continue
                    c = np.array(h, dtype=float)
                    es = ema(c, SLOW)
                    ef = ema(c, FAST)
                    r = rsi(c[-40:], RSI_LEN)
                    mom = c[-1] / c[-7] - 1
                    if es[-1] > es[-7] and ef[-1] > es[-1] and c[-1] > ef[-1] and mom > MOM_MIN and 50 < r < RSI_MAX and c[-1] >= c[-BRK_LEN - 1:-1].max() and (sess != "day" or not vr or vr.get(s, 0) >= VOL_MULT):
                        cands.append((-mom, s, r))
                cands.sort()
                for _, s, r in cands[:slots]:
                    ask = q[s][1]
                    qty = int(min(BANKROLL * ALLOC, cash * 0.95) // ask)
                    if qty < 1:
                        continue
                    try:
                        trading.submit_order(LimitOrderRequest(symbol=s, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY, limit_price=round(ask * 1.0005, 2), extended_hours=True))
                        last_buy[s] = time.time()
                        cash -= qty * ask
                        note("buy", s, qty, ask, "uptrend rsi %.1f %s" % (r, sess))
                        log.info("BUY %s x%d @%.2f rsi=%.1f %s", s, qty, ask, r, sess)
                    except Exception as e:
                        bad[s] = time.time() + 1800
                        log.warning("buy failed %s %s", s, e)
            log.info("eq=%.2f cash=%.2f sess=%s quotes=%d pos=%s", eq, cash, sess, len(q), sorted(pos))
        except Exception as e:
            log.warning("loop error %s", e)
        signal.alarm(0)
        time.sleep(max(5, SAMPLE_SEC - (time.time() - t0)))


if __name__ == "__main__":
    main()
