import os
import signal
import csv
import math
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
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import StockLatestQuoteRequest, MarketMoversRequest, MostActivesRequest
from alpaca.data.enums import DataFeed

BANKROLL = 20000
ALLOC = 0.06
ALLOC_W = 0.04
MAX_POS = 8
MIN_PRICE = 1.5
MAX_PRICE = 600.0
MIN_DAY_MOVE = 2.5
MAX_DAY_MOVE = 100000.0
WIDE_MOVE = 40.0
FLOOR_W = 0.03
TARGET_W = 0.07
TRAIL_START_W = 0.03
TRAIL_DROP_W = 0.015
SPREAD_DAY_W = 0.006
SPREAD_NIGHT_W = 0.005
SAMPLE_SEC = 15
REFRESH_SEC = 60
WARMUP = 10
MOM_N = 8
MOM_MIN = 0.0015
NEAR_HIGH = 0.006
FADE_MAX = 0.015
SPREAD_DAY = 0.0025
SPREAD_NIGHT = 0.002
FLOOR = 0.003
TARGET = 0.012
TRAIL_START = 0.006
TRAIL_DROP = 0.0035
COOLDOWN_MIN = 1
TP = 0.0035
TP_W = 0.010
STOP_DD = 0.01
LOG = "scalp_trades.csv"
ET = ZoneInfo("America/New_York")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("movers")

KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]
trading = TradingClient(KEY, SECRET, paper=True)
data = StockHistoricalDataClient(KEY, SECRET)
screen = ScreenerClient(KEY, SECRET)


def ema(c, n):
    return pd.Series(c).ewm(span=n, adjust=False).mean().to_numpy()


def proof(c):
    if len(c) < 8:
        return False
    d = np.diff(c[-7:])
    ups = int((d > 0).sum())
    return ups >= 4 and c[-1] > c[-7] * 1.001 and c[-1] >= c[-4:].max() * 0.9995 and c[-1] > ema(c, 12)[-1]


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


def ok_symbol(s):
    return s.isalpha() and 1 <= len(s) <= 5 and s.isupper()


def candidates():
    out = {}
    try:
        mv = screen.get_market_movers(MarketMoversRequest(top=50))
        for g in mv.gainers:
            if ok_symbol(g.symbol) and MIN_PRICE <= g.price <= MAX_PRICE and MIN_DAY_MOVE <= g.percent_change <= MAX_DAY_MOVE:
                out[g.symbol] = g.percent_change
    except Exception as e:
        log.warning("movers failed %s", e)
    try:
        ma = screen.get_most_actives(MostActivesRequest(top=50, by="volume"))
        for a in ma.most_actives:
            if ok_symbol(a.symbol) and a.symbol not in out:
                out[a.symbol] = 0.0
    except Exception as e:
        log.warning("actives failed %s", e)
    return out


def quotes(syms, sess):
    feed = DataFeed.OVERNIGHT if sess == "overnight" else DataFeed.IEX
    limit = SPREAD_NIGHT_W if sess == "overnight" else SPREAD_DAY_W
    out = {}
    syms = list(syms)
    for i in range(0, len(syms), 50):
        try:
            r = data.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=syms[i:i + 50], feed=feed))
        except Exception as e:
            log.warning("quote chunk failed %s", e)
            continue
        for s, q in r.items():
            if q.bid_price and q.ask_price and q.ask_price >= q.bid_price > 0:
                if (q.ask_price - q.bid_price) / q.ask_price <= limit:
                    out[s] = (float(q.bid_price), float(q.ask_price), (q.ask_price - q.bid_price) / q.ask_price)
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
    hist = {}
    day_move = {}
    peak = {}
    wide = set()
    hwm = BANKROLL
    last_buy = {}
    bad = {}
    tradable = {}
    cand_at = 0
    log.info("movers started bankroll=%s profit-only exits", BANKROLL)
    while True:
        t0 = time.time()
        signal.alarm(50)
        try:
            sess = session(datetime.now(ET))
            if sess is None:
                log.info("market closed for the weekend, sleeping")
                signal.alarm(0)
                time.sleep(900)
                continue
            acct = trading.get_account()
            eq = float(acct.equity)
            hwm = max(hwm, eq)
            halt = eq < hwm * (1 - STOP_DD)
            if halt:
                log.warning("DRAWDOWN STOP eq=%.2f hwm=%.2f no new buys", eq, hwm)
            cash = float(acct.cash)
            if time.time() - cand_at > REFRESH_SEC:
                day_move = candidates()
                cand_at = time.time()
            pos = {p.symbol: p for p in trading.get_all_positions() if p.asset_class.value == "us_equity"}
            watch = set(day_move) | set(pos)
            q = quotes(watch, sess)
            for s, (bd, ak, _sp) in q.items():
                h = hist.setdefault(s, [])
                h.append((bd + ak) / 2)
                if len(h) > 240:
                    del h[:-240]
            for s in list(hist):
                if s not in watch:
                    del hist[s]
            orders = trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
            for o in orders:
                if o.side == OrderSide.BUY and (datetime.now(timezone.utc) - o.submitted_at).total_seconds() > 90:
                    try:
                        trading.cancel_order_by_id(o.id)
                    except Exception:
                        pass
            open_syms = {o.symbol for o in orders}
            for s, p in pos.items():
                if s not in q:
                    continue
                avg = float(p.avg_entry_price)
                bid = q[s][0]
                isw = s in wide or (day_move.get(s, 0) >= WIDE_MOVE)
                tpv = TP_W if isw else TP
                peak[s] = max(peak.get(s, avg), bid)
                if s in open_syms:
                    continue
                px = math.ceil(max(bid, avg * (1 + tpv)) * 100) / 100
                why = "tp"
                if why:
                    try:
                        trading.submit_order(LimitOrderRequest(symbol=s, qty=int(float(p.qty)), side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=px, extended_hours=True))
                        note("sell", s, p.qty, px, "%s +%.2f%%" % (why, (px / avg - 1) * 100))
                        log.info("SELL %s @%.2f %s +%.2f%%", s, px, why, (px / avg - 1) * 100)
                        peak.pop(s, None)
                    except Exception as e:
                        log.warning("sell failed %s %s", s, e)
            held = len(pos) + len([x for x in open_syms if x not in pos])
            slots = MAX_POS - held
            cands = []
            if slots > 0 and not halt:
                for s, dm in day_move.items():
                    h = hist.get(s, [])
                    if s in pos or s in open_syms or s not in q or len(h) < WARMUP or dm <= 0:
                        continue
                    if s in bad and time.time() < bad[s]:
                        continue
                    if s in last_buy and time.time() - last_buy[s] < COOLDOWN_MIN * 60:
                        continue
                    c = np.array(h, dtype=float)
                    mom = c[-1] / c[-MOM_N] - 1
                    hi = c.max()
                    ef = ema(c, 5)
                    es = ema(c, 12)
                    isw = dm >= WIDE_MOVE
                    spr = q[s][2]
                    if not isw and spr > (SPREAD_NIGHT if sess == "overnight" else SPREAD_DAY):
                        continue
                    if isw:
                        if len(c) < 40:
                            continue
                        run15 = c[-1] / c[-min(60, len(c))] - 1
                        run5 = c[-1] / c[-20] - 1
                        low = c[-40:].min()
                        if run15 > 0.25 or run5 > 0.12:
                            continue
                        if c[-1] / low - 1 < 0.01 or c[-1] / low - 1 > 0.18:
                            continue
                        if c[-1] >= hi * 0.998 or c[-1] < hi * 0.95:
                            continue
                        if not (mom > MOM_MIN and ef[-1] > es[-1] and c[-1] > ef[-1] and proof(c)):
                            continue
                        cands.append((-(mom * 100), s, mom, dm))
                    elif mom > MOM_MIN and c[-1] >= hi * (1 - NEAR_HIGH) and c[-1] >= hi * (1 - FADE_MAX) and ef[-1] > es[-1] and c[-1] > ef[-1] and proof(c):
                        cands.append((-(mom * 100 + dm * 0.1), s, mom, dm))
                cands.sort()
                for _, s, mom, dm in cands[:slots]:
                    ask = q[s][1]
                    qty = int(min(BANKROLL * (ALLOC_W if dm >= WIDE_MOVE else ALLOC), cash * 0.95) // ask)
                    if qty < 1:
                        continue
                    if s not in tradable:
                        try:
                            a = trading.get_asset(s)
                            tradable[s] = bool(a.tradable and a.status.value == "active")
                        except Exception:
                            tradable[s] = False
                    if not tradable[s]:
                        bad[s] = time.time() + 3600
                        continue
                    try:
                        trading.submit_order(LimitOrderRequest(symbol=s, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY, limit_price=round(ask * 1.001, 2), extended_hours=True))
                        last_buy[s] = time.time()
                        cash -= qty * ask
                        peak[s] = ask
                        if dm >= WIDE_MOVE:
                            wide.add(s)
                        note("buy", s, qty, ask, "mover day %+.1f%% mom %+.2f%% %s" % (dm, mom * 100, sess))
                        log.info("BUY %s x%d @%.2f day %+.1f%% mom %+.2f%%", s, qty, ask, dm, mom * 100)
                    except Exception as e:
                        bad[s] = time.time() + 1800
                        log.warning("buy failed %s %s", s, e)
            log.info("eq=%.2f cash=%.2f sess=%s cands=%d quotes=%d pos=%s", eq, cash, sess, len(day_move), len(q), sorted(pos))
        except Exception as e:
            log.warning("loop error %s", e)
        signal.alarm(0)
        time.sleep(max(5, SAMPLE_SEC - (time.time() - t0)))


if __name__ == "__main__":
    main()
