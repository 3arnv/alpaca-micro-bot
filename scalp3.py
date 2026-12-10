import os
import json
import signal
import csv
import math
import time
import logging
from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest, GetAssetsRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus, AssetStatus, AssetClass
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import StockLatestQuoteRequest, StockBarsRequest, StockSnapshotRequest, MarketMoversRequest, MostActivesRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

BANKROLL = 20000
ALLOC = 0.04
ALLOC_W = 0.025
MAX_POS = 12
MAX_EXPOSURE = 0.70
MAX_GROUP = 2
MAX_STUCK = 3
STUCK_MIN = 30
STOP_DD = 0.01
MIN_PRICE = 1.0
MAX_PRICE = 700.0
WIDE_MOVE = 40.0
SPREAD_DAY = 0.0015
SPREAD_NIGHT = 0.0015
SPREAD_DAY_W = 0.006
SPREAD_NIGHT_W = 0.005
SAMPLE_SEC = 15
REFRESH_SEC = 60
BARS_SEC = 60
BAR_N = 120
MIN_BARS = 40
TP_MIN = 0.0015
TP_MAX = 0.0045
TP_W = 0.010
STALE_SEC = 1200
COOLDOWN_MIN = 3
LOG = "scalp3_trades.csv"
TOP_N = 300
SCAN_CHUNK = 1600
EXCHANGES = {"NYSE", "NASDAQ", "ARCA", "AMEX", "BATS"}
MIN_SCORE = 40000
STATE = "scalp3_state.json"
SYM_BLOCK_SEC = 14400
GRP_BLOCK_SEC = 3600
GRP_MIN = 3
GRP_FAIL = 0.6
RECENT_N = 20
MIN_DAY = 5.0
MAX_DAY = 3000.0
SPREAD_M = 0.004
TP_M_MIN = 0.006
TP_M_MAX = 0.02
EXCL = {"UVXY", "VXX", "SVXY", "VIXY", "UVIX", "SVIX", "SQQQ", "SPXU", "SOXS", "TZA", "SDOW", "SPXS", "TECS", "FAZ", "QID", "SDS", "GLL", "ZSL", "DUST", "JDST", "SH", "PSQ", "DOG", "SDOW", "SRTY", "SKF", "SCO", "KOLD", "REW", "DXD", "SPDN", "YANG", "BZQ", "EDZ", "SMDD", "SQQQ", "LABD", "WEBS", "SARK", "HDGE", "TWM", "MZZ", "EUM", "EFZ", "SSG", "SIJ", "SZK", "DDG", "ERY", "DRIP", "HIBS", "NVD", "TSLQ", "NVDQ", "AMDD", "SOXS"}
NOETF = ("ETF", "ETN", "FUND", "TRUST", "ULTRA", "PROSHARES", "DIREXION", "2X", "3X", "INVERSE", "LEVERAGED", "BEAR", "SHORT", "VOLATILITY")
MAX_CORR = 0.6
MAX_CLUSTER = 2
CORR_N = 60
ET = ZoneInfo("America/New_York")

GROUPS = {
    "idx": "SPY QQQ IWM DIA XLK XLF XLE XLV",
    "semi": "SMH NVDA AMD AVGO MU QCOM INTC MRVL ARM SMCI SOXL TQQQ",
    "tech": "AAPL MSFT AMZN GOOGL META NFLX ORCL CRM ADBE SHOP SNOW PANW CRWD UBER",
    "ev": "TSLA RIVN LCID NIO F GM",
    "crypto": "COIN MSTR RIOT MARA HOOD PLTR",
    "fin": "JPM BAC C WFC GS V MA PYPL SQ SOFI AFRM",
    "energy": "XOM CVX OXY",
    "travel": "CCL AAL UAL DAL BA DIS",
    "health": "PFE MRNA LLY UNH ABBV",
    "retail": "WMT TGT HD LOW COST NKE SBUX T VZ",
    "media": "RBLX U ROKU DKNG",
}
GROUP = {s: g for g, v in GROUPS.items() for s in v.split()}
UNIVERSE = sorted(GROUP)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("scalp3")

KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]
trading = TradingClient(KEY, SECRET, paper=True)
data = StockHistoricalDataClient(KEY, SECRET)
screen = ScreenerClient(KEY, SECRET)


def ema(c, n):
    return pd.Series(c).ewm(span=n, adjust=False).mean().to_numpy()


def rcorr(a, b):
    if a is None or b is None:
        return 0.0
    n = min(len(a), len(b), CORR_N)
    if n < 20:
        return 0.0
    x = np.diff(np.log(a[-n:]))
    y = np.diff(np.log(b[-n:]))
    if x.std() == 0 or y.std() == 0:
        return 0.0
    c = float(np.corrcoef(x, y)[0, 1])
    return c if c == c else 0.0


def grp(s):
    return GROUP.get(s, s)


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


def movers():
    out = {}
    try:
        mv = screen.get_market_movers(MarketMoversRequest(top=50))
        for g in mv.gainers:
            if ok_symbol(g.symbol) and MIN_PRICE <= g.price <= MAX_PRICE and g.percent_change > 0:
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


def all_symbols():
    out = []
    try:
        for a in trading.get_all_assets(GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)):
            ex = getattr(a.exchange, "value", a.exchange)
            if a.tradable and ok_symbol(a.symbol) and str(ex) in EXCHANGES and not any(k in str(getattr(a, "name", "") or "").upper() for k in NOETF):
                out.append(a.symbol)
    except Exception as e:
        log.warning("assets failed %s", e)
    return out


def scan_chunk(syms, scores, pc):
    for i in range(0, len(syms), 200):
        try:
            snaps = data.get_stock_snapshot(StockSnapshotRequest(symbol_or_symbols=syms[i:i + 200], feed=DataFeed.IEX))
        except Exception as e:
            log.warning("snapshot failed %s", e)
            continue
        for s, sn in snaps.items():
            try:
                b = sn.daily_bar
                qt = sn.latest_quote
                pb = sn.previous_daily_bar
                if b is None or qt is None or not (MIN_PRICE <= b.close <= MAX_PRICE):
                    scores.pop(s, None)
                    continue
                today = datetime.now(ET).date()
                stale = b.timestamp.astimezone(ET).date() < today
                ref = b.close if stale else (pb.close if pb is not None else None)
                sp = (qt.ask_price - qt.bid_price) / qt.ask_price if qt.ask_price and qt.ask_price >= qt.bid_price > 0 else 1.0
                sc = b.close * b.volume
                if ref and sp <= SPREAD_M and sc >= MIN_SCORE:
                    scores[s] = sc
                    pc[s] = float(ref)
                else:
                    scores.pop(s, None)
                    pc.pop(s, None)
            except Exception:
                continue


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
                sp = (q.ask_price - q.bid_price) / q.ask_price
                if sp <= limit:
                    out[s] = (float(q.bid_price), float(q.ask_price), sp)
    return out


def load_bars(syms):
    out = {}
    syms = list(syms)
    start = datetime.now(timezone.utc) - timedelta(hours=6)
    for i in range(0, len(syms), 100):
        try:
            r = data.get_stock_bars(StockBarsRequest(symbol_or_symbols=syms[i:i + 100], timeframe=TimeFrame.Minute, start=start, feed=DataFeed.IEX))
            df = r.df
            if df.empty:
                continue
            for s in df.index.get_level_values(0).unique():
                out[s] = df.loc[s]["close"].to_numpy(dtype=float)[-BAR_N:]
        except Exception as e:
            log.warning("bars failed %s", e)
    return out


def series(s, bars, hist, price):
    b = bars.get(s)
    if b is not None and len(b) >= MIN_BARS:
        return np.append(b, price), "bars"
    h = hist.get(s, [])
    if len(h) >= MIN_BARS:
        return np.array(h, dtype=float), "ticks"
    return None, None


def entry(c, spr, wide, k=1.0):
    big = wide
    r = np.diff(np.log(c[-31:]))
    sig = float(r.std())
    if sig <= 0:
        return None
    hi = c[-20:].max()
    dip = (hi - c[-1]) / hi
    ef, es = ema(c, 10), ema(c, 30)
    if not (c[-1] > es[-1] and ef[-1] > es[-1] and c[-1] / c[-30] > 1.0):
        return None
    if not (k * sig <= dip <= 4.0 * sig):
        return None
    if c[-1] <= c[-2] or c[-1] < c[-5:].min() * (1 + 0.5 * sig):
        return None
    if c[-1] >= hi * 0.999:
        return None
    if wide:
        if c[-1] / c[-min(60, len(c))] - 1 > 0.25 or c[-1] / c[-20] - 1 > 0.12:
            return None
        if c[-1] < c[-40:].max() * 0.95:
            return None
        tp = TP_W
    else:
        if c[-1] / c[-min(60, len(c))] - 1 > 0.10 or c[-1] / c[-20] - 1 > 0.05:
            return None
        if c[-1] < c[-40:].max() * 0.96:
            return None
        tp = min(TP_M_MAX, max(TP_M_MIN, 1.5 * sig * math.sqrt(15), 3 * spr + 0.001))
        if tp > 2.5 * sig * math.sqrt(20) or spr * 4 > tp:
            return None
    return sig, dip, tp


def bk(dm, px, sess):
    d = "5" if dm < 10 else "10" if dm < 20 else "20" if dm < 40 else "40"
    p = "a" if px < 3 else "b" if px < 10 else "c"
    return d + p + sess[0]


def lrn(bstat, key, win):
    if key is None:
        return
    st = bstat.setdefault(key, [0, 0, 0])
    st[0 if win else 1] += 1
    st[2] = time.time()
    log.info("learn %s w=%d f=%d", key, st[0], st[1])


def bgood(bstat, key):
    st = bstat.get(key)
    if not st:
        return False, 1.0
    if time.time() - st[2] > 3600:
        bstat[key] = [0, 0, 0]
        return False, 1.0
    n = st[0] + st[1]
    if n < 6:
        return False, 1.0
    f = st[1] / n
    if f >= 0.6:
        return True, 0.0
    if f <= 0.2:
        return False, 1.25
    return False, 1.0


def note(side, sym, qty, price, why, sig=0.0, dip=0.0, spr=0.0, sess="", dm=0.0):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "side", "symbol", "qty", "price", "note", "sig", "dip", "spread", "group", "sess", "daymove"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), side, sym, qty, round(price, 4), why, round(sig, 5), round(dip, 5), round(spr, 5), grp(sym), sess, round(dm, 1)])


def adapt(recent):
    if len(recent) < 8:
        return 1.0, 1.0
    f = sum(1 for x in recent if not x) / len(recent)
    if f > 0.5:
        return 1.4, 0.6
    if f > 0.35:
        return 1.15, 0.85
    if f < 0.2:
        return 0.8, 1.0
    return 1.0, 1.0


def save_state(g, sb, recent):
    try:
        with open(STATE, "w") as f:
            json.dump({"g": g, "sb": sb, "recent": list(recent)}, f)
    except Exception:
        pass


def _hang(a, b):
    raise TimeoutError("hung call")


def main():
    signal.signal(signal.SIGALRM, _hang)
    hist, bars = {}, {}
    day_move = {}
    born, tp_px, tp_want = {}, {}, {}
    wide = set()
    last_buy, bad, tradable = {}, {}, {}
    hwm = BANKROLL
    cand_at = bars_at = 0
    allsyms, scan_i, scores, pc = [], 0, {}, {}
    tp_base = {}
    scan_at = 0
    gstat, sblock, gblock = {}, {}, {}
    recent = deque(maxlen=RECENT_N)
    failed, meta = set(), {}
    bstat, bmeta = {}, {}
    peak, tcount = {}, {}
    log.info("scalp3 started seed=%d top_n=%d bankroll=%s", len(UNIVERSE), TOP_N, BANKROLL)
    while True:
        t0 = time.time()
        signal.alarm(55)
        try:
            sess = session(datetime.now(ET))
            if sess is None:
                log.info("weekend close, sleeping")
                signal.alarm(0)
                time.sleep(900)
                continue
            acct = trading.get_account()
            eq = float(acct.equity)
            cash = float(acct.cash)
            hwm = max(hwm, eq)
            halt = eq < hwm * (1 - STOP_DD)
            try:
                pdt = eq < 25000 and int(float(getattr(acct, "multiplier", 1) or 1)) > 1 and (bool(getattr(acct, "pattern_day_trader", False)) or int(getattr(acct, "daytrade_count", 0) or 0) >= 3)
            except Exception:
                pdt = False
            if pdt:
                log.warning("PDT limit reached, no new buys daytrades=%s", getattr(acct, "daytrade_count", "?"))
            if halt:
                log.warning("DRAWDOWN STOP eq=%.2f hwm=%.2f no new buys", eq, hwm)
            if not allsyms or scan_i >= len(allsyms):
                if not allsyms or time.time() - scan_at > 900:
                    allsyms = all_symbols()
                    scan_i = 0
                    scan_at = time.time()
            if allsyms and scan_i < len(allsyms):
                scan_chunk(allsyms[scan_i:scan_i + SCAN_CHUNK], scores, pc)
                scan_i += SCAN_CHUNK
            wide_u = [x for x in scores if x in pc and not (x in EXCL)]
            if time.time() - cand_at > REFRESH_SEC:
                day_move = movers()
                cand_at = time.time()
            pos = {p.symbol: p for p in trading.get_all_positions() if p.asset_class.value == "us_equity"}
            q_all = quotes(set(pos) | {"SPY"} | set(wide_u) | {x for x, v in day_move.items() if v >= MIN_DAY}, sess)
            live = {}
            for x, (bd, ak, _s) in q_all.items():
                if x in pc and pc[x] > 0:
                    live[x] = ((bd + ak) / 2 / pc[x] - 1) * 100
                elif x in day_move:
                    live[x] = day_move[x]
            gain = {x for x, v in live.items() if MIN_DAY <= v <= MAX_DAY}
            watch = gain | set(pos) | {"SPY"}
            q = {x: v for x, v in q_all.items() if x in watch}
            if time.time() - bars_at > BARS_SEC:
                bars = load_bars([s for s in q])
                bars_at = time.time()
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
                if o.side == OrderSide.SELL and o.symbol in tp_px and o.limit_price is not None and float(o.limit_price) > tp_want.get(o.symbol, tp_px[o.symbol]) * 1.0005:
                    try:
                        trading.cancel_order_by_id(o.id)
                    except Exception:
                        pass
                elif o.side == OrderSide.BUY and (datetime.now(timezone.utc) - o.submitted_at).total_seconds() > 60:
                    try:
                        trading.cancel_order_by_id(o.id)
                    except Exception:
                        pass
            open_syms = {o.symbol for o in orders}
            for s in [x for x in tp_base if x not in pos]:
                tp_base.pop(s, None)
            for s in [x for x in born if x not in pos]:
                if s not in failed and s in meta:
                    gstat.setdefault(meta[s], [0, 0])[0] += 1
                    lrn(bstat, bmeta.get(s), True)
                    recent.append(True)
                failed.discard(s)
                meta.pop(s, None)
                bmeta.pop(s, None)
                peak.pop(s, None)
                tcount.pop(s, None)
                born.pop(s, None)
                tp_px.pop(s, None)
                tp_want.pop(s, None)
            stuck = 0
            for s, p in pos.items():
                if s not in q:
                    continue
                avg = float(p.avg_entry_price)
                bid, _ak, sp = q[s]
                born.setdefault(s, time.time())
                age = time.time() - born[s]
                if bid < avg and age > STUCK_MIN * 60:
                    stuck += 1
                if age > STALE_SEC and s not in failed:
                    failed.add(s)
                    gg = meta.get(s, grp(s))
                    gstat.setdefault(gg, [0, 0])[1] += 1
                    recent.append(False)
                    lrn(bstat, bmeta.get(s), False)
                    sblock[s] = time.time() + SYM_BLOCK_SEC
                    w_, f_ = gstat[gg]
                    if w_ + f_ >= GRP_MIN and f_ / (w_ + f_) >= GRP_FAIL:
                        gblock[gg] = time.time() + GRP_BLOCK_SEC
                        log.info("group %s blocked 1h (%d win %d fail)", gg, w_, f_)
                    save_state(gstat, {k: v for k, v in sblock.items()}, recent)
                peak[s] = max(peak.get(s, avg), bid)
                pk = peak[s] / avg - 1
                trail = pk >= 0.004 and bid <= avg + 0.5 * (peak[s] - avg) and bid > avg * 1.0012
                tcount[s] = tcount.get(s, 0) + 1 if trail else 0
                if tcount[s] >= 2:
                    if s in open_syms:
                        for o in orders:
                            if o.symbol == s and o.side == OrderSide.SELL:
                                try:
                                    trading.cancel_order_by_id(o.id)
                                except Exception:
                                    pass
                        continue
                    tpx = math.ceil(max(bid * 0.9995, avg * 1.001) * 100) / 100
                    try:
                        trading.submit_order(LimitOrderRequest(symbol=s, qty=int(float(p.qty)), side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=tpx, extended_hours=True))
                        tp_px[s] = tpx
                        tp_want[s] = tpx
                        note("sell", s, p.qty, tpx, "trail peak +%.2f%%" % (pk * 100), sess=sess)
                        log.info("TRAIL SELL %s @%.2f peak +%.2f%%", s, tpx, pk * 100)
                    except Exception as e:
                        log.warning("trail sell failed %s %s", s, e)
                    continue
                isw = s in wide
                old = age > STALE_SEC
                if isw:
                    tpv = 0.004 if old else TP_W
                elif old:
                    tpv = max(2 * sp + 0.0005, 0.002)
                else:
                    tpv = tp_base.setdefault(s, min(TP_MAX, max(TP_MIN, 3 * sp + 0.0005)))
                px = math.ceil(max(bid, avg * (1 + tpv)) * 100) / 100
                tp_want[s] = px
                if s in open_syms:
                    continue
                try:
                    trading.submit_order(LimitOrderRequest(symbol=s, qty=int(float(p.qty)), side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=px, extended_hours=True))
                    tp_px[s] = px
                    note("sell", s, p.qty, px, "tp +%.2f%%" % ((px / avg - 1) * 100), sess=sess)
                    log.info("SELL %s @%.2f +%.2f%%", s, px, (px / avg - 1) * 100)
                except Exception as e:
                    log.warning("sell failed %s %s", s, e)
            exposure = sum(float(p.market_value) for p in pos.values())
            held = len(pos) + len([x for x in open_syms if x not in pos])
            slots = MAX_POS - held
            spy = np.array(hist.get("SPY", []), dtype=float)
            mkt_ok = len(spy) < 12 or spy[-1] / spy[-min(20, len(spy))] - 1 >= -0.0005
            et = datetime.now(ET)
            em = et.hour * 60 + et.minute
            quiet = et.weekday() < 5 and (570 <= em < 585 or 955 <= em < 960)
            if stuck >= MAX_STUCK:
                log.info("stuck=%d no new buys", stuck)
            k_dip, a_mult = adapt(recent)
            spy_wild = len(spy) >= 20 and (spy[-20:].max() / spy[-20:].min() - 1) > 0.006
            can = not spy_wild and slots > 0 and not halt and not pdt and mkt_ok and not quiet and stuck < MAX_STUCK and exposure < BANKROLL * MAX_EXPOSURE
            if can:
                gcount = {}
                for s in list(pos) + [x for x in open_syms if x not in pos]:
                    gcount[grp(s)] = gcount.get(grp(s), 0) + 1
                cands = []
                for s in q:
                    if s in pos or s in open_syms or s == "SPY" or s in EXCL:
                        continue
                    price = (q[s][0] + q[s][1]) / 2
                    if not (MIN_PRICE <= price <= MAX_PRICE):
                        continue
                    if (s in bad and time.time() < bad[s]) or time.time() < sblock.get(s, 0) or time.time() < gblock.get(grp(s), 0):
                        continue
                    if s in last_buy and time.time() - last_buy[s] < COOLDOWN_MIN * 60:
                        continue
                    g = grp(s)
                    if gcount.get(g, 0) >= (1 if g == "idx" else MAX_GROUP):
                        continue
                    c, src = series(s, bars, hist, price)
                    if c is None:
                        continue
                    dm = live.get(s, 0.0)
                    if dm < MIN_DAY:
                        continue
                    if bgood(bstat, bk(dm, price, sess))[0]:
                        continue
                    isw = dm >= WIDE_MOVE
                    spr = q[s][2]
                    if spr > SPREAD_M:
                        continue
                    e = entry(c, spr, isw, k_dip)
                    if e is None:
                        continue
                    sig, dip, tp = e
                    cands.append((-(tp / (sig * 4.47)), s, sig, dip, spr, dm, isw, tp))
                cands.sort()
                taken = list(pos) + [x for x in open_syms if x not in pos]
                for _, s, sig, dip, spr, dm, isw, tp in cands:
                    if slots <= 0 or exposure >= BANKROLL * MAX_EXPOSURE:
                        break
                    if sum(1 for x in taken if rcorr(bars.get(s), bars.get(x)) > MAX_CORR) >= MAX_CLUSTER - 1:
                        continue
                    g = grp(s)
                    if gcount.get(g, 0) >= (1 if g == "idx" else MAX_GROUP):
                        continue
                    ask = q[s][1]
                    qty = int(min(BANKROLL * (ALLOC_W if isw else ALLOC) * a_mult * bgood(bstat, bk(dm, ask, sess))[1], cash * 0.95) // ask)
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
                        trading.submit_order(LimitOrderRequest(symbol=s, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY, limit_price=math.ceil(ask * 1.0002 * 100) / 100, extended_hours=True))
                        last_buy[s] = time.time()
                        cash -= qty * ask
                        exposure += qty * ask
                        slots -= 1
                        gcount[g] = gcount.get(g, 0) + 1
                        meta[s] = g
                        bmeta[s] = bk(dm, ask, sess)
                        tp_base[s] = tp
                        taken.append(s)
                        if isw:
                            wide.add(s)
                        note("buy", s, qty, ask, "pullback", sig, dip, spr, sess, dm)
                        log.info("BUY %s x%d @%.2f dip %.2f%% sig %.3f%%", s, qty, ask, dip * 100, sig * 100)
                    except Exception as e:
                        bad[s] = time.time() + 1800
                        log.warning("buy failed %s %s", s, e)
            log.info("k=%.2f a=%.2f win=%d/%d eq=%.2f cash=%.2f sess=%s scanned=%d/%d liquid=%d q=%d bars=%d stuck=%d exp=%.0f pos=%s", k_dip, a_mult, sum(recent), len(recent), eq, cash, sess, min(scan_i, len(allsyms)), len(allsyms), len(scores), len(q), len(bars), stuck, exposure, sorted(pos))
        except Exception as e:
            log.warning("loop error %s", e)
        signal.alarm(0)
        time.sleep(max(5, SAMPLE_SEC - (time.time() - t0)))


if __name__ == "__main__":
    main()
