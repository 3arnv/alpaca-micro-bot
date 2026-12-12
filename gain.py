import os
import csv
import math
import time
import signal
import logging
import random
import uuid
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import StockLatestQuoteRequest, MarketMoversRequest
from alpaca.data.enums import DataFeed

BANKROLL = 20000
USE = 0.95
MAX_SPREAD = 0.03
ARM = 0.03
KEEP = 0.65
FLOOR = 0.002
CONFIRM = 2
SAMPLE = 5
BUY_WAIT = 45
SELL_WAIT = 20
LOG = "gain_trades.csv"
AUTO = os.environ.get("AUTO", "1") == "1"
AUTO_MIN = 40.0
MAX_SYMS = 10
REENTRY = 900
CUT_ON = 0.003
CUT_DD = 0.03
CUT_AGE = 90
FAST_DD = 0.08
FAST_AGE = 10
HOT = set()
MAX_POS = 5
POS_CAP = 0.12
HARD_DD = 0.06
DD_HALT = 0.005
HALT_SEC = 1800
LEARN_N = 5
LEARN_EVERY = 300
STALE_SEC = 360
MAX_DAY_LOSS = 0.015
EOD_SELL_MIN = 955
EOD_BUY_MIN = 945
MIN_PRICE = 0.50
CONSEC_LOSS_MAX = 3
CONSEC_LOSS_PAUSE = 600
OVN_MAX_SPREAD = 0.04
OVN_MAX_POS = 4
OVN_VOL_SCALE = 0.8
MAX_HOLD = 1800
SELL_SPREAD_MAX = 0.08
ET = ZoneInfo("America/New_York")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("gain")

SYMS = [s.strip().upper() for s in os.environ.get("SYMBOLS", "").replace(",", " ").split() if s.strip()]
KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]
trading = TradingClient(KEY, SECRET, paper=True)
data = StockHistoricalDataClient(KEY, SECRET)
screen = ScreenerClient(KEY, SECRET)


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


def rp(x, up=False):
    n = 2 if x >= 1 else 4
    f = 10 ** n
    return (math.ceil(x * f - 1e-9) if up else math.floor(x * f + 1e-9)) / f


def note(side, sym, qty, px, why):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "side", "symbol", "qty", "price", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), side, sym, qty, px, why])


def quote(sym, sess):
    feed = DataFeed.OVERNIGHT if sess == "overnight" else DataFeed.IEX
    try:
        q = data.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=sym, feed=feed))[sym]
    except Exception as e:
        log.warning("quote %s failed %s", sym, e)
        return None
    if q.bid_price and q.ask_price and q.ask_price >= q.bid_price > 0:
        return float(q.bid_price), float(q.ask_price)
    return None


def batch_quotes(syms, sess):
    if not syms:
        return {}
    feed = DataFeed.OVERNIGHT if sess == "overnight" else DataFeed.IEX
    out = {}
    try:
        qs = data.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=syms, feed=feed))
        for s, q in qs.items():
            if q.bid_price and q.ask_price and q.ask_price >= q.bid_price > 0:
                out[s] = (float(q.bid_price), float(q.ask_price))
    except Exception as e:
        log.warning("batch quote failed %s", e)
    return out


def autos(have):
    out = []
    try:
        mv = screen.get_market_movers(MarketMoversRequest(top=30))
        HOT.clear()
        for g in sorted(mv.gainers, key=lambda g: -g.percent_change):
            x = g.symbol
            if x.isalpha() and x.isupper() and len(x) <= 5 and g.price >= 1 and g.percent_change >= AUTO_MIN:
                HOT.add(x)
                if x not in have:
                    out.append((x, float(g.percent_change)))
    except Exception as e:
        log.warning("auto movers failed %s", e)
    return out


def tier(px):
    return "a" if px < 1.5 else "b" if px < 4 else "c" if px < 10 else "d"


def rising(h):
    if len(h) < 40:
        return False
    a = sum(h[-10:]) / 10
    b = sum(h[-20:-10]) / 10
    c = sum(h[-30:-20]) / 10
    if not (a >= b * 1.002 and b >= c * 0.999):
        return False
    if h[-1] < a * 0.998 or h[-1] < max(h) * 0.99:
        return False
    avg5 = sum(h[-5:]) / 5
    return h[-1] >= avg5 and h[-2] >= avg5 * 0.999


def code_of(s, ask, sess, pc):
    d = "u" if pc is None else "a" if pc < 70 else "b" if pc < 150 else "c"
    h = datetime.now(ET)
    m = h.hour * 60 + h.minute
    hb = "p" if 240 <= m < 570 else "o" if 570 <= m < 660 else "m" if m < 900 and m >= 660 else "c" if 900 <= m < 960 else "x"
    return d + sess[0] + hb + tier(ask)


def learn_hist():
    st = {}
    try:
        now_ts = time.time()
        od = trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=500, after=datetime.now(timezone.utc) - timedelta(days=30)))
        od = [o for o in od if float(o.filled_qty or 0) > 0 and o.filled_avg_price]
        od.sort(key=lambda o: o.filled_at or o.submitted_at)
        lots = {}
        for o in od:
            q = float(o.filled_qty)
            px = float(o.filled_avg_price)
            if o.side == OrderSide.BUY:
                cid = str(getattr(o, "client_order_id", "") or "")
                code = cid[2:6] if cid.startswith("g-") and len(cid) >= 6 else "u" + "x" + "x" + tier(px)
                lots.setdefault(o.symbol, []).append([q, px, code, o.filled_at])
            else:
                L = lots.get(o.symbol, [])
                while q > 0 and L:
                    t = min(q, L[0][0])
                    r = px / L[0][1] - 1
                    age_days = (now_ts - L[0][3].timestamp()) / 86400 if L[0][3] else 30
                    w = 2.0 if age_days < 1 else 1.5 if age_days < 3 else 1.0
                    for dim, val in zip("dshp", L[0][2]):
                        v = st.setdefault(dim + val, [0, 0, 0.0])
                        v[0] += w
                        v[1] += w if r > 0 else 0
                        v[2] += r * w
                    L[0][0] -= t
                    q -= t
                    if L[0][0] <= 1e-9:
                        L.pop(0)
    except Exception as e:
        log.warning("learn failed %s", e)
    return st


def judge(st, code):
    est, k = 0.0, 0
    for dim, val in zip("dshp", code):
        v = st.get(dim + val)
        if v and v[0] >= LEARN_N:
            est += v[2] / (v[0] + 2)
            k += 1
    if k == 0:
        return 0.5, 0.0
    est /= k
    if est < -0.01:
        return (0.25 if random.random() < 0.05 else 0.0), est
    if est > 0.01:
        return min(1.5, 1 + est * 20), est
    return 1.0, est


def fills():
    out = {}
    try:
        today = datetime.now(ET).date()
        od = trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=200))
        od = [o for o in od if float(o.filled_qty or 0) > 0 and o.filled_avg_price and o.filled_at and o.filled_at.astimezone(ET).date() == today]
        od.sort(key=lambda o: o.filled_at)
        lastbuy = {}
        for o in od:
            px = float(o.filled_avg_price)
            if o.side == OrderSide.BUY:
                lastbuy[o.symbol] = px
                out[o.symbol] = (o.filled_at.timestamp(), "buy", px, px)
            else:
                out[o.symbol] = (o.filled_at.timestamp(), "sell", px, lastbuy.get(o.symbol, px))
    except Exception as e:
        log.warning("fills failed %s", e)
    return out


def reentry_ok(lf, s):
    return s in HOT and bool(lf) and lf[1] == "sell" and lf[2] > lf[3] and time.time() - lf[0] >= REENTRY


def _hang(a, b):
    raise TimeoutError("hung call")


def main():
    signal.signal(signal.SIGALRM, _hang)
    loops = int(os.environ.get("LOOPS", "0"))
    n = 0
    peak, below, done, sold = {}, {}, set(), set()
    ok = {}
    auto_at = 0
    hist, first = {}, {}
    lf, lf_at = {}, 0
    dm = {}
    lst, learn_at = {}, 0
    losers_today = set()
    consec_losses = 0
    loss_pause_until = 0
    halved = set()
    eqhi, eqday, halt_until = 0.0, None, 0
    try:
        today = datetime.now(ET).date()
        for o in trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=200)):
            if float(o.filled_qty or 0) > 0 and o.submitted_at.astimezone(ET).date() == today:
                done.add(o.symbol)
    except Exception as e:
        log.warning("history failed %s", e)
    log.info("already traded today: %s", sorted(done))
    for s in SYMS:
        try:
            a = trading.get_asset(s)
            ok[s] = bool(a.tradable and a.status.value == "active")
        except Exception as e:
            ok[s] = False
            log.warning("asset %s %s", s, e)
        log.info("symbol %s tradable=%s", s, ok[s])
    live = [s for s in SYMS if ok[s]]
    try:
        for p in trading.get_all_positions():
            if "/" not in p.symbol and p.symbol not in live:
                live.append(p.symbol)
                ok[p.symbol] = True
                done.add(p.symbol)
                log.info("HELD adopt %s", p.symbol)
    except Exception as e:
        log.warning("adopt failed %s", e)
    log.info("gain started symbols=%s", live)
    while True:
        n += 1
        if loops and n > loops:
            break
        t0 = time.time()
        signal.alarm(50)
        try:
            sess = session(datetime.now(ET))
            if sess is None:
                log.info("weekend close, sleeping")
                signal.alarm(0)
                time.sleep(900)
                continue
            if AUTO and time.time() - auto_at > 60 and len(live) < MAX_SYMS:
                auto_at = time.time()
                for x, pcv in autos(set(live) | set(SYMS)):
                    dm[x] = pcv
                    if len(live) >= MAX_SYMS:
                        break
                    try:
                        a = trading.get_asset(x)
                        if a.tradable and a.status.value == "active":
                            live.append(x)
                            log.info("AUTO add %s", x)
                    except Exception:
                        pass
            if time.time() - lf_at > 60:
                lf_at = time.time()
                lf = fills()
                losers_today = {sym for sym, f in lf.items() if f[1] == "sell" and f[2] < f[3]}
                sells_today = sorted([(f[0], f[2] >= f[3]) for sym, f in lf.items() if f[1] == "sell"], key=lambda x: -x[0])
                cl = 0
                for _, won in sells_today:
                    if not won:
                        cl += 1
                    else:
                        break
                if cl >= CONSEC_LOSS_MAX and consec_losses < CONSEC_LOSS_MAX:
                    loss_pause_until = time.time() + CONSEC_LOSS_PAUSE
                    log.info("CONSEC LOSS PAUSE %d losses in a row, pausing buys %ds", cl, CONSEC_LOSS_PAUSE)
                consec_losses = cl
            if time.time() - learn_at > LEARN_EVERY:
                learn_at = time.time()
                lst = learn_hist()
                log.info("learn %s", " ".join("%s:%d/%d:%+.1f%%" % (k, v[1], v[0], v[2] / v[0] * 100) for k, v in sorted(lst.items())))
            acct = trading.get_account()
            eq = float(acct.equity)
            cash = float(acct.cash)
            try:
                dayr = eq / float(acct.last_equity) - 1
            except Exception:
                dayr = 0.0
            td = datetime.now(ET).date()
            if eqday != td:
                eqday, eqhi = td, eq
                hist.clear()
                halved.clear()
            eqhi = max(eqhi, eq)
            if eq < eqhi * (1 - DD_HALT) and time.time() > halt_until:
                halt_until = time.time() + HALT_SEC
                eqhi = eq
                log.info("DAY BRAKE eq=%.2f pause buys %ds", eq, HALT_SEC)
            _eod_now = datetime.now(ET)
            _eod_m = _eod_now.hour * 60 + _eod_now.minute
            eod_sell = _eod_now.weekday() < 5 and _eod_m >= EOD_SELL_MIN
            eod_no_buy = _eod_now.weekday() < 5 and _eod_m >= EOD_BUY_MIN
            day_loss_halt = dayr < -MAX_DAY_LOSS
            pos = {p.symbol: p for p in trading.get_all_positions()}
            orders = trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
            obuy = {o.symbol: o for o in orders if o.side == OrderSide.BUY}
            osell = {o.symbol: o for o in orders if o.side == OrderSide.SELL}
            for s, o in obuy.items():
                if (datetime.now(timezone.utc) - o.submitted_at).total_seconds() > BUY_WAIT:
                    try:
                        trading.cancel_order_by_id(o.id)
                    except Exception:
                        pass
            quotes = batch_quotes(live, sess)
            stat = []
            for s in live:
                q = quotes.get(s)
                if q is None:
                    q = quote(s, sess)
                if s in pos:
                    done.add(s)
                    p = pos[s]
                    qty = int(float(p.qty))
                    avg = float(p.avg_entry_price)
                    if q is None:
                        stat.append("%s no-quote" % s)
                        continue
                    bid, ask = q
                    first.setdefault(s, time.time())
                    peak[s] = max(peak.get(s, avg), bid)
                    gain = bid / avg - 1
                    pk = peak[s] / avg - 1
                    kp = 0.88 if pk >= 0.25 else 0.8 if pk >= 0.08 else KEEP if pk >= ARM else 0.55 if pk >= 0.02 else 0.4 if pk >= 0.01 else 0
                    if kp:
                        floor = max(avg * (1 + FLOOR), avg + kp * (peak[s] - avg))
                    elif pk >= FLOOR * 2:
                        floor = avg * (1 + FLOOR)
                    else:
                        floor = None
                    hit = floor is not None and bid <= floor and bid > avg * (1 + FLOOR / 2)
                    below[s] = below.get(s, 0) + 1 if hit else 0
                    stat.append("%s %+.1f%% pk %+.1f%% fl %s" % (s, gain * 100, pk * 100, "-" if floor is None else "%.4f" % floor))
                    age = time.time() - (lf[s][0] if s in lf and lf[s][1] == "buy" else first[s])
                    stale = abs(gain) < 0.008 and age >= STALE_SEC
                    too_long = age >= MAX_HOLD and gain < 0.01
                    cut = eod_sell or stale or too_long or ((not hit) and (gain <= -HARD_DD and age >= FAST_AGE or gain <= -0.03 and age >= 45 or gain <= -0.02 and age >= 120 or eq > BANKROLL * (1 + CUT_ON) and ((gain <= -CUT_DD and age >= CUT_AGE) or (gain <= -FAST_DD and age >= FAST_AGE))))
                    if s not in halved and gain >= 0.05 and qty >= 2 and not cut and s not in osell:
                        hq = qty // 2
                        hpx = rp(bid * 0.998, True)
                        try:
                            trading.submit_order(LimitOrderRequest(symbol=s, qty=hq, side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=hpx, extended_hours=True))
                            halved.add(s)
                            note("sell", s, hq, hpx, "PARTIAL +%.1f%%" % (gain * 100))
                            log.info("PARTIAL %s x%d @%s gain %+.2f%%", s, hq, hpx, gain * 100)
                        except Exception as e:
                            log.warning("partial sell failed %s %s", s, e)
                        continue
                    if below[s] >= (1 if pk >= 0.02 else CONFIRM) or cut:
                        if not eod_sell and ask > 0 and (ask - bid) / ask > SELL_SPREAD_MAX:
                            stat.append("%s sell-spread-wide" % s)
                            continue
                        px = rp(max(bid * 0.998, avg * (1 + FLOOR / 2)), True) if not cut else rp(bid * 0.997)
                        o = osell.get(s)
                        if o is not None and (datetime.now(timezone.utc) - o.submitted_at).total_seconds() < SELL_WAIT:
                            continue
                        if o is not None:
                            try:
                                trading.cancel_order_by_id(o.id)
                            except Exception:
                                pass
                            continue
                        try:
                            trading.submit_order(LimitOrderRequest(symbol=s, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=px, extended_hours=True))
                            if cut:
                                eq -= qty * (bid - px)
                            reason = "EOD" if eod_sell else "STALE" if stale else "MAX-HOLD" if too_long else "HARD-DD" if gain <= -HARD_DD else "TIER-3%" if gain <= -0.03 else "TIER-2%" if gain <= -0.02 else "GREEN-CUT" if eq > BANKROLL * (1 + CUT_ON) else "CUT"
                            note("sell", s, qty, px, ("%s " % reason if cut else "") + "peak %+.2f%% now %+.2f%%" % (pk * 100, gain * 100))
                            log.info("%s %s x%d @%s peak %+.2f%% now %+.2f%%", reason if cut else "SELL", s, qty, px, pk * 100, gain * 100)
                        except Exception as e:
                            log.warning("sell failed %s %s", s, e)
                elif s in done and not reentry_ok(lf.get(s), s):
                    if s not in sold:
                        sold.add(s)
                        halved.discard(s)
                        peak.pop(s, None)
                        first.pop(s, None)
                        below.pop(s, None)
                        log.info("CLOSED %s", s)
                    stat.append("%s closed" % s)
                else:
                    if q is None:
                        stat.append("%s waiting-no-quote" % s)
                        continue
                    bid, ask = q
                    h = hist.setdefault(s, [])
                    h.append((bid + ask) / 2)
                    del h[:-120]
                    _spread_lim = OVN_MAX_SPREAD if sess == "overnight" else MAX_SPREAD
                    if (ask - bid) / ask > _spread_lim:
                        stat.append("%s wide-spread" % s)
                        continue
                    if s in obuy:
                        stat.append("%s buy-pending" % s)
                        continue
                    if ask < MIN_PRICE:
                        stat.append("%s too-cheap" % s)
                        continue
                    if eod_no_buy:
                        stat.append("%s eod-no-buy" % s)
                        continue
                    if day_loss_halt:
                        stat.append("%s day-loss-halt" % s)
                        continue
                    if s in losers_today:
                        stat.append("%s blacklisted" % s)
                        continue
                    if time.time() < loss_pause_until:
                        stat.append("%s consec-loss-pause" % s)
                        continue
                    if time.time() < halt_until:
                        stat.append("%s day-brake" % s)
                        continue
                    _max_pos = OVN_MAX_POS if sess == "overnight" else MAX_POS
                    if len(pos) + len(obuy) >= _max_pos:
                        stat.append("%s max-pos" % s)
                        continue
                    _n = datetime.now(ET)
                    _m = _n.hour * 60 + _n.minute
                    if _n.weekday() < 5 and 565 <= _m < 600:
                        stat.append("%s open-wait" % s)
                        continue
                    if not rising(h):
                        stat.append("%s not-rising" % s)
                        continue
                    code = code_of(s, ask, sess, dm.get(s))
                    mult, est = judge(lst, code)
                    if mult <= 0:
                        stat.append("%s learn-blocked %s %+.1f%%" % (s, code, est * 100))
                        continue
                    gainer_pct = dm.get(s, 50)
                    vol_scale = 1.0 if gainer_pct < 60 else 0.7 if gainer_pct < 100 else 0.5 if gainer_pct < 200 else 0.3
                    if sess == "overnight":
                        vol_scale *= OVN_VOL_SCALE
                    qty = int(min(BANKROLL * USE / max(3, len(live)) * mult * vol_scale, eq * POS_CAP, cash * 0.98) // ask)
                    if qty < 1:
                        continue
                    px = rp(ask * 1.002, True)
                    try:
                        trading.submit_order(LimitOrderRequest(symbol=s, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY, limit_price=px, extended_hours=True, client_order_id="g-%s-%s" % (code, uuid.uuid4().hex[:10])))
                        cash -= qty * ask
                        note("buy", s, qty, px, "gainer %.0f%% code=%s est=%+.1f%%" % (dm.get(s, 0), code, est * 100))
                        log.info("BUY %s x%d @%s code=%s est=%+.2f%% mult=%.2f", s, qty, px, code, est * 100, mult)
                    except Exception as e:
                        log.warning("buy failed %s %s", s, e)
            log.info("eq=%.2f cash=%.2f sess=%s | %s", eq, cash, sess, " | ".join(stat))
        except Exception as e:
            log.warning("loop error %s", e)
        signal.alarm(0)
        time.sleep(max(1, SAMPLE - (time.time() - t0)) if not loops else 0)


if __name__ == "__main__":
    main()
