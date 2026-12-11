import os
import sys
import csv
import math
import time
import signal
import logging
from datetime import datetime, timezone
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
MAX_SPREAD = 0.05
ARM = 0.03
KEEP = 0.65
FLOOR = 0.002
CONFIRM = 2
SAMPLE = 3
BUY_WAIT = 45
SELL_WAIT = 20
LOG = "gain_trades.csv"
AUTO = os.environ.get("AUTO", "1") == "1"
AUTO_MIN = 40.0
MAX_SYMS = 6
ET = ZoneInfo("America/New_York")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("gain")

SYMS = [s.strip().upper() for s in os.environ.get("SYMBOLS", "CNEY YSXT JUNS").replace(",", " ").split() if s.strip()]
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


def autos(have):
    out = []
    try:
        mv = screen.get_market_movers(MarketMoversRequest(top=30))
        for g in mv.gainers:
            x = g.symbol
            if x.isalpha() and x.isupper() and len(x) <= 5 and g.price >= 1 and g.percent_change >= AUTO_MIN and x not in have:
                out.append(x)
    except Exception as e:
        log.warning("auto movers failed %s", e)
    return out


def _hang(a, b):
    raise TimeoutError("hung call")


def main():
    signal.signal(signal.SIGALRM, _hang)
    loops = int(os.environ.get("LOOPS", "0"))
    n = 0
    peak, below, done, sold = {}, {}, set(), set()
    ok = {}
    auto_at = 0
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
    per = BANKROLL * USE / max(1, len(live))
    log.info("gain started symbols=%s per=%.0f", live, per)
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
                for x in autos(set(live) | set(SYMS) | done):
                    if len(live) >= MAX_SYMS:
                        break
                    try:
                        a = trading.get_asset(x)
                        if a.tradable and a.status.value == "active":
                            live.append(x)
                            log.info("AUTO add %s", x)
                    except Exception:
                        pass
            acct = trading.get_account()
            eq = float(acct.equity)
            cash = float(acct.cash)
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
            stat = []
            for s in live:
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
                    if below[s] >= (1 if pk >= 0.02 else CONFIRM):
                        px = rp(max(bid * 0.998, avg * (1 + FLOOR / 2)), True)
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
                            note("sell", s, qty, px, "peak %+.2f%% now %+.2f%%" % (pk * 100, gain * 100))
                            log.info("SELL %s x%d @%s peak %+.2f%% now %+.2f%%", s, qty, px, pk * 100, gain * 100)
                        except Exception as e:
                            log.warning("sell failed %s %s", s, e)
                elif s in done:
                    if s not in sold:
                        sold.add(s)
                        log.info("CLOSED %s", s)
                    stat.append("%s closed" % s)
                else:
                    if q is None:
                        stat.append("%s waiting-no-quote" % s)
                        continue
                    bid, ask = q
                    if (ask - bid) / ask > MAX_SPREAD:
                        stat.append("%s wide-spread" % s)
                        continue
                    if s in obuy:
                        stat.append("%s buy-pending" % s)
                        continue
                    qty = int(min(BANKROLL * USE / max(3, len(live)), cash * 0.98) // ask)
                    if qty < 1:
                        continue
                    px = rp(ask * 1.004, True)
                    try:
                        trading.submit_order(LimitOrderRequest(symbol=s, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY, limit_price=px, extended_hours=True))
                        cash -= qty * ask
                        note("buy", s, qty, px, "gainer")
                        log.info("BUY %s x%d @%s", s, qty, px)
                    except Exception as e:
                        log.warning("buy failed %s %s", s, e)
            log.info("eq=%.2f cash=%.2f sess=%s | %s", eq, cash, sess, " | ".join(stat))
        except Exception as e:
            log.warning("loop error %s", e)
        signal.alarm(0)
        time.sleep(max(1, SAMPLE - (time.time() - t0)) if not loops else 0)


if __name__ == "__main__":
    main()
