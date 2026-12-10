import os
import signal
import csv
import time
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import CryptoBarsRequest, CryptoLatestQuoteRequest, MarketMoversRequest
from alpaca.data.enums import MarketType
from alpaca.data.timeframe import TimeFrame

CORE = ["BTC/USD", "ETH/USD", "SOL/USD", "DOGE/USD", "AVAX/USD", "LINK/USD", "LTC/USD", "BCH/USD", "DOT/USD", "UNI/USD"]
BANKROLL = 10000
ALLOC = 0.12
MAX_POS = 6
MIN_DAY_MOVE = 1.5
MOM5 = 0.004
MOM15 = 0.008
VOL_MULT = 1.5
MAX_SPREAD = 0.004
FLOOR = 0.007
TARGET = 0.03
TRAIL_START = 0.012
TRAIL_DROP = 0.005
BAG = -0.02
COOLDOWN_MIN = 15
SAMPLE_SEC = 60
LOG = "crypto_trades.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("crypto")

KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]
trading = TradingClient(KEY, SECRET, paper=True)
data = CryptoHistoricalDataClient()
screen = ScreenerClient(KEY, SECRET)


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


def norm(s):
    return s.replace("/", "")


def universe():
    syms = {s: 0.0 for s in CORE}
    try:
        mv = screen.get_market_movers(MarketMoversRequest(top=50, market_type=MarketType.CRYPTO))
        for g in mv.gainers:
            s = g.symbol if "/" in g.symbol else (g.symbol[:-3] + "/USD" if g.symbol.endswith("USD") else None)
            if s and s.endswith("/USD") and g.percent_change >= MIN_DAY_MOVE:
                syms[s] = g.percent_change
    except Exception as e:
        log.warning("movers failed %s", e)
    return syms


def bars(syms):
    start = datetime.now(timezone.utc) - timedelta(minutes=120)
    out = {}
    syms = list(syms)
    for i in range(0, len(syms), 25):
        try:
            df = data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=syms[i:i + 25], timeframe=TimeFrame.Minute, start=start)).df
        except Exception as e:
            log.warning("bars failed %s", e)
            continue
        for s, g in df.groupby(level=0):
            out[s] = g.droplevel(0)
    return out


def spreads(syms):
    out = {}
    try:
        r = data.get_crypto_latest_quote(CryptoLatestQuoteRequest(symbol_or_symbols=list(syms)))
        for s, q in r.items():
            if q.bid_price and q.ask_price and q.ask_price > 0:
                out[s] = (q.ask_price - q.bid_price) / q.ask_price
    except Exception as e:
        log.warning("quote failed %s", e)
    return out


def note(side, sym, usd, price, why):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "side", "symbol", "usd", "price", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), side, sym, round(usd, 2), round(price, 6), why])


def _hang(a, b):
    raise TimeoutError("hung call")


def main():
    signal.signal(signal.SIGALRM, _hang)
    peak = {}
    last_buy = {}
    bad = {}
    log.info("crypto movers started bankroll=%s profit-only exits", BANKROLL)
    while True:
        t0 = time.time()
        signal.alarm(55)
        try:
            acct = trading.get_account()
            eq = float(acct.equity)
            cash = float(acct.cash)
            pos = {p.symbol: p for p in trading.get_all_positions() if p.asset_class.value == "crypto"}
            for k, p in pos.items():
                avg = float(p.avg_entry_price)
                cur = float(p.current_price)
                peak[k] = max(peak.get(k, avg), cur)
                if cur < avg * (1 + FLOOR):
                    continue
                why = None
                if cur >= avg * (1 + TARGET):
                    why = "target"
                elif peak[k] >= avg * (1 + TRAIL_START) and cur <= peak[k] * (1 - TRAIL_DROP):
                    why = "trail"
                if why:
                    try:
                        trading.close_position(k)
                        note("sell", k, float(p.market_value), cur, "%s +%.2f%%" % (why, (cur / avg - 1) * 100))
                        log.info("SELL %s %s +%.2f%%", k, why, (cur / avg - 1) * 100)
                        peak.pop(k, None)
                    except Exception as e:
                        log.warning("sell failed %s %s", k, e)
            live = [k for k, p in pos.items() if float(p.unrealized_plpc) > BAG]
            slots = MAX_POS - len(live)
            uni = universe()
            scanned = 0
            if slots > 0 and len(pos) < MAX_POS + 4:
                bs = bars(uni)
                cands = []
                for s, dm in uni.items():
                    k = norm(s)
                    g = bs.get(s)
                    if k in pos or g is None or len(g) < 55:
                        continue
                    if k in bad and time.time() < bad[k]:
                        continue
                    if k in last_buy and time.time() - last_buy[k] < COOLDOWN_MIN * 60:
                        continue
                    scanned += 1
                    c = g["close"].to_numpy(float)
                    v = g["volume"].to_numpy(float)
                    if len(c) < 55:
                        continue
                    m5 = c[-1] / c[-6] - 1
                    m15 = c[-1] / c[-16] - 1
                    base = v[-33:-3].mean()
                    vr = v[-3:].mean() / base if base > 0 else 0.0
                    r = rsi(c[-40:], 7)
                    e20 = ema(c, 20)[-1]
                    e50 = ema(c, 50)[-1]
                    if c[-1] > e20 > e50 and c[-1] >= c[-21:-1].max() and m5 > MOM5 and m15 > MOM15 and vr >= VOL_MULT and 55 < r < 90:
                        cands.append((-(m15 + dm * 0.001) * vr, s, m15, vr, dm))
                cands.sort()
                if cands:
                    sp = spreads([x[1] for x in cands[:slots + 3]])
                    for _, s, m15, vr, dm in cands[:slots + 3]:
                        if slots <= 0:
                            break
                        if sp.get(s, 1.0) > MAX_SPREAD:
                            continue
                        usd = min(BANKROLL * ALLOC, cash * 0.95)
                        if usd < 20:
                            break
                        try:
                            trading.submit_order(MarketOrderRequest(symbol=s, notional=round(usd, 2), side=OrderSide.BUY, time_in_force=TimeInForce.GTC))
                            last_buy[norm(s)] = time.time()
                            cash -= usd
                            slots -= 1
                            note("buy", s, usd, 0.0, "mover day %+.1f%% m15 %+.2f%% vol x%.1f" % (dm, m15 * 100, vr))
                            log.info("BUY %s $%.0f day %+.1f%% m15 %+.2f%% vol x%.1f", s, usd, dm, m15 * 100, vr)
                        except Exception as e:
                            bad[norm(s)] = time.time() + 1800
                            log.warning("buy failed %s %s", s, e)
            log.info("eq=%.2f cash=%.2f universe=%d scanned=%d pos=%s", eq, cash, len(uni), scanned, sorted(pos))
        except Exception as e:
            log.warning("loop error %s", e)
        signal.alarm(0)
        time.sleep(max(5, SAMPLE_SEC - (time.time() - t0)))


if __name__ == "__main__":
    main()
