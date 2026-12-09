import os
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
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

SYMBOLS = ["BTC/USD", "ETH/USD", "SOL/USD", "LTC/USD", "AVAX/USD", "LINK/USD", "DOGE/USD", "BCH/USD", "DOT/USD", "UNI/USD"]
BANKROLL = 10000
ALLOC = 0.15
MAX_POS = 5
MIN_PROFIT = 0.009
RSI_LEN = 7
RSI_BUY = 25
COOLDOWN_MIN = 10
LOG = "crypto_trades.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("crypto")

KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]
trading = TradingClient(KEY, SECRET, paper=True)
data = CryptoHistoricalDataClient()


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


def bars():
    start = datetime.now(timezone.utc) - timedelta(hours=3)
    df = data.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=SYMBOLS, timeframe=TimeFrame.Minute, start=start)).df
    out = {}
    for s, g in df.groupby(level=0):
        out[s] = g.droplevel(0)
    return out


def note(side, sym, qty, price, why):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "side", "symbol", "qty", "price", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), side, sym, qty, round(price, 4), why])


def main():
    last_buy = {}
    log.info("crypto bot started bankroll=%s profit-only exits", BANKROLL)
    while True:
        t0 = time.time()
        try:
            acct = trading.get_account()
            eq = float(acct.equity)
            cash = float(acct.cash)
            b = bars()
            pos = {p.symbol.replace("/", ""): p for p in trading.get_all_positions() if "/" in p.symbol or p.symbol.endswith("USD")}
            feats = {}
            for s, g in b.items():
                if len(g) < 60:
                    continue
                c = g["close"].to_numpy(dtype=float)
                feats[s] = {"price": c[-1], "rsi": rsi(c[-60:], RSI_LEN), "ef": ema(c, 20)[-1], "es": ema(c, 50)[-1], "brk": c[-1] > c[-11:-1].max(), "mom": c[-1] / c[-6] - 1, "mom15": c[-1] / c[-16] - 1, "vol": (c[-60:].max() - c[-60:].min()) / c[-60:].min()}
            for key, p in list(pos.items()):
                pnl = float(p.unrealized_plpc)
                if pnl >= MIN_PROFIT:
                    try:
                        trading.close_position(key)
                        note("sell", key, p.qty, float(p.current_price), "profit %.2f%%" % (pnl * 100))
                        log.info("SELL %s profit %.2f%%", key, pnl * 100)
                    except Exception as e:
                        log.warning("sell failed %s %s", key, e)
            held = set(pos.keys())
            if len(held) < MAX_POS:
                cands = []
                for s, f in feats.items():
                    k = s.replace("/", "")
                    if k in held:
                        continue
                    if k in last_buy and (datetime.now(timezone.utc) - last_buy[k]).total_seconds() < COOLDOWN_MIN * 60:
                        continue
                    if f["price"] > f["es"] and f["ef"] > f["es"] and f["brk"] and f["mom"] > 0.003 and f["mom15"] > 0.006 and f["vol"] > 0.012 and 60 < f["rsi"] < 90:
                        cands.append((-f["mom15"], s, f["price"]))
                cands.sort()
                slots = MAX_POS - len(held)
                for r, s, px in cands[:slots]:
                    notional = round(min(BANKROLL * ALLOC, cash * 0.95), 2)
                    if notional < 20:
                        break
                    try:
                        trading.submit_order(MarketOrderRequest(symbol=s, notional=notional, side=OrderSide.BUY, time_in_force=TimeInForce.GTC))
                        last_buy[s.replace("/", "")] = datetime.now(timezone.utc)
                        cash -= notional
                        note("buy", s, notional, px, "mom %.3f" % -r)
                        log.info("BUY %s $%.2f mom=%.3f", s, notional, -r)
                    except Exception as e:
                        log.warning("buy failed %s %s", s, e)
            log.info("eq=%.2f cash=%.2f scanned=%d pos=%s", eq, cash, len(feats), sorted(held))
        except Exception as e:
            log.warning("loop error %s", e)
        time.sleep(max(5, 60 - (time.time() - t0)))


if __name__ == "__main__":
    main()
