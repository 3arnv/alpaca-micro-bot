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
ALLOC = 0.20
MAX_POS = 3
TAKE = 0.012
STOP = 0.008
RSI_LEN = 3
RSI_BUY = 20
RSI_SELL = 70
MAX_HOLD_MIN = 45
COOLDOWN_MIN = 15
MAX_DRAWDOWN = 0.05
LOG = "crypto_trades.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("crypto")

KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]
trading = TradingClient(KEY, SECRET, paper=True)
data = CryptoHistoricalDataClient()
entry = {}
last_exit = {}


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
    start_eq = float(trading.get_account().equity)
    log.info("crypto bot started equity=%.2f bankroll=%s", start_eq, BANKROLL)
    while True:
        try:
            eq = float(trading.get_account().equity)
            if eq < start_eq - BANKROLL * MAX_DRAWDOWN:
                for p in trading.get_all_positions():
                    trading.close_position(p.symbol)
                log.warning("drawdown limit hit, stopped")
                return
            b = bars()
            pos = {p.symbol.replace("/", ""): p for p in trading.get_all_positions() if "/" in p.symbol or p.symbol.endswith("USD")}
            feats = {}
            for s, g in b.items():
                if len(g) < 60:
                    continue
                c = g["close"].to_numpy(dtype=float)
                feats[s] = {"price": c[-1], "rsi": rsi(c[-60:], RSI_LEN), "ef": ema(c, 20)[-1], "es": ema(c, 50)[-1]}
            for key, p in list(pos.items()):
                sym = key[:-3] + "/USD"
                f = feats.get(sym)
                pnl = float(p.unrealized_plpc)
                held = (datetime.now(timezone.utc) - entry.setdefault(key, datetime.now(timezone.utc))).total_seconds() / 60
                why = None
                if pnl >= TAKE:
                    why = "take_profit"
                elif pnl <= -STOP:
                    why = "stop"
                elif f and f["rsi"] > RSI_SELL:
                    why = "rsi_exit"
                elif held >= MAX_HOLD_MIN:
                    why = "time_stop"
                if why:
                    trading.close_position(p.symbol)
                    entry.pop(key, None)
                    last_exit[key] = datetime.now(timezone.utc)
                    note("SELL", sym, p.qty, float(p.current_price), why)
                    log.info("SELL %s %s", sym, why)
                    pos.pop(key)
            cash = float(trading.get_account().cash)
            ranked = sorted([(s, f) for s, f in feats.items() if f["price"] > f["es"] and f["ef"] > f["es"] and f["rsi"] < RSI_BUY], key=lambda x: x[1]["rsi"])
            for sym, f in ranked:
                key = sym.replace("/", "")
                if len(pos) >= MAX_POS:
                    break
                if key in pos:
                    continue
                le = last_exit.get(key)
                if le and (datetime.now(timezone.utc) - le).total_seconds() < COOLDOWN_MIN * 60:
                    continue
                notional = round(min(BANKROLL * ALLOC, cash * 0.95), 2)
                if notional < 10:
                    break
                trading.submit_order(MarketOrderRequest(symbol=sym, notional=notional, side=OrderSide.BUY, time_in_force=TimeInForce.GTC))
                entry[key] = datetime.now(timezone.utc)
                pos[key] = None
                cash -= notional
                note("BUY", sym, notional, f["price"], "entry")
                log.info("BUY %s $%.2f rsi=%.1f", sym, notional, f["rsi"])
            log.info("eq=%.2f scanned=%d signals=%d pos=%s", eq, len(feats), len(ranked), list(pos))
        except Exception as e:
            log.error("loop error: %s", e)
        time.sleep(max(5, 60 - datetime.now().second + 2))


if __name__ == "__main__":
    main()
