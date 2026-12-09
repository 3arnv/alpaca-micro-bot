import os
import csv
import math
import time
import logging
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetAssetsRequest
from alpaca.trading.enums import OrderSide, TimeInForce, AssetClass, AssetStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

import core

ALLOC_PCT = 0.20
MAX_POSITIONS = 3
TAKE_PCT = 0.004
STOP_PCT = 0.003
MAX_HOLD_MIN = 25
RSI_LEN = 3
RSI_BUY = 20
RSI_SELL = 70
EMA_FAST = 20
EMA_SLOW = 50
WARMUP_BARS = 30
MIN_PRICE = 5
COOLDOWN_MIN = 10
MAX_TRADES_DAY = 20
DAILY_LOSS_LIMIT = 0.02
FLATTEN_MIN_BEFORE_CLOSE = 10
MAX_BAR_AGE_SEC = 240
BATCH = 250
DRY_RUN = os.getenv("DRY_RUN", "0") == "1"
TRADE_LOG = "trades.csv"
NY = ZoneInfo("America/New_York")

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("micro")

KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]
trading = TradingClient(KEY, SECRET, paper=True)
data = StockHistoricalDataClient(KEY, SECRET)

entry_time = {}
last_exit = {}
state = {"day": None, "trades": 0, "halted": False}


def load_universe():
    if os.path.exists("universe.txt"):
        syms = [s.strip() for s in open("universe.txt") if s.strip()]
    else:
        t = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", storage_options={"User-Agent": "Mozilla/5.0"})[0]
        syms = t["Symbol"].tolist()
    assets = trading.get_all_assets(GetAssetsRequest(asset_class=AssetClass.US_EQUITY, status=AssetStatus.ACTIVE))
    ok = {a.symbol for a in assets if a.tradable and a.fractionable}
    syms = [s for s in syms if s in ok]
    log.info("universe %d symbols", len(syms))
    return syms


cache = {"day": None, "last": None, "bars": {}}


def _get(batch, start):
    for _ in range(3):
        try:
            return data.get_stock_bars(StockBarsRequest(symbol_or_symbols=batch, timeframe=TimeFrame.Minute, start=start, feed=DataFeed.IEX)).df
        except Exception as e:
            log.warning("fetch retry: %s", e)
            time.sleep(2)
    return None


def fetch_today(symbols):
    now = datetime.now(NY)
    open_ny = now.replace(hour=9, minute=30, second=0, microsecond=0)
    if cache["day"] != now.date():
        cache.update(day=now.date(), last=None, bars={})
    start = open_ny if cache["last"] is None else max(open_ny, cache["last"] - timedelta(minutes=3))
    batches = [symbols[i:i + BATCH] for i in range(0, len(symbols), BATCH)]
    with ThreadPoolExecutor(8) as ex:
        frames = [f for f in ex.map(lambda b: _get(b, start), batches) if f is not None and not f.empty]
    if frames:
        df = pd.concat(frames)
        for s, g in df.groupby(level=0):
            g = g.droplevel(0)
            old = cache["bars"].get(s)
            cache["bars"][s] = g if old is None else pd.concat([old, g]).loc[lambda x: ~x.index.duplicated(keep="last")].sort_index()
        cache["last"] = now
    return cache["bars"]


def analyze(df):
    if len(df) < WARMUP_BARS:
        return None
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    day = np.zeros(len(c), dtype=np.int32)
    return {
        "price": float(c[-1]),
        "vwap": float(core.vwap_day(h, l, c, v, day)[-1]),
        "ema_f": float(core.ema_day(c, day, EMA_FAST)[-1]),
        "ema_s": float(core.ema_day(c, day, EMA_SLOW)[-1]),
        "rsi": float(core.rsi_day(c, day, RSI_LEN)[-1]),
        "age": (datetime.now(timezone.utc) - df.index[-1].to_pydatetime()).total_seconds(),
    }


def want_buy(a):
    return a["price"] >= MIN_PRICE and a["price"] > a["vwap"] and a["ema_f"] > a["ema_s"] and a["rsi"] < RSI_BUY


def log_trade(side, sym, qty, price, note):
    new = not os.path.exists(TRADE_LOG)
    with open(TRADE_LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "side", "symbol", "qty", "price", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), side, sym, qty, round(price, 2), note])


def enter(sym, price, equity, cash):
    notional = round(min(equity * ALLOC_PCT, cash * 0.95), 2)
    if notional < 1:
        return False
    log.info("BUY %s $%.2f @~%.2f", sym, notional, price)
    if not DRY_RUN:
        trading.submit_order(MarketOrderRequest(symbol=sym, notional=notional, side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
    entry_time[sym] = datetime.now(timezone.utc)
    state["trades"] += 1
    log_trade("BUY", sym, notional, price, "entry")
    return True


def exit_pos(sym, price, qty, why):
    log.info("SELL %s %s (%s)", sym, qty, why)
    if not DRY_RUN:
        trading.close_position(sym)
    entry_time.pop(sym, None)
    last_exit[sym] = datetime.now(timezone.utc)
    log_trade("SELL", sym, qty, price, why)


def flatten_all(why):
    for p in trading.get_all_positions():
        exit_pos(p.symbol, float(p.current_price), p.qty, why)


def step(clock, universe):
    today = clock.timestamp.date()
    if state["day"] != today:
        state.update(day=today, trades=0, halted=False)
    acct = trading.get_account()
    equity = float(acct.equity)
    cash = float(acct.cash)
    day_pnl = (equity - float(acct.last_equity)) / float(acct.last_equity)
    mins_left = (clock.next_close - clock.timestamp).total_seconds() / 60
    positions = {p.symbol: p for p in trading.get_all_positions()}

    if mins_left <= FLATTEN_MIN_BEFORE_CLOSE:
        if positions:
            flatten_all("eod")
        return
    if day_pnl <= -DAILY_LOSS_LIMIT and not state["halted"]:
        state["halted"] = True
        flatten_all("daily_loss_limit")
        log.warning("daily loss limit hit %.2f%%, halted", day_pnl * 100)
        return

    bars = fetch_today(sorted(set(universe) | set(positions)))
    feats = {}
    for s, df in bars.items():
        a = analyze(df)
        if a and a["age"] <= MAX_BAR_AGE_SEC:
            feats[s] = a

    for sym, p in positions.items():
        a = feats.get(sym)
        pnl = float(p.unrealized_plpc)
        held = (datetime.now(timezone.utc) - entry_time.setdefault(sym, datetime.now(timezone.utc))).total_seconds() / 60
        price = float(p.current_price)
        if pnl >= TAKE_PCT:
            exit_pos(sym, price, p.qty, "take_profit")
        elif pnl <= -STOP_PCT:
            exit_pos(sym, price, p.qty, "stop")
        elif a and a["rsi"] > RSI_SELL:
            exit_pos(sym, price, p.qty, "rsi_exit")
        elif held >= MAX_HOLD_MIN:
            exit_pos(sym, price, p.qty, "time_stop")

    if not DRY_RUN:
        positions = {p.symbol: p for p in trading.get_all_positions()}
    if state["halted"] or state["trades"] >= MAX_TRADES_DAY:
        return
    ranked = sorted(((s, a) for s, a in feats.items() if want_buy(a)), key=lambda x: x[1]["rsi"])
    for sym, a in ranked:
        if len(positions) >= MAX_POSITIONS:
            break
        if sym in positions:
            continue
        le = last_exit.get(sym)
        if le and (datetime.now(timezone.utc) - le).total_seconds() < COOLDOWN_MIN * 60:
            continue
        if enter(sym, a["price"], equity, cash):
            positions[sym] = None
            cash -= equity * ALLOC_PCT
    log.info("eq=%.2f day=%.2f%% scanned=%d signals=%d pos=%s trades=%d", equity, day_pnl * 100, len(feats), len(ranked), list(positions), state["trades"])


def main():
    log.info("micro bot started dry_run=%s", DRY_RUN)
    universe = load_universe()
    while True:
        try:
            clock = trading.get_clock()
            if not clock.is_open:
                wait = min((clock.next_open - clock.timestamp).total_seconds(), 1800)
                log.info("closed, sleeping %ds", wait)
                time.sleep(max(wait, 30))
                continue
            step(clock, universe)
        except KeyboardInterrupt:
            log.info("stopped")
            break
        except Exception as e:
            log.error("loop error: %s", e)
        time.sleep(max(5, 60 - datetime.now().second + 3))


if __name__ == "__main__":
    main()
