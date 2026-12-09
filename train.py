import os
import re
import gc
import time
import pickle
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

import engine
import news as nw
from alpaca.data.historical.news import NewsClient

load_dotenv()
MONTHS = int(os.getenv("MONTHS", "12"))
TRIALS = int(os.getenv("TRIALS", "6000"))
REFINE = int(os.getenv("REFINE", "150"))
BATCH = 15
KEY = os.environ["ALPACA_API_KEY"]
SECRET = os.environ["ALPACA_SECRET_KEY"]

tc = TradingClient(KEY, SECRET, paper=True)
client = StockHistoricalDataClient(KEY, SECRET)
nclient = NewsClient(KEY, SECRET)

if os.path.exists("universe.txt"):
    raw = [s.strip() for s in open("universe.txt") if s.strip()]
else:
    t = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", storage_options={"User-Agent": "Mozilla/5.0"})[0]
    raw = t["Symbol"].tolist()
ok = {a.symbol for a in tc.get_all_assets(GetAssetsRequest(asset_class=AssetClass.US_EQUITY, status=AssetStatus.ACTIVE)) if a.tradable and a.fractionable}
UNIVERSE = sorted(s for s in raw if s in ok)
open("universe.txt", "w").write("\n".join(UNIVERSE))
print(len(UNIVERSE), "symbols")

end = datetime.now(timezone.utc) - timedelta(minutes=20)
start = end - timedelta(days=30 * MONTHS)
os.makedirs("cache", exist_ok=True)


def grab(i):
    b = UNIVERSE[i:i + BATCH]
    f = f"cache/{i}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    for _ in range(6):
        try:
            df = client.get_stock_bars(StockBarsRequest(symbol_or_symbols=b, timeframe=TimeFrame.Minute, start=start, end=end, feed=DataFeed.IEX)).df
            items = nw.fetch(nclient, b, start - timedelta(days=1), end)
            pickle.dump((df, items), open(f, "wb"))
            return df, items
        except Exception:
            time.sleep(8)
    return None


S = {}
idxs = list(range(0, len(UNIVERSE), BATCH))
with ThreadPoolExecutor(2) as ex:
    for res in tqdm(ex.map(grab, idxs), total=len(idxs), desc="download"):
        if res is None:
            continue
        df, items = res
        if df is None or df.empty:
            continue
        for s, g in df.groupby(level=0):
            p = engine.prep(g.droplevel(0), items.get(s))
            if p is not None:
                S[s] = p
        del df
        gc.collect()
print(len(S), "symbols ready")

results = engine.search(S, trials=TRIALS, refine=REFINE, top_k=12, min_trades=150, search_syms=200)
for r in results[:5]:
    print(r["params"])
    for k in ("train", "val_same", "val_new", "stress"):
        print(" ", k, {a: round(b, 4) for a, b in r[k].items()})

good = [r for r in results if r["train"]["mean"] > 0 and r["val_same"]["mean"] > 0 and r["val_new"]["mean"] > 0 and r["val_new"]["n"] >= 50]
if not good:
    print("NO EDGE FOUND: nothing profitable on train, unseen days, and unseen symbols. Do not go live.")
else:
    b = good[0]["params"]
    print("USING", b)
    m = {"TAKE_ATR": b["take_atr"], "STOP_ATR": b["stop_atr"], "MAX_HOLD_MIN": b["max_hold"], "RSI_LEN": b["rsi_len"],
         "RSI_BUY": b["rsi_buy"], "RSI_SELL": b["rsi_sell"], "EMA_FAST": b["ema_f"], "EMA_SLOW": b["ema_s"],
         "T_START": b["t_start"], "T_END": b["t_end"], "MIN_LIQ": b["min_liq"],
         "NEWS_MODE": b["news_mode"], "NEWS_THR": b["news_thr"]}
    src = open("micro.py").read()
    for k, v in m.items():
        src = re.sub(rf"^{k} = .*$", f"{k} = {v}", src, flags=re.M)
    open("micro.py", "w").write(src)
    print("micro.py updated")
