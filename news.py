import time
from datetime import datetime, timedelta, timezone

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest

_an = SentimentIntensityAnalyzer()
DAY_NS = 24 * 3600 * 10**9


def score(text):
    return _an.polarity_scores(text or "")["compound"]


def fetch(client, symbols, start, end=None, retries=4):
    for _ in range(retries):
        try:
            res = client.get_news(NewsRequest(symbols=",".join(symbols), start=start, end=end, sort="asc"))
            break
        except Exception:
            time.sleep(6)
    else:
        return {}
    want = set(symbols)
    out = {}
    seen = set()
    for a in res.data.get("news", []):
        s = score((a.headline or "") + ". " + (a.summary or ""))
        t = int(a.created_at.timestamp() * 1e9)
        for sym in a.symbols or []:
            if sym in want and (a.id, sym) not in seen:
                seen.add((a.id, sym))
                out.setdefault(sym, []).append((t, s))
    return out


def arrays(items):
    if not items:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    items = sorted(items)
    return np.array([x[0] for x in items], dtype=np.int64), np.array([x[1] for x in items])


def align(bar_ns, items):
    nt, ns = arrays(items)
    if len(nt) == 0:
        n = len(bar_ns)
        return np.zeros(n, dtype=np.int16), np.zeros(n, dtype=np.float32)
    lo = np.searchsorted(nt, bar_ns - DAY_NS, side="left")
    hi = np.searchsorted(nt, bar_ns, side="right")
    cnt = hi - lo
    cs = np.concatenate([[0.0], np.cumsum(ns)])
    sent = np.where(cnt > 0, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), 0.0)
    return cnt.astype(np.int16), sent.astype(np.float32)


def live(client, symbols, batch=50):
    start = datetime.now(timezone.utc) - timedelta(hours=24)
    out = {}
    for i in range(0, len(symbols), batch):
        for sym, items in fetch(client, symbols[i:i + batch], start).items():
            out[sym] = (len(items), float(np.mean([x[1] for x in items])))
    return out
