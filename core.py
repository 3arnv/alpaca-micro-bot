import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(f):
        return f


@njit
def ema_day(c, day, span):
    a = 2.0 / (span + 1.0)
    out = np.empty(len(c))
    for i in range(len(c)):
        if i == 0 or day[i] != day[i - 1]:
            out[i] = c[i]
        else:
            out[i] = a * c[i] + (1.0 - a) * out[i - 1]
    return out


@njit
def rsi_day(c, day, n):
    a = 1.0 / n
    up = np.zeros(len(c))
    dn = np.zeros(len(c))
    out = np.empty(len(c))
    for i in range(len(c)):
        if i > 0 and day[i] == day[i - 1]:
            diff = c[i] - c[i - 1]
            up[i] = a * max(diff, 0.0) + (1.0 - a) * up[i - 1]
            dn[i] = a * max(-diff, 0.0) + (1.0 - a) * dn[i - 1]
        d = dn[i] if dn[i] != 0.0 else 1e-9
        out[i] = 100.0 - 100.0 / (1.0 + up[i] / d)
    return out


@njit
def vwap_day(h, l, c, v, day):
    out = np.empty(len(c))
    pv = 0.0
    vv = 0.0
    for i in range(len(c)):
        if i == 0 or day[i] != day[i - 1]:
            pv = 0.0
            vv = 0.0
        pv += (h[i] + l[i] + c[i]) / 3.0 * v[i]
        vv += v[i]
        out[i] = pv / vv if vv > 0 else c[i]
    return out


@njit
def sim_symbol(o, h, l, c, vwap, mod, day, bar, flat, ef, es, rs, atrp, liq, ncnt, nsent,
               rsi_buy, rsi_sell, take_atr, stop_atr, max_hold, t_start, t_end, min_liq, news_mode, news_thr,
               day_lo, day_hi, warmup, flat_min, slip, min_price, out):
    n = len(c)
    cnt = 0
    free = -1
    for i in range(n):
        if i <= free:
            continue
        if day[i] < day_lo or day[i] >= day_hi:
            continue
        if not (c[i] >= min_price and c[i] > vwap[i] and ef[i] > es[i] and rs[i] < rsi_buy
                and bar[i] >= warmup - 1 and mod[i] >= t_start and mod[i] < t_end
                and mod[i] < flat_min - 5 and liq[i] >= min_liq):
            continue
        if news_mode == 1 and ncnt[i] > 0 and nsent[i] < -news_thr:
            continue
        if news_mode == 2 and not (ncnt[i] >= 1 and nsent[i] >= news_thr):
            continue
        if news_mode == 3 and ncnt[i] > 0:
            continue
        e = i + 1
        if e >= n or day[e] != day[i]:
            continue
        tp = min(max(take_atr * atrp[i], 0.0015), 0.02)
        sp = min(max(stop_atr * atrp[i], 0.0015), 0.015)
        entry = o[e] * (1.0 + slip)
        end = min(e + max_hold, flat[e])
        if end < e:
            continue
        sl = entry * (1.0 - sp)
        tk = entry * (1.0 + tp)
        px = c[end]
        k = end
        for j in range(e, end + 1):
            if l[j] <= sl:
                px = min(sl, o[j])
                k = j
                break
            if h[j] >= tk:
                px = tk
                k = j
                break
            if rs[j] > rsi_sell:
                px = c[j]
                k = j
                break
        if cnt < len(out):
            out[cnt] = px * (1.0 - slip) / entry - 1.0
            cnt += 1
        free = k
    return cnt


@njit
def atr_pct_day(h, l, c, day, n):
    a = 2.0 / (n + 1.0)
    out = np.empty(len(c))
    ema = 0.0
    for i in range(len(c)):
        if i == 0 or day[i] != day[i - 1]:
            tr = h[i] - l[i]
            ema = tr
        else:
            tr = max(h[i] - l[i], max(abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
            ema = a * tr + (1.0 - a) * ema
        out[i] = ema / c[i] if c[i] > 0 else 0.0
    return out


@njit
def liq_day(c, v, day, n):
    a = 2.0 / (n + 1.0)
    out = np.empty(len(c))
    ema = 0.0
    for i in range(len(c)):
        x = c[i] * v[i]
        if i == 0 or day[i] != day[i - 1]:
            ema = x
        else:
            ema = a * x + (1.0 - a) * ema
        out[i] = ema
    return out
