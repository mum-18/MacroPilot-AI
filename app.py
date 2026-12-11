"""
FX & GOLD SIGNAL TERMINAL
=========================
Live trend / bias / BUY-SELL signals with Stop-Loss and Take-Profit for XAUUSD and
the 28 major + cross currency pairs, built from BOTH technical and fundamental analysis.

Run:   pip install -r requirements.txt
       streamlit run app.py

Data (all free, no API key needed):
  * Prices ........ Yahoo Finance via yfinance (1m / 15m / 1h / 4h / 1D). Delayed-to-near-live.
  * Macro ......... DXY, US 10Y yield, VIX, S&P 500, oil, copper (intermarket drivers).
  * News .......... RSS (FXStreet, Yahoo, CNBC, MarketWatch, Federal Reserve) + keyword sentiment.
  * Calendar ...... Forex Factory public weekly JSON (event risk / blackout, surprise if "actual" exists).

IMPORTANT: this is a rules-based decision-support tool. It does not predict the future and no
win-probability is claimed. Check spread/slippage on your broker chart before trading.
"""
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

st.set_page_config(page_title="FX & Gold Signal Terminal", page_icon="📈", layout="wide")

UA = "Mozilla/5.0 (compatible; FXSignalTerminal/1.0)"
CCYS = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"]
ALL_PAIRS = [
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDJPY", "USDCHF", "USDCAD",
    "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURNZD", "EURCAD",
    "GBPJPY", "GBPCHF", "GBPAUD", "GBPNZD", "GBPCAD",
    "AUDJPY", "AUDNZD", "AUDCAD", "AUDCHF", "NZDJPY", "NZDCAD", "NZDCHF",
    "CADJPY", "CADCHF", "CHFJPY",
]
MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD"]

INSTR = {"XAUUSD": dict(tickers=["XAUUSD=X", "GC=F"], base="XAU", quote="USD")}
for _p in ALL_PAIRS:
    INSTR[_p] = dict(tickers=[_p + "=X"], base=_p[:3], quote=_p[3:])

MACRO = {"DXY": "DX-Y.NYB", "US10Y": "^TNX", "VIX": "^VIX", "SPX": "^GSPC", "OIL": "CL=F", "COPPER": "HG=F"}

# trade timeframe, and how much each timeframe counts in the technical verdict
STYLES = {
    "Scalp (15m)": ("15m", {"15m": .40, "1h": .35, "4h": .15, "1D": .10}),
    "Intraday (1h)": ("1h", {"15m": .15, "1h": .35, "4h": .30, "1D": .20}),
    "Swing (4h)": ("4h", {"15m": .05, "1h": .20, "4h": .40, "1D": .35}),
    "Position (1D)": ("1D", {"15m": .00, "1h": .10, "4h": .30, "1D": .60}),
}
TP_R = (1.5, 2.5, 4.0)
TFS = ("15m", "1h", "4h", "1D")


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


# =============================================================================== thread-safe TTL cache
@st.cache_resource
def _store():
    return {}, threading.Lock()


STORE, LOCK = _store()


def cached(key, ttl, fn):
    now = time.time()
    with LOCK:
        hit = STORE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    with LOCK:
        STORE[key] = (now, val)
        if len(STORE) > 600:
            for k in [k for k, (t, _) in STORE.items() if now - t > 3600]:
                STORE.pop(k, None)
    return val


# =============================================================================== market data
def _history(ticker, interval, period):
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close"]].dropna()
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return df[~df.index.duplicated(keep="last")]


def fetch(ticker, interval, period, ttl=45):
    return cached(("h", ticker, interval, period), ttl, lambda: _history(ticker, interval, period))


def to_4h(h):
    if h.empty:
        return h
    return h.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()


def live_price(ticker):
    """Newest 1-minute close. Returns (price, bar_time_utc) or None."""
    m = fetch(ticker, "1m", "1d", ttl=15)
    if m.empty:
        return None
    return float(m["Close"].iloc[-1]), m.index[-1].to_pydatetime()


def quote_to_usd(quote):
    """USD value of one unit of the quote currency (for position sizing)."""
    if quote == "USD":
        return 1.0
    if quote in ("JPY", "CHF", "CAD"):
        d = fetch(f"USD{quote}=X", "1d", "5d", ttl=300)
        return 1.0 / float(d["Close"].iloc[-1]) if not d.empty else None
    d = fetch(f"{quote}USD=X", "1d", "5d", ttl=300)
    return float(d["Close"].iloc[-1]) if not d.empty else None


# =============================================================================== indicators
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    c = df["Close"]
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - c.shift()).abs(), (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up, dn = df["High"].diff(), -df["Low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n).replace(0, np.nan)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pdi, mdi, dx.ewm(alpha=1 / n, adjust=False).mean()


def indicators(df):
    d = df.copy()
    c = d["Close"]
    d["ema20"], d["ema50"], d["ema200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    d["rsi"] = rsi(c)
    d["atr"] = atr(d)
    d["macd"] = ema(c, 12) - ema(c, 26)
    d["macds"] = ema(d["macd"], 9)
    d["macdh"] = d["macd"] - d["macds"]
    d["pdi"], d["mdi"], d["adx"] = adx(d)
    ll, hh = d["Low"].rolling(14).min(), d["High"].rolling(14).max()
    d["k"] = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["bbu"], d["bbl"] = mid + 2 * sd, mid - 2 * sd
    return d


def score_frame(d):
    """Technical score -100 (max bearish) .. +100 (max bullish) for every bar."""
    c = d["Close"]
    stack = ((d["ema20"] > d["ema50"]).astype(float) * 2 - 1 + (d["ema50"] > d["ema200"]).astype(float) * 2 - 1) / 2
    pos = (np.sign(c - d["ema20"]) + np.sign(c - d["ema50"]) + np.sign(c - d["ema200"])) / 3
    trend = 0.5 * stack + 0.5 * pos                                           # 35  trend structure
    macd_c = 0.6 * np.sign(d["macdh"]) + 0.4 * np.sign(d["macd"])             # 15  MACD
    di = np.sign(d["pdi"] - d["mdi"]) * ((d["adx"] - 15) / 20).clip(0, 1)     # 15  DI+/DI- scaled by ADX
    r = ((d["rsi"] - 50) / 20).clip(-1, 1).where((d["rsi"] < 78) & (d["rsi"] > 22), 0.0)   # 10  RSI (extremes = exhaustion -> 0)
    s = ((d["k"] - 50) / 50).clip(-1, 1).where((d["k"] < 95) & (d["k"] > 5), 0.0)          # 5   Stochastic
    pb = (c - d["bbl"]) / (d["bbu"] - d["bbl"]).replace(0, np.nan)
    bb = ((pb - 0.5) * 2).clip(-1, 1)                                         # 5   Bollinger %B
    mom = ((c - c.shift(10)) / (d["atr"].replace(0, np.nan) * 3)).clip(-1, 1)  # 15  10-bar momentum in ATRs
    return (35 * trend + 15 * macd_c + 15 * di + 10 * r + 5 * s + 5 * bb + 15 * mom).fillna(0.0)


def trend_label(r):
    bull, bear, strong = r["ema20"] > r["ema50"] > r["ema200"], r["ema20"] < r["ema50"] < r["ema200"], r["adx"] >= 25
    if bull and r["Close"] > r["ema50"]:
        return "Strong uptrend" if strong else "Uptrend"
    if bear and r["Close"] < r["ema50"]:
        return "Strong downtrend" if strong else "Downtrend"
    if r["Close"] > r["ema50"] and r["ema20"] > r["ema50"]:
        return "Weak uptrend / recovery"
    if r["Close"] < r["ema50"] and r["ema20"] < r["ema50"]:
        return "Weak downtrend / pullback"
    return "Range / no clear trend"


def bias_label(x):
    return ("Strong bullish" if x >= 50 else "Bullish" if x >= 20 else "Strong bearish" if x <= -50
            else "Bearish" if x <= -20 else "Neutral")


def swing_levels(d, w=5, lookback=300):
    x = d.tail(lookback)
    ph = x["High"][x["High"] == x["High"].rolling(2 * w + 1, center=True).max()]
    pl = x["Low"][x["Low"] == x["Low"].rolling(2 * w + 1, center=True).min()]
    return pl.values, ph.values


# =============================================================================== fundamentals: macro
def get_macro():
    def one(item):
        k, t = item
        d = fetch(t, "1d", "3mo", ttl=120)
        if len(d) < 7:
            return k, None
        c = d["Close"].astype(float)
        if k == "US10Y" and c.iloc[-1] > 20:   # older Yahoo scale (yield x10)
            c = c / 10
        last = float(c.iloc[-1])
        return k, {"last": last, "chg1": (last / float(c.iloc[-2]) - 1) * 100, "chg5": (last / float(c.iloc[-6]) - 1) * 100,
                   "bp1": (last - float(c.iloc[-2])) * 100, "bp5": (last - float(c.iloc[-6])) * 100}
    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(ex.map(one, MACRO.items()))


def currency_macro(m):
    """Heuristic intermarket model -> each currency's macro tailwind (-1..+1)."""
    def g(k, f):
        v = m.get(k)
        return v[f] if v else 0.0
    dxy = clip(g("DXY", "chg5") / 1.0)
    yld = clip(g("US10Y", "bp5") / 15.0)
    risk = 0.5 * clip(g("SPX", "chg5") / 2.0) + 0.5 * clip(-g("VIX", "chg5") / 20.0)   # +1 = risk-on
    oil, cu = clip(g("OIL", "chg5") / 6.0), clip(g("COPPER", "chg5") / 4.0)
    cs = {
        "USD": 0.5 * dxy + 0.3 * yld - 0.2 * risk,
        "EUR": -0.3 * dxy + 0.1 * risk,
        "GBP": -0.3 * dxy + 0.15 * risk,
        "JPY": -0.5 * yld - 0.4 * risk,
        "CHF": -0.5 * risk - 0.2 * dxy,
        "AUD": 0.5 * risk + 0.3 * cu - 0.2 * dxy,
        "NZD": 0.5 * risk + 0.2 * cu - 0.2 * dxy,
        "CAD": 0.3 * risk + 0.4 * oil - 0.2 * dxy,
        "XAU": -0.45 * dxy - 0.35 * yld - 0.2 * risk,   # gold: dollar, real-yield proxy, safe haven
    }
    return {k: clip(v) for k, v in cs.items()}, {"dxy": dxy, "yld": yld, "risk": risk}


# =============================================================================== fundamentals: news
FEEDS = {
    "FXStreet": "https://www.fxstreet.com/rss/news",
    "Yahoo Gold": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US",
    "Yahoo FX": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=EURUSD=X&region=US&lang=en-US",
    "CNBC Economy": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
}
_F = re.IGNORECASE
TAGS = {
    "USD": re.compile(r"\b(fed|fomc|powell|dollar|greenback|treasur(?:y|ies)|nonfarm|payrolls?|u\.s\. (?:economy|inflation|jobs)|us (?:cpi|jobs|economy|inflation))\b", _F),
    "EUR": re.compile(r"\b(ecb|euro|eurozone|euro zone|lagarde|bund|germany|german)\b", _F),
    "GBP": re.compile(r"\b(boe|bank of england|sterling|gbp|bailey|gilts?|uk)\b", _F),
    "JPY": re.compile(r"\b(boj|yen|ueda|japan|japanese|jgb)\b", _F),
    "CHF": re.compile(r"\b(snb|swiss|franc|switzerland)\b", _F),
    "AUD": re.compile(r"\b(rba|aussie|australia|australian|aud)\b", _F),
    "NZD": re.compile(r"\b(rbnz|kiwi|new zealand|nzd)\b", _F),
    "CAD": re.compile(r"\b(boc|loonie|canada|canadian|cad|bank of canada)\b", _F),
    "XAU": re.compile(r"\b(gold|bullion|xau|xauusd)\b", _F),
}
PX_UP = re.compile(r"\b(surges?|soars?|rall(?:y|ies)|jumps?|climbs?|gains?|rises?|rising|rebounds?|higher|record high|boost|bid)\b", _F)
PX_DN = re.compile(r"\b(falls?|falling|slumps?|drops?|plunges?|declines?|slides?|tumbles?|lower|sinks?|retreats?|losses|pressure)\b", _F)
POL_UP = re.compile(r"\b(hikes?|hawkish|tightening|hot inflation|sticky|resilient|beats?|stronger|accelerat\w+)\b", _F)
POL_DN = re.compile(r"\b(cuts?|dovish|easing|weaker|misses|missed|slowdown|recession|contraction)\b", _F)


def _pull(name, url):
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=8)
        r.raise_for_status()
        feed = feedparser.parse(r.content)
    except Exception as exc:
        return name, [], f"{name}: {type(exc).__name__}"
    out = []
    for e in feed.entries[:40]:
        ts = None
        for k in ("published_parsed", "updated_parsed"):
            if getattr(e, k, None):
                ts = datetime(*getattr(e, k)[:6], tzinfo=timezone.utc)
                break
        title = re.sub(r"\s+", " ", e.get("title", "")).strip()
        if title and ts:
            out.append({"src": name, "title": title, "link": e.get("link", ""), "ts": ts,
                        "text": title + " " + re.sub(r"<[^>]+>", "", e.get("summary", ""))[:300]})
    return name, out, None


def get_news():
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(lambda kv: _pull(*kv), FEEDS.items()))
    now, seen, items, errs = datetime.now(timezone.utc), set(), [], []
    for _, its, err in res:
        if err:
            errs.append(err)
        for it in its:
            key = re.sub(r"\W+", "", it["title"].lower())[:80]
            if key in seen or now - it["ts"] > timedelta(hours=48) or it["ts"] > now + timedelta(hours=1):
                continue
            seen.add(key)
            items.append(it)
    items.sort(key=lambda x: x["ts"], reverse=True)
    return items, errs


def score_news(items):
    """Keyword sentiment per currency with 12h half-life. A crude lexicon, not a trained model."""
    now = datetime.now(timezone.utc)
    acc, cnt, tagged = {k: 0.0 for k in TAGS}, {k: 0 for k in TAGS}, []
    for it in items:
        age_h = max(0.0, (now - it["ts"]).total_seconds() / 3600)
        decay = 0.5 ** (age_h / 12)
        hit = []
        for ccy, rx in TAGS.items():
            if not rx.search(it["text"]):
                continue
            px = len(PX_UP.findall(it["text"])) - len(PX_DN.findall(it["text"]))
            pol = 0 if ccy == "XAU" else len(POL_UP.findall(it["text"])) - len(POL_DN.findall(it["text"]))
            s = clip(px + pol, -2, 2)
            acc[ccy] += s * decay
            cnt[ccy] += 1
            hit.append(f"{ccy} {'+' if s > 0 else '-' if s < 0 else '0'}")
        if hit:
            tagged.append({**it, "tags": ", ".join(hit)})
    return {k: math.tanh(v / 3) for k, v in acc.items()}, cnt, tagged


# =============================================================================== fundamentals: calendar
def get_calendar():
    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers={"User-Agent": UA}, timeout=10)
        r.raise_for_status()
        data = r.json()
    except Exception as exc:
        return pd.DataFrame(), f"Calendar unavailable ({type(exc).__name__}); event-risk guard is off."
    rows = []
    for e in data:
        try:
            dt = pd.to_datetime(e["date"], utc=True).to_pydatetime()
        except Exception:
            continue
        rows.append({"time": dt, "ccy": e.get("country"), "event": e.get("title"), "impact": e.get("impact"),
                     "forecast": e.get("forecast"), "previous": e.get("previous"), "actual": e.get("actual")})
    return pd.DataFrame(rows), None


_MULT = {"": 1.0, "%": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def parse_val(x):
    if x is None:
        return None
    s = str(x).strip().replace(",", "")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*([%KMBTkmbt]?)", s)
    return float(m.group(1)) * _MULT[m.group(2).upper()] if m else None


def polarity(name):
    n = (name or "").lower()
    if any(k in n for k in ("unemployment rate", "jobless claims", "unemployment claims")):
        return -1
    if any(k in n for k in ("cpi", "ppi", "pce", "non-farm", "nonfarm", "payroll", "earnings", "retail sales", "gdp", "pmi", "ism", "employment change")):
        return 1
    return 0


def calendar_scores(cal, now):
    sc = {c: 0.0 for c in CCYS}
    if cal.empty:
        return sc
    for r in cal.itertuples():
        if r.ccy not in sc or r.impact not in ("High", "Medium"):
            continue
        a, f = parse_val(r.actual), parse_val(r.forecast)
        age = (now - r.time).total_seconds() / 3600
        if a is None or f is None or age < 0 or age > 72 or not polarity(r.event):
            continue
        sc[r.ccy] += polarity(r.event) * np.sign(a - f) * (1.0 if r.impact == "High" else 0.5) * 0.5 ** (age / 24)
    return {k: math.tanh(v / 1.5) for k, v in sc.items()}


def event_risk(cal, ccys, now, before, after):
    """High-impact events inside [-after, +before] minutes."""
    if cal.empty:
        return []
    out = []
    for r in cal.itertuples():
        if r.ccy in ccys and r.impact == "High":
            mins = (r.time - now).total_seconds() / 60
            if -after <= mins <= before:
                out.append(f"{r.ccy} {r.event} ({'in %d min' % mins if mins >= 0 else '%d min ago' % -mins})")
    return out


def get_context():
    macro = cached(("macro",), 120, get_macro)
    cs, parts = currency_macro(macro)
    items, news_err = cached(("news",), 300, get_news)
    nscore, ncount, tagged = score_news(items)
    cal, cal_err = cached(("cal",), 600, get_calendar)
    now = datetime.now(timezone.utc)
    return dict(macro=macro, cs=cs, macro_parts=parts, news=nscore, ncount=ncount, tagged=tagged, news_err=news_err,
                cal=cal, cal_err=cal_err, cal_sc=calendar_scores(cal, now), now=now)


# =============================================================================== signal engine
def build_trade(side, price, atr_v, mult, sup, res):
    risk = atr_v * mult
    anchor = sup if side == 1 else res
    if anchor is not None:                       # tuck the stop just beyond the nearest swing if it is a sane distance
        cand = anchor - side * 0.25 * atr_v
        if 0.8 * atr_v <= side * (price - cand) <= 3 * atr_v:
            risk = side * (price - cand)
    return {"side": side, "entry": price, "sl": price - side * risk, "risk": risk,
            "tps": [price + side * risk * r for r in TP_R]}


def analyse(sym, ctx, cfg):
    spec = INSTR[sym]
    tk, h = None, pd.DataFrame()
    for cand in spec["tickers"]:
        h = fetch(cand, "1h", "60d", ttl=90)
        if len(h) >= 120:
            tk = cand
            break
    if tk is None:
        return {"sym": sym, "error": "No hourly data returned by Yahoo Finance (market closed or rate-limited)."}
    frames = {"15m": fetch(tk, "15m", "5d", ttl=45), "1h": h, "4h": to_4h(h), "1D": fetch(tk, "1d", "2y", ttl=300)}
    trade_tf, tfw = STYLES[cfg["style"]]
    ind, tech = {}, {}
    for tf, df in frames.items():
        if len(df) < 60:
            continue
        d = indicators(df)
        sc = score_frame(d)
        r = d.iloc[-1]
        ind[tf] = (d, sc)
        tech[tf] = {"score": float(sc.iloc[-1]), "trend": trend_label(r), "bias": bias_label(float(sc.iloc[-1])),
                    "rsi": float(r["rsi"]), "adx": float(r["adx"]), "macdh": float(r["macdh"]), "atr": float(r["atr"])}
    if trade_tf not in ind:
        return {"sym": sym, "error": f"Not enough {trade_tf} data to analyse."}

    # live price
    lp = live_price(tk)
    if lp:
        price, ts = lp
    else:
        price, ts = float(frames["15m"]["Close"].iloc[-1]) if not frames["15m"].empty else float(h["Close"].iloc[-1]), h.index[-1].to_pydatetime()
    off = cfg["offset"] if sym == "XAUUSD" else 0.0
    price += off
    age = (datetime.now(timezone.utc) - ts).total_seconds() / 60

    # technical verdict (weighted across timeframes)
    w = {tf: tfw[tf] for tf in tech if tfw.get(tf, 0) > 0}
    wsum = sum(w.values()) or 1.0
    tech_total = sum(tech[tf]["score"] * wt for tf, wt in w.items()) / wsum

    # fundamental verdict
    b, q = spec["base"], spec["quote"]
    if sym == "XAUUSD":
        m_, n_, c_, ccys = ctx["cs"]["XAU"], ctx["news"]["XAU"], -ctx["cal_sc"]["USD"], ["USD"]
    else:
        m_, n_, c_, ccys = ctx["cs"][b] - ctx["cs"][q], ctx["news"][b] - ctx["news"][q], ctx["cal_sc"][b] - ctx["cal_sc"][q], [b, q]
    m_, n_, c_ = clip(m_), clip(n_), clip(c_)
    fund = 100 * clip(1.5 * (0.60 * m_ + 0.25 * n_ + 0.15 * c_))

    final = cfg["wt"] * tech_total + (1 - cfg["wt"]) * fund
    side = 1 if final >= cfg["thr"] else -1 if final <= -cfg["thr"] else 0
    ref = side or (1 if final >= 0 else -1)

    blocks = []
    if side and np.sign(tech_total) != side:
        blocks.append("Fundamentals and technicals point in opposite directions")
    if side and tech[trade_tf]["score"] * side < 0:
        blocks.append(f"Trade timeframe ({trade_tf}) is against the signal")
    htf = [tech[t]["score"] * side for t in ("4h", "1D") if t in tech]
    if side and len(htf) == 2 and all(x < -20 for x in htf):
        blocks.append("Both 4h and 1D trends are against the signal")
    if age > 30:
        blocks.append(f"Price feed is {age:.0f} min old (market closed or feed delayed)")
    risk_ev = event_risk(ctx["cal"], ccys, ctx["now"], cfg["before"], cfg["after"]) if cfg["guard"] else []
    if risk_ev:
        blocks.append("High-impact news window: " + "; ".join(risk_ev))
    final_side = 0 if blocks else side
    signal = "BUY" if final_side == 1 else "SELL" if final_side == -1 else "WAIT"

    agree = sum(1 for tf in tech if np.sign(tech[tf]["score"]) == ref and abs(tech[tf]["score"]) >= 15)
    conf = "—"
    if final_side:
        conf = "High" if abs(final) >= 50 and agree >= 3 else "Medium" if abs(final) >= 35 and agree >= 2 else "Low"

    # levels
    d_tr = ind[trade_tf][0]
    pl, ph = swing_levels(d_tr)
    sup = max([v for v in pl if v < price - off], default=None)
    res = min([v for v in ph if v > price - off], default=None)
    sup = sup + off if sup is not None else None
    res = res + off if res is not None else None
    atr_v = tech[trade_tf]["atr"]
    trade, lots, risk_usd = None, None, cfg["balance"] * cfg["risk_pct"] / 100
    if final_side:
        trade = build_trade(final_side, price, atr_v, cfg["mult"], sup, res)
        per_unit = 100.0 if sym == "XAUUSD" else None
        if per_unit is None:
            qusd = quote_to_usd(q)
            per_unit = 100000 * qusd if qusd else None
        lots = risk_usd / (trade["risk"] * per_unit) if per_unit else None

    # human-readable reasons
    pro, con = [], []
    for tf in tech:
        line = f"{tf}: {tech[tf]['trend']} (score {tech[tf]['score']:+.0f}, RSI {tech[tf]['rsi']:.0f}, ADX {tech[tf]['adx']:.0f})"
        (pro if np.sign(tech[tf]["score"]) == ref else con).append(line)
    for lbl, val in (("Intermarket/macro", m_), ("News sentiment", n_), ("Calendar surprises", c_)):
        if abs(val) >= 0.05:
            (pro if np.sign(val) == ref else con).append(f"{lbl}: {val:+.2f}")
    return dict(sym=sym, tk=tk, price=price, ts=ts, age=age, tech=tech, tech_total=tech_total, fund=fund, parts=(m_, n_, c_),
                final=final, signal=signal, raw_side=side, conf=conf, agree=agree, ntf=len(tech), blocks=blocks, trade=trade,
                lots=lots, risk_usd=risk_usd, sup=sup, res=res, atr=atr_v, pro=pro, con=con, ind=ind, trade_tf=trade_tf, off=off)


# =============================================================================== backtest
def backtest(d, score, thr, mult, rr, max_hold=40):
    """Sequential, no look-ahead: enter on the close when the technical score crosses the threshold;
    stop-loss is assumed hit first if a bar touches both levels (conservative)."""
    hi, lo, cl, at, sc = d["High"].values, d["Low"].values, d["Close"].values, d["atr"].values, score.values
    n, i, res = len(d), 60, []
    while i < n - 1:
        if abs(sc[i]) >= thr and abs(sc[i - 1]) < thr and at[i] > 0:
            sd = 1 if sc[i] > 0 else -1
            e, risk = cl[i], at[i] * mult
            sl, tp = e - sd * risk, e + sd * risk * rr
            out, j, end = None, i + 1, min(i + max_hold, n - 1)
            while j <= end:
                hit_sl = lo[j] <= sl if sd == 1 else hi[j] >= sl
                hit_tp = hi[j] >= tp if sd == 1 else lo[j] <= tp
                if hit_sl:
                    out = -1.0
                    break
                if hit_tp:
                    out = rr
                    break
                j += 1
            if out is None:
                j, out = end, (cl[end] - e) * sd / risk
            res.append(out)
            i = j + 1
        else:
            i += 1
    return res


def bt_stats(res):
    if not res:
        return None
    a = np.array(res)
    losses = a[a <= 0].sum()
    eq = np.cumsum(a)
    return {"n": len(a), "win": float((a > 0).mean()), "exp": float(a.mean()), "total": float(a.sum()),
            "pf": float(a[a > 0].sum() / abs(losses)) if losses < 0 else float("inf"),
            "dd": float((np.maximum.accumulate(eq) - eq).max()), "eq": eq}


# =============================================================================== currency strength
def get_strength():
    tick = [p + "=X" for p in ALL_PAIRS]
    try:
        raw = yf.download(tick, period="5d", interval="1h", group_by="ticker", progress=False, threads=True, auto_adjust=False)
    except Exception:
        return None
    s1, s5, n = {c: 0.0 for c in CCYS}, {c: 0.0 for c in CCYS}, {c: 0 for c in CCYS}
    for p in ALL_PAIRS:
        try:
            c = raw[p + "=X"]["Close"].dropna()
        except Exception:
            continue
        if len(c) < 30:
            continue
        ch1, ch5 = (c.iloc[-1] / c.iloc[-25] - 1) * 100, (c.iloc[-1] / c.iloc[0] - 1) * 100
        b, q = p[:3], p[3:]
        s1[b] += ch1; s1[q] -= ch1; s5[b] += ch5; s5[q] -= ch5; n[b] += 1; n[q] += 1
    if not any(n.values()):
        return None
    return pd.DataFrame({"1d %": {c: s1[c] / max(n[c], 1) for c in CCYS}, "5d %": {c: s5[c] / max(n[c], 1) for c in CCYS}})


# =============================================================================== UI helpers
def fmt_price(sym, x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:,.{2 if sym == 'XAUUSD' else 3 if sym.endswith('JPY') else 5}f}"


def dist_label(sym, dist):
    if sym == "XAUUSD":
        return f"${dist:,.2f}"
    return f"{dist / (0.01 if sym.endswith('JPY') else 0.0001):,.1f} pips"


def badge(sig):
    col = {"BUY": "#16a34a", "SELL": "#dc2626"}.get(sig, "#6b7280")
    return f"<span style='background:{col};color:#fff;padding:4px 16px;border-radius:6px;font-weight:700;font-size:1.4rem'>{sig}</span>"


def tzfmt(dt, tzname):
    if dt is None:
        return "–"
    z = ZoneInfo(tzname) if (ZoneInfo and tzname != "UTC") else timezone.utc
    return dt.astimezone(z).strftime("%a %d %b %H:%M")


def make_chart(sym, d, tf, a):
    x = d.tail(160)
    fig = go.Figure(go.Candlestick(x=x.index, open=x["Open"], high=x["High"], low=x["Low"], close=x["Close"], name=sym))
    for col, color in (("ema20", "#f5a623"), ("ema50", "#4a90e2"), ("ema200", "#bd10e0")):
        fig.add_trace(go.Scatter(x=x.index, y=x[col], name=col.upper(), line=dict(width=1.2, color=color)))
    tr = a.get("trade")
    if tr:
        fig.add_hline(y=tr["entry"] - a["off"], line_dash="dot", line_color="#e5e7eb", annotation_text="Entry")
        fig.add_hline(y=tr["sl"] - a["off"], line_dash="dash", line_color="#ef4444", annotation_text="SL")
        for i, tp in enumerate(tr["tps"], 1):
            fig.add_hline(y=tp - a["off"], line_dash="dash", line_color="#22c55e", annotation_text=f"TP{i}")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])] if tf != "1D" else [])
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, template="plotly_dark",
                      margin=dict(l=10, r=10, t=30, b=10), title=f"{sym} · {tf} (levels shown on Yahoo price scale)", legend=dict(orientation="h"))
    return fig


# =============================================================================== sidebar
st.markdown("<style>.block-container{padding-top:1.4rem}</style>", unsafe_allow_html=True)
with st.sidebar:
    st.header("Controls")
    sym = st.selectbox("Instrument", list(INSTR), index=0)
    style = st.selectbox("Trading style", list(STYLES), index=1)
    wt = st.slider("Technical weight (%)", 0, 100, 60, help="The rest goes to fundamentals.") / 100
    thr = st.slider("Signal threshold (|score|)", 10, 60, 25, help="Higher = fewer, more selective signals.")
    mult = st.slider("Stop-loss distance (× ATR)", 0.8, 3.0, 1.5, 0.1)
    st.subheader("Risk")
    balance = st.number_input("Account balance (USD)", 100.0, 10_000_000.0, 1000.0, 100.0)
    risk_pct = st.slider("Risk per trade (%)", 0.1, 5.0, 1.0, 0.1)
    guard = st.checkbox("Block signals around high-impact news", True)
    before = st.slider("…minutes before event", 5, 120, 30)
    after = st.slider("…minutes after event", 0, 60, 15)
    offset = st.number_input("XAUUSD offset (your broker − Yahoo)", -100.0, 100.0, 0.0, 0.5,
                             help="Yahoo gold can differ from your broker's spot price. Enter the difference to shift all levels.")
    tzname = st.selectbox("Display timezone", ["Asia/Karachi", "UTC", "Europe/London", "America/New_York"], index=0)
    auto = st.checkbox("Auto-refresh (live)", True)
    every = st.slider("Refresh every (seconds)", 20, 300, 60, 10)

cfg = dict(style=style, wt=wt, thr=thr, mult=mult, balance=balance, risk_pct=risk_pct, guard=guard,
           before=before, after=after, offset=offset)

st.title("📈 FX & Gold Signal Terminal")


# =============================================================================== main (live fragment)
@st.fragment(run_every=every if auto else None)
def dashboard():
    view = st.radio("View", ["Signal", "Scanner", "Currency Strength", "Fundamentals", "Backtest", "About"],
                    horizontal=True, label_visibility="collapsed", key="view")
    now_txt = tzfmt(datetime.now(timezone.utc), tzname)
    st.caption(f"Updated {now_txt} ({tzname}) · prices: Yahoo Finance, delayed-to-near-live · not investment advice")
    ctx = get_context()

    # ------------------------------------------------------------------ SIGNAL
    if view == "Signal":
        a = analyse(sym, ctx, cfg)
        if "error" in a:
            st.error(a["error"])
            return
        c1, c2, c3, c4, c5 = st.columns([1.2, 1, 1, 1, 1])
        c1.markdown(f"**{sym}**<br>{badge(a['signal'])}", unsafe_allow_html=True)
        c2.metric("Live price", fmt_price(sym, a["price"]), f"{a['age']:.0f} min old", delta_color="off")
        c3.metric("Combined score", f"{a['final']:+.0f}", f"conf. {a['conf']}", delta_color="off")
        c4.metric("Technical", f"{a['tech_total']:+.0f}", bias_label(a["tech_total"]), delta_color="off")
        c5.metric("Fundamental", f"{a['fund']:+.0f}", bias_label(a["fund"]), delta_color="off")
        if a["tk"] == "GC=F":
            st.info("Spot XAUUSD was unavailable from Yahoo, so gold futures (GC=F) are used. Futures can trade tens of dollars away "
                    "from spot - set the XAUUSD offset in the sidebar.")
        if a["blocks"]:
            st.warning("**No trade now:** " + " · ".join(a["blocks"]))
        elif a["raw_side"] == 0:
            st.info(f"Score {a['final']:+.0f} is inside ±{thr}: no edge, stay out.")

        tr = a["trade"]
        if tr:
            side = "LONG" if tr["side"] == 1 else "SHORT"
            st.subheader(f"{a['signal']} setup · {side} · {a['trade_tf']} basis")
            t1, t2, t3, t4, t5 = st.columns(5)
            t1.metric("Entry (market)", fmt_price(sym, tr["entry"]))
            t2.metric("Stop-loss", fmt_price(sym, tr["sl"]), f"-{dist_label(sym, tr['risk'])}", delta_color="inverse")
            t3.metric("TP1 (1.5R)", fmt_price(sym, tr["tps"][0]))
            t4.metric("TP2 (2.5R)", fmt_price(sym, tr["tps"][1]))
            t5.metric("TP3 (4R)", fmt_price(sym, tr["tps"][2]))
            lots_txt = f"{a['lots']:.2f} lots" if a["lots"] else "n/a"
            st.write(f"Risk **${a['risk_usd']:,.2f}** ({risk_pct}% of balance) → approx. position size **{lots_txt}** "
                     f"(1 lot = 100 oz gold / 100,000 units FX). Suggested management: take partial profit at TP1 and move the stop to break-even.")

        left, right = st.columns([1.15, 1])
        with left:
            st.plotly_chart(make_chart(sym, a["ind"][a["trade_tf"]][0], a["trade_tf"], a), use_container_width=True)
        with right:
            st.markdown("**Multi-timeframe trend & bias**")
            st.dataframe(pd.DataFrame([{"TF": tf, "Trend": v["trend"], "Bias": v["bias"], "Score": round(v["score"]),
                                        "RSI": round(v["rsi"]), "ADX": round(v["adx"]),
                                        "MACD hist": "+" if v["macdh"] > 0 else "−"} for tf, v in a["tech"].items()]),
                         hide_index=True, use_container_width=True)
            m_, n_, c_ = a["parts"]
            st.markdown("**Fundamental drivers** (−1 bearish … +1 bullish)")
            st.dataframe(pd.DataFrame({"Driver": ["Intermarket / macro", "News sentiment", "Calendar surprise"],
                                       "Score": [round(m_, 2), round(n_, 2), round(c_, 2)]}), hide_index=True, use_container_width=True)
            st.markdown("**Nearest levels** · " + f"support {fmt_price(sym, a['sup'])} · resistance {fmt_price(sym, a['res'])} · ATR({a['trade_tf']}) {fmt_price(sym, a['atr'])}")
            st.caption(f"Timeframe agreement: {a['agree']}/{a['ntf']}")
        p1, p2 = st.columns(2)
        p1.markdown("**Supporting the bias**")
        for x in a["pro"] or ["—"]:
            p1.write("• " + x)
        p2.markdown("**Against / caveats**")
        for x in a["con"] or ["—"]:
            p2.write("• " + x)

    # ------------------------------------------------------------------ SCANNER
    elif view == "Scanner":
        pick = st.multiselect("Instruments", list(INSTR), default=["XAUUSD"] + MAJORS, key="scan_pick")
        if st.checkbox("Scan all 28 pairs + gold (slower)", key="scan_all"):
            pick = list(INSTR)
        if not pick:
            st.info("Pick at least one instrument.")
            return
        with st.spinner("Scanning..."):
            with ThreadPoolExecutor(max_workers=6) as ex:
                out = list(ex.map(lambda s: analyse(s, ctx, cfg), pick))
        rows = []
        for a in out:
            if "error" in a:
                rows.append({"Symbol": a["sym"], "Signal": "n/a", "Note": a["error"]})
                continue
            tr = a["trade"]
            rows.append({"Symbol": a["sym"], "Signal": a["signal"], "Conf.": a["conf"], "Score": round(a["final"]),
                         "Tech": round(a["tech_total"]), "Fund": round(a["fund"]),
                         "1h": a["tech"].get("1h", {}).get("trend", "–"), "4h": a["tech"].get("4h", {}).get("trend", "–"),
                         "1D": a["tech"].get("1D", {}).get("trend", "–"),
                         "Entry": fmt_price(a["sym"], tr["entry"]) if tr else fmt_price(a["sym"], a["price"]),
                         "SL": fmt_price(a["sym"], tr["sl"]) if tr else "", "TP1": fmt_price(a["sym"], tr["tps"][0]) if tr else "",
                         "TP2": fmt_price(a["sym"], tr["tps"][1]) if tr else "", "Age (min)": round(a["age"]),
                         "Note": "; ".join(a["blocks"])[:90]})
        df = pd.DataFrame(rows)
        color = lambda v: ("background-color:#14532d;color:white" if v == "BUY" else "background-color:#7f1d1d;color:white" if v == "SELL" else "")
        st.dataframe(df.style.map(color, subset=["Signal"]), hide_index=True, use_container_width=True)
        st.caption("Signals are for the trading style selected in the sidebar. Open the Signal view for the chart and full reasoning.")

    # ------------------------------------------------------------------ STRENGTH
    elif view == "Currency Strength":
        s = cached(("strength",), 120, get_strength)
        if s is None:
            st.error("Could not download the 28-pair data from Yahoo Finance right now.")
            return
        rows = []
        for c in CCYS:
            comp = 100 * clip(0.40 * clip(s.loc[c, "5d %"] / 1.0) + 0.20 * clip(s.loc[c, "1d %"] / 0.5) +
                              0.25 * ctx["cs"][c] + 0.10 * ctx["news"][c] + 0.05 * ctx["cal_sc"][c])
            rows.append({"Currency": c, "1d %": round(s.loc[c, "1d %"], 2), "5d %": round(s.loc[c, "5d %"], 2),
                         "Macro": round(ctx["cs"][c], 2), "News": round(ctx["news"][c], 2), "Calendar": round(ctx["cal_sc"][c], 2),
                         "Composite": round(comp), "Bias": bias_label(comp)})
        tdf = pd.DataFrame(rows).sort_values("Composite", ascending=False)
        fig = go.Figure(go.Bar(x=tdf["Currency"], y=tdf["Composite"], marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in tdf["Composite"]]))
        fig.update_layout(height=320, template="plotly_dark", title="Currency composite score (strength + macro + news + calendar)", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(tdf, hide_index=True, use_container_width=True)
        strong, weak = tdf.iloc[0]["Currency"], tdf.iloc[-1]["Currency"]
        pair = next((p for p in ALL_PAIRS if {p[:3], p[3:]} == {strong, weak}), None)
        if pair:
            act = "BUY" if pair[:3] == strong else "SELL"
            st.success(f"Strongest **{strong}** vs weakest **{weak}** → candidate: **{act} {pair}**. "
                       f"Select {pair} in the sidebar to see whether the full technical + fundamental engine confirms it.")
        st.caption("Strength = average % move of each currency across its 7 pairs (1h data, 24h and 5d). XAU is covered in the Signal view.")

    # ------------------------------------------------------------------ FUNDAMENTALS
    elif view == "Fundamentals":
        st.markdown("#### Intermarket drivers (daily)")
        rows = [{"Market": k, "Last": round(v["last"], 3), "1d %": round(v["chg1"], 2), "5d %": round(v["chg5"], 2),
                 "5d bp": round(v["bp5"], 1) if k == "US10Y" else None} for k, v in ctx["macro"].items() if v]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        p = ctx["macro_parts"]
        st.write(f"Dollar impulse **{p['dxy']:+.2f}** · US-yield impulse **{p['yld']:+.2f}** · risk appetite **{p['risk']:+.2f}** (+1 = risk-on).")
        cols = st.columns(3)
        cols[0].dataframe(pd.DataFrame({"Currency/Metal": list(ctx["cs"]), "Macro tailwind": [round(v, 2) for v in ctx["cs"].values()]}), hide_index=True)
        cols[1].dataframe(pd.DataFrame({"Currency/Metal": list(ctx["news"]), "News score": [round(v, 2) for v in ctx["news"].values()],
                                        "Headlines": list(ctx["ncount"].values())}), hide_index=True)
        cols[2].dataframe(pd.DataFrame({"Currency": CCYS, "Calendar surprise": [round(ctx["cal_sc"][c], 2) for c in CCYS]}), hide_index=True)
        st.markdown("#### Economic calendar - upcoming high/medium impact")
        cal = ctx["cal"]
        if ctx["cal_err"]:
            st.warning(ctx["cal_err"])
        elif not cal.empty:
            up = cal[(cal["impact"].isin(["High", "Medium"])) & (cal["time"] >= ctx["now"] - timedelta(hours=2))].head(40)
            st.dataframe(pd.DataFrame({"Time": [tzfmt(t, tzname) for t in up["time"]], "Ccy": up["ccy"], "Event": up["event"],
                                       "Impact": up["impact"], "Forecast": up["forecast"], "Previous": up["previous"], "Actual": up["actual"]}),
                         hide_index=True, use_container_width=True)
            st.caption("This free feed often has no 'actual' values, in which case surprise scoring stays at 0 and only the news-risk guard is used.")
        st.markdown("#### Tagged headlines (last 48h)")
        for it in ctx["tagged"][:25]:
            st.markdown(f"[{it['title']}]({it['link']})  \n<small>{it['src']} · {tzfmt(it['ts'], tzname)} · {it['tags']}</small>", unsafe_allow_html=True)
        if ctx["news_err"]:
            st.caption("Feed problems: " + "; ".join(ctx["news_err"]))

    # ------------------------------------------------------------------ BACKTEST
    elif view == "Backtest":
        a = analyse(sym, ctx, cfg)
        if "error" in a:
            st.error(a["error"])
            return
        tf = a["trade_tf"]
        st.write(f"Replays the **technical score** of {sym} on {tf} bars: enter when |score| crosses ±{thr}, "
                 f"SL = {mult}×ATR, TP = {TP_R[1]}R, max hold 40 bars. Fundamentals cannot be replayed (no historical feed).")
        if st.button("Run backtest"):
            d, sc = a["ind"][tf]
            st.session_state["bt"] = (sym, tf, bt_stats(backtest(d, sc, thr, mult, TP_R[1])), len(d))
        bt = st.session_state.get("bt")
        if bt and bt[0] == sym and bt[1] == tf:
            st_ = bt[2]
            if not st_:
                st.info("No trades triggered in the available history.")
            else:
                k = st.columns(5)
                k[0].metric("Trades", st_["n"]); k[1].metric("Win rate", f"{st_['win']:.0%}")
                k[2].metric("Avg R / trade", f"{st_['exp']:+.2f}"); k[3].metric("Profit factor", "∞" if st_["pf"] == float("inf") else f"{st_['pf']:.2f}")
                k[4].metric("Max drawdown", f"{st_['dd']:.1f} R")
                st.line_chart(pd.DataFrame({"Cumulative R": st_["eq"]}))
                st.caption(f"{bt[3]} bars tested. Ignores spread, slippage and swaps. Yahoo limits history (15m ≈ 5 days, 1h/4h ≈ 60 days), "
                           "so the sample is small - treat as a sanity check, not proof of an edge.")

    # ------------------------------------------------------------------ ABOUT
    else:
        st.markdown("""
**How a signal is produced**

1. **Technical (per timeframe 15m / 1h / 4h / 1D):** EMA 20/50/200 structure, MACD, ADX with +DI/−DI, RSI, Stochastic, Bollinger %B and
   10-bar momentum are scored from −100 to +100. Trend label and bias come from the same numbers. Timeframes are blended by the trading style you choose.
2. **Fundamental:** (a) intermarket model - dollar index, US 10Y yield, VIX/S&P risk appetite, oil, copper mapped to each currency and gold;
   (b) news-headline sentiment from RSS with a 12-hour half-life; (c) economic-calendar surprises when the feed supplies actuals.
3. **Combined score** = technical weight × technical + (1 − weight) × fundamental. BUY/SELL only if |score| ≥ threshold **and** technicals agree with fundamentals,
   the trade timeframe and higher timeframes are not against it, the feed is fresh, and no high-impact news is imminent. Otherwise **WAIT**.
4. **Stop-loss / take-profit:** SL = ATR × multiplier, tucked beyond the nearest swing high/low when that is a sensible distance; TP1/TP2/TP3 = 1.5R / 2.5R / 4R.
   Position size is computed from your balance and risk %.

**Honest limits**

* Yahoo Finance FX/gold data is not a broker feed: no bid/ask, no spread, sometimes minutes of delay. Confirm price and spread in your platform.
* The lexicon sentiment and intermarket weights are heuristics, not a trained model. The confidence label is NOT a probability of winning.
* No indicator set can predict markets reliably. Use the Backtest view, paper-trade first, and never risk money you cannot afford to lose.
""")
        if ctx["news_err"] or ctx["cal_err"]:
            st.warning(" | ".join(ctx["news_err"] + ([ctx["cal_err"]] if ctx["cal_err"] else [])))


dashboard()
