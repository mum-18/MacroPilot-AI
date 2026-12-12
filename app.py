"""
ADVANCED INSTITUTIONAL AI TRADING & MARKET INTELLIGENCE TERMINAL — V3
Single-file Streamlit application. Launch: streamlit run app.py

ARCHITECTURE & DATA HONESTY CONTRACT
  1. Live Tick & Real Aggressor Order Flow:
     - Crypto & Binance-listed proxies (BTCUSD, ETHUSD, SOLUSD, XAUUSD via PAXGUSDT proxy, etc.)
       stream real exchange trades via Binance WebSocket (@aggTrade / @bookTicker) with REST fallback.
       Every trade carries the real exchange aggressor flag (buyer-initiated vs seller-initiated).
  2. Polled & Delayed Markets:
     - Forex, Commodities, Indices, Bonds, and Futures via Yahoo Finance / FRED / US Treasury XML
       are explicitly labeled DELAYED or HISTORICAL. No synthetic tick order flow is ever fabricated.
  3. Institutional Positioning & Options Gamma:
     - CFTC Commitments of Traders (Disaggregated & Legacy/TFF) fetched from CFTC Socrata API
       with explicit reporting-lag attribution (Tuesday positions released Friday).
     - Options Gamma Exposure (GEX) computed from real options chains when available; if COMEX Gold
       options chains are unavailable from free endpoints, status is explicitly UNAVAILABLE.
  4. AI Decision & Research Engine:
     - Powered by Groq API (openai/gpt-oss-120b). Receives only verified structured telemetry from
       deterministic engines; never invents prices, indicators, news, or institutional trades.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sqlite3
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from plotly.subplots import make_subplots

try:
    import websocket  # websocket-client
except Exception:  # pragma: no cover
    websocket = None

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None

try:
    from groq import Groq
except Exception:  # pragma: no cover
    Groq = None

try:
    import MetaTrader5 as mt5
except Exception:  # pragma: no cover
    mt5 = None


# =============================================================================
# 1. CONFIGURATION, SECRETS, DATA STATUS & INSTRUMENT REGISTRY
# =============================================================================

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("InstitutionalTerminalV3")

APP_TITLE = "INSTITUTIONAL AI TERMINAL V3"
DB_PATH = os.environ.get("TERMINAL_DB_PATH", "terminal_v3_cache.db")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

BINANCE_REST_HOSTS = [
    "https://api.binance.com",
    "https://data-api.binance.vision",
    "https://api1.binance.com",
]
BINANCE_WS_HOSTS = [
    "wss://stream.binance.com:9443",
    "wss://data-stream.binance.vision",
]

# Theme Palette (Institutional Dark)
C_BG = "#0B1016"
C_PANEL = "#121922"
C_PANEL_ALT = "#16202B"
C_BORDER = "#22303F"
C_TEXT = "#E6EDF3"
C_MUTED = "#8A9AA8"
C_BUY = "#2BC48A"
C_SELL = "#F0605D"
C_WARN = "#E3B341"
C_INFO = "#58A6FF"
C_PURPLE = "#C792EA"


class DataStatus(str, Enum):
    LIVE = "LIVE"
    DELAYED = "DELAYED"
    CACHED = "CACHED"
    HISTORICAL = "HISTORICAL"
    ESTIMATED = "ESTIMATED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class SourceProvenance:
    component: str
    provider: str
    source_url: str
    status: DataStatus
    data_type: str
    refresh_freq: str
    timestamp: float = field(default_factory=time.time)
    limitations: str = ""
    error: str = ""

    def age_str(self) -> str:
        if not self.timestamp:
            return "n/a"
        diff = max(0.0, time.time() - self.timestamp)
        if diff < 60:
            return f"{diff:.0f}s ago"
        if diff < 3600:
            return f"{diff / 60:.1f}m ago"
        return f"{diff / 3600:.1f}h ago"


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    name: str
    category: str  # Commodities, Forex, Crypto, Indices, Bonds, Futures & Options
    source: str    # "binance", "yf", "fred_csv", "treasury"
    ticker: str    # Binance symbol, Yahoo ticker, or FRED series
    digits: int
    fp_bin: float
    unit: str
    contract_size: float
    cot_keyword: str = ""
    cot_dataset: str = "72hh-3qpy"  # Disaggregated Futures Only default
    options_ticker: str = ""        # Yahoo options ticker if legitimately applicable
    note: str = ""


INSTRUMENTS: Dict[str, InstrumentSpec] = {
    # Primary
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD", name="Gold / US Dollar", category="Commodities",
        source="binance", ticker="PAXGUSDT", digits=2, fp_bin=1.0, unit="oz", contract_size=100.0,
        cot_keyword="GOLD - COMMODITY EXCHANGE INC.", cot_dataset="72hh-3qpy", options_ticker="",
        note="Live ticks & real aggressor order flow via PAXG/USDT (1:1 physical gold-backed token on Binance). "
             "Tracks spot XAUUSD closely; verify broker spread/price before execution. COMEX GC futures used for COT.",
    ),
    # Commodities
    "GC=F": InstrumentSpec(
        symbol="GC=F", name="COMEX Gold Futures", category="Futures & Options",
        source="yf", ticker="GC=F", digits=2, fp_bin=1.0, unit="oz", contract_size=100.0,
        cot_keyword="GOLD - COMMODITY EXCHANGE INC.", cot_dataset="72hh-3qpy", options_ticker="GC=F",
        note="COMEX Gold Futures via Yahoo Finance (delayed). Exchange volume available; no free tick-by-tick order flow.",
    ),
    "XAGUSD": InstrumentSpec(
        symbol="XAGUSD", name="Silver / US Dollar", category="Commodities",
        source="yf", ticker="SI=F", digits=3, fp_bin=0.05, unit="oz", contract_size=5000.0,
        cot_keyword="SILVER - COMMODITY EXCHANGE INC.", cot_dataset="72hh-3qpy",
        note="COMEX Silver Futures proxy (SI=F) via Yahoo Finance (delayed). No live tick order flow.",
    ),
    "USOIL": InstrumentSpec(
        symbol="USOIL", name="WTI Crude Oil", category="Commodities",
        source="yf", ticker="CL=F", digits=2, fp_bin=0.10, unit="bbl", contract_size=1000.0,
        cot_keyword="CRUDE OIL, LIGHT SWEET", cot_dataset="72hh-3qpy",
        note="NYMEX WTI Crude Oil Futures (CL=F) via Yahoo Finance (delayed).",
    ),
    "NATGAS": InstrumentSpec(
        symbol="NATGAS", name="Natural Gas", category="Commodities",
        source="yf", ticker="NG=F", digits=3, fp_bin=0.01, unit="MMBtu", contract_size=10000.0,
        cot_keyword="NAT GAS NYME", cot_dataset="72hh-3qpy",
        note="Henry Hub Natural Gas Futures (NG=F) via Yahoo Finance (delayed).",
    ),
    "COPPER": InstrumentSpec(
        symbol="COPPER", name="Copper Futures", category="Commodities",
        source="yf", ticker="HG=F", digits=4, fp_bin=0.01, unit="lbs", contract_size=25000.0,
        cot_keyword="COPPER- #1 - COMMODITY EXCHANGE INC.", cot_dataset="72hh-3qpy",
        note="COMEX High-Grade Copper Futures (HG=F) via Yahoo Finance (delayed).",
    ),
    # Forex
    "EURUSD": InstrumentSpec(
        symbol="EURUSD", name="Euro / US Dollar", category="Forex",
        source="yf", ticker="EURUSD=X", digits=5, fp_bin=0.0005, unit="EUR", contract_size=100000.0,
        cot_keyword="EURO FX - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        note="Spot FX rate via Yahoo Finance (polled/delayed). No centralized exchange order flow.",
    ),
    "GBPUSD": InstrumentSpec(
        symbol="GBPUSD", name="British Pound / USD", category="Forex",
        source="yf", ticker="GBPUSD=X", digits=5, fp_bin=0.0005, unit="GBP", contract_size=100000.0,
        cot_keyword="BRITISH POUND - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        note="Spot FX rate via Yahoo Finance (polled/delayed).",
    ),
    "USDJPY": InstrumentSpec(
        symbol="USDJPY", name="US Dollar / Japanese Yen", category="Forex",
        source="yf", ticker="USDJPY=X", digits=3, fp_bin=0.05, unit="USD", contract_size=100000.0,
        cot_keyword="JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        note="Spot FX rate via Yahoo Finance (polled/delayed).",
    ),
    "AUDUSD": InstrumentSpec(
        symbol="AUDUSD", name="Australian Dollar / USD", category="Forex",
        source="yf", ticker="AUDUSD=X", digits=5, fp_bin=0.0005, unit="AUD", contract_size=100000.0,
        cot_keyword="AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        note="Spot FX rate via Yahoo Finance (polled/delayed).",
    ),
    "USDCAD": InstrumentSpec(
        symbol="USDCAD", name="US Dollar / Canadian Dollar", category="Forex",
        source="yf", ticker="USDCAD=X", digits=5, fp_bin=0.0005, unit="USD", contract_size=100000.0,
        cot_keyword="CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        note="Spot FX rate via Yahoo Finance (polled/delayed).",
    ),
    "DXY": InstrumentSpec(
        symbol="DXY", name="US Dollar Index", category="Forex",
        source="yf", ticker="DX-Y.NYB", digits=3, fp_bin=0.05, unit="idx", contract_size=1000.0,
        cot_keyword="U.S. DOLLAR INDEX - ICE FUTURES U.S.", cot_dataset="6dca-aqww",
        note="ICE US Dollar Index via Yahoo Finance (delayed).",
    ),
    # Crypto
    "BTCUSD": InstrumentSpec(
        symbol="BTCUSD", name="Bitcoin / US Dollar", category="Crypto",
        source="binance", ticker="BTCUSDT", digits=2, fp_bin=10.0, unit="BTC", contract_size=1.0,
        cot_keyword="BITCOIN - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        note="Live Binance BTC/USDT WebSocket trades with genuine buyer/seller aggressor classification.",
    ),
    "ETHUSD": InstrumentSpec(
        symbol="ETHUSD", name="Ethereum / US Dollar", category="Crypto",
        source="binance", ticker="ETHUSDT", digits=2, fp_bin=1.0, unit="ETH", contract_size=1.0,
        cot_keyword="ETHER CASH SETTLED - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        note="Live Binance ETH/USDT WebSocket trades with genuine buyer/seller aggressor classification.",
    ),
    "SOLUSD": InstrumentSpec(
        symbol="SOLUSD", name="Solana / US Dollar", category="Crypto",
        source="binance", ticker="SOLUSDT", digits=2, fp_bin=0.25, unit="SOL", contract_size=1.0,
        note="Live Binance SOL/USDT WebSocket trades with genuine buyer/seller aggressor classification.",
    ),
    "BNBUSD": InstrumentSpec(
        symbol="BNBUSD", name="BNB / US Dollar", category="Crypto",
        source="binance", ticker="BNBUSDT", digits=2, fp_bin=0.5, unit="BNB", contract_size=1.0,
        note="Live Binance BNB/USDT WebSocket trades.",
    ),
    "XRPUSD": InstrumentSpec(
        symbol="XRPUSD", name="XRP / US Dollar", category="Crypto",
        source="binance", ticker="XRPUSDT", digits=4, fp_bin=0.002, unit="XRP", contract_size=1.0,
        note="Live Binance XRP/USDT WebSocket trades.",
    ),
    # Indices
    "SPX": InstrumentSpec(
        symbol="SPX", name="S&P 500 Index", category="Indices",
        source="yf", ticker="^GSPC", digits=2, fp_bin=2.0, unit="idx", contract_size=50.0,
        cot_keyword="E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        options_ticker="^SPX",
        note="S&P 500 Index via Yahoo Finance (delayed). Options GEX uses ^SPX chain when available.",
    ),
    "NASDAQ": InstrumentSpec(
        symbol="NASDAQ", name="NASDAQ Composite", category="Indices",
        source="yf", ticker="^IXIC", digits=2, fp_bin=5.0, unit="idx", contract_size=20.0,
        cot_keyword="NASDAQ-100 Consolidated", cot_dataset="6dca-aqww",
        note="NASDAQ Composite via Yahoo Finance (delayed).",
    ),
    "DJI": InstrumentSpec(
        symbol="DJI", name="Dow Jones Industrial", category="Indices",
        source="yf", ticker="^DJI", digits=2, fp_bin=10.0, unit="idx", contract_size=5.0,
        note="Dow Jones Industrial Average via Yahoo Finance (delayed).",
    ),
    "VIX": InstrumentSpec(
        symbol="VIX", name="Cboe Volatility Index", category="Indices",
        source="yf", ticker="^VIX", digits=2, fp_bin=0.25, unit="vol", contract_size=1000.0,
        cot_keyword="VIX FUTURES - CBOE FUTURES EXCHANGE", cot_dataset="6dca-aqww",
        note="Cboe VIX via Yahoo Finance (delayed).",
    ),
    # Bonds & Yields
    "US2Y": InstrumentSpec(
        symbol="US2Y", name="US 2-Year Treasury Yield", category="Bonds",
        source="yf", ticker="^IRX", digits=3, fp_bin=0.01, unit="%", contract_size=1.0,
        note="Short-term US Treasury Yield proxy (^IRX / 13W T-Bill) + US Treasury XML curve.",
    ),
    "US10Y": InstrumentSpec(
        symbol="US10Y", name="US 10-Year Treasury Yield", category="Bonds",
        source="yf", ticker="^TNX", digits=3, fp_bin=0.01, unit="%", contract_size=1.0,
        cot_keyword="UST 10Y NOTE - CHICAGO BOARD OF TRADE", cot_dataset="6dca-aqww",
        note="Cboe 10-Year Treasury Note Yield (^TNX) via Yahoo Finance (delayed).",
    ),
    "US30Y": InstrumentSpec(
        symbol="US30Y", name="US 30-Year Treasury Yield", category="Bonds",
        source="yf", ticker="^TYX", digits=3, fp_bin=0.01, unit="%", contract_size=1.0,
        cot_keyword="UST BOND - CHICAGO BOARD OF TRADE", cot_dataset="6dca-aqww",
        note="30-Year US Treasury Yield (^TYX) via Yahoo Finance (delayed).",
    ),
    "US10Y_REAL": InstrumentSpec(
        symbol="US10Y_REAL", name="US 10Y Real Yield (TIPS)", category="Bonds",
        source="fred_csv", ticker="DFII10", digits=2, fp_bin=0.01, unit="%", contract_size=1.0,
        note="10-Year Treasury Inflation-Indexed Security (DFII10) from FRED / US Treasury (daily historical).",
    ),
    # Futures & Options
    "ES=F": InstrumentSpec(
        symbol="ES=F", name="E-Mini S&P 500 Futures", category="Futures & Options",
        source="yf", ticker="ES=F", digits=2, fp_bin=2.0, unit="pts", contract_size=50.0,
        cot_keyword="E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        options_ticker="SPY",
        note="CME E-Mini S&P 500 Futures via Yahoo Finance (delayed).",
    ),
}

TIMEFRAMES: Dict[str, int] = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800,
}

YF_INTERVAL_MAP: Dict[str, Tuple[str, str]] = {
    "1m": ("1m", "2d"),
    "5m": ("5m", "5d"),
    "15m": ("15m", "5d"),
    "30m": ("30m", "1mo"),
    "1h": ("60m", "3mo"),
    "4h": ("60m", "6mo"),
    "1d": ("1d", "2y"),
    "1w": ("1wk", "5y"),
}

MACRO_TICKERS: Dict[str, str] = {
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "VIX": "^VIX",
    "GOLD_FUT": "GC=F",
    "SPX": "^GSPC",
    "WTI": "CL=F",
}


def get_secret(key: str, default: str = "") -> str:
    """Safely read configuration from Streamlit secrets or environment variables."""
    val = os.environ.get(key, "")
    if val:
        return val
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


# =============================================================================
# 2. SQLITE PERSISTENCE, TTL CACHE & HTTPX RETRY LAYER
# =============================================================================

class DatabaseManager:
    """Thread-safe SQLite storage for OHLCV candles, news, COT snapshots, and audit logs."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._mem_conn: Optional[sqlite3.Connection] = None
        if db_path == ":memory:":
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS ohlcv_cache (
                        symbol TEXT NOT NULL,
                        tf TEXT NOT NULL,
                        ts INTEGER NOT NULL,
                        open REAL, high REAL, low REAL, close REAL,
                        volume REAL, delta REAL,
                        updated_at REAL,
                        PRIMARY KEY (symbol, tf, ts)
                    );
                    CREATE TABLE IF NOT EXISTS kv_cache (
                        k TEXT PRIMARY KEY,
                        v TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS api_audit_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        provider TEXT NOT NULL,
                        status TEXT NOT NULL,
                        detail TEXT
                    );
                    CREATE TABLE IF NOT EXISTS trade_journal (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        symbol TEXT NOT NULL,
                        tf TEXT NOT NULL,
                        side TEXT NOT NULL,
                        entry REAL NOT NULL,
                        sl REAL NOT NULL,
                        tp1 REAL NOT NULL,
                        tp2 REAL NOT NULL,
                        units REAL NOT NULL,
                        score REAL NOT NULL,
                        status TEXT NOT NULL DEFAULT 'OPEN',
                        pnl_r REAL DEFAULT 0.0,
                        notes TEXT DEFAULT ''
                    );
                """)

    def save_candles(self, symbol: str, tf: str, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            return
        now = time.time()
        rows = []
        for _, r in df.tail(500).iterrows():
            ts = int(pd.Timestamp(r["time"]).timestamp())
            delta_val = None if pd.isna(r.get("delta", np.nan)) else float(r["delta"])
            rows.append((symbol, tf, ts, float(r["open"]), float(r["high"]),
                         float(r["low"]), float(r["close"]), float(r["volume"]), delta_val, now))
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.executemany(
                        """INSERT OR REPLACE INTO ohlcv_cache
                           (symbol, tf, ts, open, high, low, close, volume, delta, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        rows,
                    )
            except Exception as ex:
                logger.warning("SQLite save_candles failed: %s", ex)

    def load_candles(self, symbol: str, tf: str, limit: int = 500) -> Optional[pd.DataFrame]:
        with self._lock:
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        """SELECT ts, open, high, low, close, volume, delta
                           FROM ohlcv_cache WHERE symbol=? AND tf=?
                           ORDER BY ts DESC LIMIT ?""",
                        (symbol, tf, limit),
                    ).fetchall()
                if not rows:
                    return None
                rows.reverse()
                df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "delta"])
                df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True)
                return df[["time", "open", "high", "low", "close", "volume", "delta"]]
            except Exception:
                return None

    def save_kv(self, key: str, payload: Any) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO kv_cache (k, v, updated_at) VALUES (?, ?, ?)",
                        (key, json.dumps(payload, default=str), time.time()),
                    )
            except Exception:
                pass

    def load_kv(self, key: str, max_age_sec: float = 86400.0) -> Optional[Any]:
        with self._lock:
            try:
                with self._connect() as conn:
                    row = conn.execute("SELECT v, updated_at FROM kv_cache WHERE k=?", (key,)).fetchone()
                if not row:
                    return None
                if time.time() - row[1] > max_age_sec:
                    return None
                return json.loads(row[0])
            except Exception:
                return None

    def log_event(self, provider: str, status: str, detail: str = "") -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT INTO api_audit_log (ts, provider, status, detail) VALUES (?, ?, ?, ?)",
                        (time.time(), provider, status, detail[:400]),
                    )
            except Exception:
                pass

    def add_journal_entry(self, symbol: str, tf: str, side: str, entry: float, sl: float,
                          tp1: float, tp2: float, units: float, score: float, notes: str = "") -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        """INSERT INTO trade_journal
                           (ts, symbol, tf, side, entry, sl, tp1, tp2, units, score, status, pnl_r, notes)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 0.0, ?)""",
                        (time.time(), symbol, tf, side, entry, sl, tp1, tp2, units, score, notes[:300]),
                    )
            except Exception as ex:
                logger.warning("SQLite add_journal_entry failed: %s", ex)

    def get_journal_entries(self, limit: int = 50) -> pd.DataFrame:
        cols = ["id", "ts", "symbol", "tf", "side", "entry", "sl", "tp1", "tp2", "units", "score", "status", "pnl_r", "notes"]
        with self._lock:
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        "SELECT id, ts, symbol, tf, side, entry, sl, tp1, tp2, units, score, status, pnl_r, notes "
                        "FROM trade_journal ORDER BY ts DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                if not rows:
                    return pd.DataFrame(columns=cols)
                df = pd.DataFrame(rows, columns=cols)
                df["time_utc"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M")
                return df
            except Exception:
                return pd.DataFrame(columns=cols)

    def update_journal_status(self, entry_id: int, status: str, pnl_r: float) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE trade_journal SET status=?, pnl_r=? WHERE id=?",
                        (status, float(pnl_r), int(entry_id)),
                    )
            except Exception:
                pass


_mem_cache: Dict[str, Tuple[float, Any]] = {}
_cache_lock = threading.Lock()


def ttl_cached(key: str, ttl: float, fn: Callable[[], Any], allow_stale: bool = True) -> Tuple[Any, bool]:
    """Returns (value, is_stale). Refreshes on expiry; returns stale on transient error if allowed."""
    now = time.time()
    with _cache_lock:
        entry = _mem_cache.get(key)
        if entry and (now - entry[0]) < ttl:
            return entry[1], False
    try:
        val = fn()
        with _cache_lock:
            _mem_cache[key] = (now, val)
        return val, False
    except Exception:
        with _cache_lock:
            entry = _mem_cache.get(key)
        if allow_stale and entry is not None:
            return entry[1], True
        raise


def httpx_get_with_retry(url: str, params: Optional[dict] = None, headers: Optional[dict] = None,
                         timeout: float = 8.0, retries: int = 2) -> httpx.Response:
    """HTTPX GET with exponential backoff and rate-limit (429) handling."""
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                resp = client.get(url, params=params, headers=headers)
                if resp.status_code == 429:
                    wait = min(4.0, 0.8 * (attempt + 1))
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp
        except Exception as ex:
            last_err = ex
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"HTTPX GET failed for {url}: {last_err}")


async def async_fetch_json(client: httpx.AsyncClient, url: str, params: Optional[dict] = None) -> Optional[Any]:
    try:
        r = await client.get(url, params=params, timeout=7.0)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


# =============================================================================
# 3. LIVE MARKET DATA & MULTI-SOURCE CONNECTOR ENGINE
# =============================================================================

class BinanceLiveFeed:
    """
    Persistent background worker for Binance WebSocket (@aggTrade + @bookTicker)
    with automatic reconnect and 1-second REST fallback when WS is silent.
    """

    def __init__(self, symbols: List[str], autostart: bool = True):
        self.symbols = list(dict.fromkeys(symbols))
        self.trades: Dict[str, deque] = {s: deque(maxlen=80000) for s in self.symbols}
        self.quote: Dict[str, Dict[str, Any]] = {s: {} for s in self.symbols}
        self.last: Dict[str, Optional[Tuple[float, float, str]]] = {s: None for s in self.symbols}
        self.lock = threading.Lock()
        self.status: Dict[str, Any] = {
            "ws": "starting",
            "host": "-",
            "msgs": 0,
            "last_msg": 0.0,
            "err": "",
            "reconnects": 0,
            "rest_polls": 0,
        }
        self._started = False
        if autostart:
            self.start()

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        threading.Thread(target=self._ws_loop, daemon=True, name="BinanceWS").start()
        threading.Thread(target=self._rest_fallback_loop, daemon=True, name="BinanceREST").start()
        threading.Thread(target=self._seed_recent_trades, daemon=True, name="BinanceSeed").start()

    def _on_msg(self, raw: str) -> None:
        try:
            j = json.loads(raw)
            d = j.get("data", j)
            s = d.get("s")
            if s not in self.trades:
                return
            now = time.time()
            if d.get("e") == "aggTrade":
                price, qty = float(d["p"]), float(d["q"])
                side = -1 if d["m"] else 1  # m=True => buyer was maker => seller-initiated
                ts = d["T"] / 1000.0
                with self.lock:
                    self.trades[s].append((ts, price, qty, side))
                    self.last[s] = (ts, price, "ws")
            elif "b" in d and "a" in d:
                with self.lock:
                    self.quote[s] = {
                        "bid": float(d["b"]), "ask": float(d["a"]),
                        "bq": float(d["B"]), "aq": float(d["A"]), "ts": now,
                    }
            self.status["msgs"] += 1
            self.status["last_msg"] = now
        except Exception:
            pass

    def _ws_loop(self) -> None:
        if websocket is None:
            self.status["ws"] = "websocket-client missing"
            return
        idx = 0
        streams = "/".join(f"{s.lower()}@aggTrade/{s.lower()}@bookTicker" for s in self.symbols)
        while True:
            host = BINANCE_WS_HOSTS[idx % len(BINANCE_WS_HOSTS)]
            idx += 1
            st_ref = self.status

            def on_open(ws, h=host):
                st_ref.update(ws="connected", host=h, err="")

            def on_error(ws, err):
                st_ref["err"] = str(err)[:180]

            def on_close(ws, code, msg):
                st_ref["ws"] = "disconnected"

            app = websocket.WebSocketApp(
                f"{host}/stream?streams={streams}",
                on_open=on_open,
                on_message=lambda ws, m: self._on_msg(m),
                on_error=on_error,
                on_close=on_close,
            )
            try:
                app.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as ex:
                st_ref["err"] = str(ex)[:180]
            st_ref["ws"] = "reconnecting"
            st_ref["reconnects"] += 1
            time.sleep(min(30, 2 + st_ref["reconnects"]))

    def _rest_fallback_loop(self) -> None:
        while True:
            time.sleep(1.5)
            if time.time() - self.status["last_msg"] < 5.0:
                continue
            try:
                resp = binance_http_get("/api/v3/ticker/price", {
                    "symbols": json.dumps(self.symbols, separators=(",", ":"))
                })
                now = time.time()
                with self.lock:
                    for item in resp:
                        sym = item["symbol"]
                        if sym in self.last:
                            self.last[sym] = (now, float(item["price"]), "rest")
                self.status["rest_polls"] += 1
            except Exception as ex:
                self.status["err"] = str(ex)[:180]

    def _seed_recent_trades(self) -> None:
        for s in self.symbols:
            try:
                arr = binance_http_get("/api/v3/aggTrades", {"symbol": s, "limit": 1000})
                rows = [(a["T"] / 1000.0, float(a["p"]), float(a["q"]), -1 if a["m"] else 1) for a in arr]
                with self.lock:
                    existing = list(self.trades[s])
                    first_ts = existing[0][0] if existing else 1e18
                    seed = [r for r in rows if r[0] < first_ts]
                    self.trades[s].extendleft(reversed(seed))
            except Exception:
                pass

    def get_price(self, sym: str) -> Optional[Tuple[float, float, str]]:
        with self.lock:
            return self.last.get(sym)

    def get_quote(self, sym: str) -> Dict[str, Any]:
        with self.lock:
            return dict(self.quote.get(sym, {}))

    def get_trades_since(self, sym: str, seconds: float) -> List[Tuple[float, float, float, int]]:
        cutoff = time.time() - seconds
        out = []
        with self.lock:
            for t in reversed(self.trades[sym]):
                if t[0] < cutoff:
                    break
                out.append(t)
        out.reverse()
        return out

    def get_tape(self, sym: str, n: int = 20) -> List[Tuple[float, float, float, int]]:
        with self.lock:
            return list(self.trades[sym])[-n:][::-1]

    def get_all_trades(self, sym: str) -> List[Tuple[float, float, float, int]]:
        with self.lock:
            return list(self.trades[sym])

    def flow_window(self, sym: str, seconds: float) -> Dict[str, float]:
        tr = self.get_trades_since(sym, seconds)
        buy = sum(t[2] for t in tr if t[3] > 0)
        sell = sum(t[2] for t in tr if t[3] < 0)
        tot = buy + sell
        return {
            "buy": buy, "sell": sell, "delta": buy - sell,
            "ratio": (buy - sell) / tot if tot > 0 else 0.0, "n": len(tr),
        }




class TickDBLiveFeed:
    """
    TickDB Real-Time WebSocket & REST connector (https://docs.tickdb.ai/en).
    Streams real-time quotes (bid/ask/spread/last_price) for Forex, Metals (XAUUSD, XAGUSD),
    and Crypto when TICKDB_API_KEY is configured.
    """

    def __init__(self, symbols: List[str], autostart: bool = True):
        self.symbols = list(dict.fromkeys(symbols))
        self.api_key = get_secret("TICKDB_API_KEY") or get_secret("MARKET_DATA_API_KEY")
        self.quotes: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.status: Dict[str, Any] = {
            "ws": "unconfigured" if not self.api_key else "starting",
            "msgs": 0,
            "last_msg": 0.0,
            "err": "",
            "reconnects": 0,
        }
        self._started = False
        if autostart and self.api_key:
            self.start()

    def start(self) -> None:
        if self._started or not self.api_key:
            return
        self._started = True
        threading.Thread(target=self._ws_loop, daemon=True, name="TickDBWS").start()

    def _on_msg(self, raw: str) -> None:
        try:
            j = json.loads(raw)
            d = j.get("data", j)
            if isinstance(d, dict) and "symbol" in d:
                sym = str(d["symbol"]).upper()
                now = time.time()
                with self.lock:
                    self.quotes[sym] = {
                        "last": float(d.get("last_price") or d.get("price") or 0.0),
                        "bid": float(d.get("bid_price") or 0.0),
                        "ask": float(d.get("ask_price") or 0.0),
                        "spread": float(d.get("spread") or 0.0),
                        "ts": float(d.get("timestamp") or now * 1000) / 1000.0,
                    }
                self.status["msgs"] += 1
                self.status["last_msg"] = now
        except Exception:
            pass

    def _ws_loop(self) -> None:
        if websocket is None or not self.api_key:
            self.status["ws"] = "unavailable"
            return
        url = f"wss://api.tickdb.ai/v1/realtime?api_key={self.api_key}"
        while True:
            st_ref = self.status

            def on_open(ws):
                st_ref.update(ws="connected", err="")
                sub = {"cmd": "subscribe", "data": {"channel": "ticker", "symbols": self.symbols}}
                ws.send(json.dumps(sub))

            def on_error(ws, err):
                st_ref["err"] = str(err)[:180]

            def on_close(ws, code, msg):
                st_ref["ws"] = "disconnected"

            app = websocket.WebSocketApp(
                url,
                on_open=on_open,
                on_message=lambda ws, m: self._on_msg(m),
                on_error=on_error,
                on_close=on_close,
            )
            try:
                app.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as ex:
                st_ref["err"] = str(ex)[:180]
            st_ref["ws"] = "reconnecting"
            st_ref["reconnects"] += 1
            time.sleep(min(30, 3 + st_ref["reconnects"]))

    def get_quote(self, symbol: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            q = self.quotes.get(symbol.upper())
            return dict(q) if q else None


def fetch_tickdb_ticker(symbols: List[str]) -> Tuple[Dict[str, Dict[str, Any]], SourceProvenance]:
    """REST snapshot from TickDB /v1/market/ticker when TICKDB_API_KEY is configured."""
    api_key = get_secret("TICKDB_API_KEY") or get_secret("MARKET_DATA_API_KEY")
    if not api_key:
        return {}, SourceProvenance(
            "TickDB REST", "TickDB", "https://api.tickdb.ai/v1/market/ticker",
            DataStatus.UNAVAILABLE, "Multi-Asset Ticker", "n/a",
            limitations="TICKDB_API_KEY not configured.",
        )
    url = "https://api.tickdb.ai/v1/market/ticker"

    def _load():
        r = httpx_get_with_retry(
            url, params={"symbols": ",".join(symbols)}, headers={"X-API-Key": api_key}, timeout=6.0
        )
        j = r.json()
        rows = j.get("data", j) if isinstance(j, dict) else j
        out: Dict[str, Dict[str, Any]] = {}
        if isinstance(rows, list):
            for item in rows:
                sym = str(item.get("symbol", "")).upper()
                if sym:
                    out[sym] = item
        return out

    try:
        data, stale = ttl_cached(f"tickdb:{','.join(symbols)}", 5.0, _load)
        return data, SourceProvenance(
            "TickDB REST", "TickDB", url,
            DataStatus.CACHED if stale else DataStatus.LIVE,
            "Real-time Bid/Ask/Last Ticker", "5s",
        )
    except Exception as ex:
        return {}, SourceProvenance("TickDB REST", "TickDB", url, DataStatus.UNAVAILABLE, "Ticker", "5s", error=str(ex))


class OrderBookHeatmapTracker:
    """
    Captures real-time L2 Order Book depth snapshots from Binance (/api/v3/depth)
    to render HeatCharting-style resting liquidity heatmaps (price x time x size).
    """

    def __init__(self, max_snapshots: int = 40):
        self.snapshots: Dict[str, deque] = {}
        self.max_snapshots = max_snapshots
        self.lock = threading.Lock()

    def poll_depth(self, binance_sym: str, bin_size: float) -> Optional[Dict[str, Any]]:
        try:
            raw = binance_http_get("/api/v3/depth", {"symbol": binance_sym, "limit": 100})
            ts = time.time()
            bids = [(float(p), float(q)) for p, q in raw.get("bids", [])]
            asks = [(float(p), float(q)) for p, q in raw.get("asks", [])]
            levels: Dict[float, float] = {}
            for p, q in bids:
                lvl = round(p / bin_size) * bin_size
                levels[lvl] = levels.get(lvl, 0.0) + q
            for p, q in asks:
                lvl = round(p / bin_size) * bin_size
                levels[lvl] = levels.get(lvl, 0.0) + q
            snap = {"ts": ts, "bids": bids[:15], "asks": asks[:15], "levels": levels}
            with self.lock:
                dq = self.snapshots.setdefault(binance_sym, deque(maxlen=self.max_snapshots))
                if not dq or (ts - dq[-1]["ts"]) >= 1.5:
                    dq.append(snap)
            return snap
        except Exception:
            return None

    def get_heatmap_df(self, binance_sym: str) -> Optional[pd.DataFrame]:
        with self.lock:
            dq = list(self.snapshots.get(binance_sym, []))
        if not dq:
            return None
        rows = []
        for s in dq:
            t_lbl = datetime.fromtimestamp(s["ts"], tz=timezone.utc).strftime("%H:%M:%S")
            for lvl, qty in s["levels"].items():
                rows.append({"time": t_lbl, "price": lvl, "size": qty})
        if not rows:
            return None
        return pd.DataFrame(rows).pivot_table(index="price", columns="time", values="size", fill_value=0.0).sort_index()


def binance_http_get(path: str, params: Optional[dict] = None) -> Any:
    last_err = None
    for host in BINANCE_REST_HOSTS:
        try:
            r = httpx_get_with_retry(host + path, params=params, timeout=6.0, retries=1)
            return r.json()
        except Exception as ex:
            last_err = ex
    raise RuntimeError(f"All Binance REST hosts failed: {last_err}")


def fetch_binance_klines(symbol: str, tf: str, limit: int = 500) -> pd.DataFrame:
    raw = binance_http_get("/api/v3/klines", {"symbol": symbol, "interval": tf, "limit": limit})
    df = pd.DataFrame(raw, columns=["t", "open", "high", "low", "close", "volume", "ct", "qv", "n", "tb", "tq", "x"])
    df["time"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume", "tb"):
        df[col] = df[col].astype(float)
    df["delta"] = 2.0 * df["tb"] - df["volume"]  # Real taker-buy minus taker-sell volume
    return df[["time", "open", "high", "low", "close", "volume", "delta"]].reset_index(drop=True)


def fetch_yf_klines(ticker: str, tf: str) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance package not installed")
    interval, period = YF_INTERVAL_MAP[tf]
    h = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    if h is None or h.empty:
        raise RuntimeError(f"Yahoo Finance returned empty data for {ticker}")
    h = h.reset_index()
    tcol = h.columns[0]
    h["time"] = pd.to_datetime(h[tcol], utc=True)
    h = h.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    h = h[["time", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    if tf == "4h":
        h = (
            h.set_index("time")
            .resample("4h")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )
    h["delta"] = np.nan  # Never fabricate delta for Yahoo Finance feeds
    return h.reset_index(drop=True)


def fetch_fred_csv_series(series_id: str) -> pd.DataFrame:
    """Fetch public FRED CSV series (or FRED API if FRED_API_KEY is configured)."""
    fred_key = get_secret("FRED_API_KEY")
    if fred_key:
        url = "https://api.stlouisfed.org/fred/series/observations"
        r = httpx_get_with_retry(url, params={"series_id": series_id, "api_key": fred_key, "file_type": "json"})
        obs = r.json().get("observations", [])
        rows = []
        for o in obs[-400:]:
            try:
                v = float(o["value"])
                rows.append((pd.to_datetime(o["date"], utc=True), v))
            except Exception:
                continue
        df = pd.DataFrame(rows, columns=["time", "close"])
    else:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        r = httpx_get_with_retry(url, timeout=8.0)
        from io import StringIO
        raw = pd.read_csv(StringIO(r.text))
        raw.columns = ["date", "val"]
        raw["val"] = pd.to_numeric(raw["val"], errors="coerce")
        raw = raw.dropna(subset=["val"]).tail(400)
        df = pd.DataFrame({
            "time": pd.to_datetime(raw["date"], utc=True),
            "close": raw["val"].astype(float),
        })
    if df.empty:
        raise RuntimeError(f"FRED series {series_id} returned no valid observations")
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["high"] = np.maximum(df["open"], df["close"])
    df["low"] = np.minimum(df["open"], df["close"])
    df["volume"] = 0.0
    df["delta"] = np.nan
    return df[["time", "open", "high", "low", "close", "volume", "delta"]].reset_index(drop=True)


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean duplicates, sort chronologically, and filter invalid OHLC anomalies."""
    if df is None or df.empty:
        return df
    d = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    d = d[d["close"] > 0].copy()
    d["high"] = np.maximum(d["high"], np.maximum(d["open"], d["close"]))
    d["low"] = np.minimum(d["low"], np.minimum(d["open"], d["close"]))
    return d.reset_index(drop=True)


def get_candles_with_provenance(
    spec: InstrumentSpec, tf: str, db: DatabaseManager, limit: int = 500
) -> Tuple[pd.DataFrame, SourceProvenance]:
    key = f"ohlcv:{spec.symbol}:{tf}"
    ttl = 3.0 if spec.source == "binance" else (25.0 if spec.source == "yf" else 1800.0)
    try:
        if spec.source == "binance":
            df, is_stale = ttl_cached(key, ttl, lambda: validate_ohlcv(fetch_binance_klines(spec.ticker, tf, limit)))
            status = DataStatus.CACHED if is_stale else DataStatus.LIVE
            prov = SourceProvenance(
                component=f"OHLCV ({spec.symbol} {tf})",
                provider="Binance Public API",
                source_url=f"https://api.binance.com/api/v3/klines?symbol={spec.ticker}&interval={tf}",
                status=status,
                data_type="Exchange OHLCV + Taker Buy/Sell Volume",
                refresh_freq="Real-time WS / 3s REST",
                limitations=spec.note,
            )
        elif spec.source == "yf":
            df, is_stale = ttl_cached(key, ttl, lambda: validate_ohlcv(fetch_yf_klines(spec.ticker, tf)))
            status = DataStatus.CACHED if is_stale else DataStatus.DELAYED
            prov = SourceProvenance(
                component=f"OHLCV ({spec.symbol} {tf})",
                provider="Yahoo Finance",
                source_url=f"https://finance.yahoo.com/quote/{spec.ticker}",
                status=status,
                data_type="Polled OHLCV (No Aggressor Volume)",
                refresh_freq="20-30s polled",
                limitations="Delayed feed; no tick-level bid/ask order flow.",
            )
        else:
            df, is_stale = ttl_cached(key, ttl, lambda: validate_ohlcv(fetch_fred_csv_series(spec.ticker)))
            prov = SourceProvenance(
                component=f"Series ({spec.symbol})",
                provider="Federal Reserve Economic Data (FRED)",
                source_url=f"https://fred.stlouisfed.org/series/{spec.ticker}",
                status=DataStatus.CACHED if is_stale else DataStatus.HISTORICAL,
                data_type="Daily Official Yield Series",
                refresh_freq="Daily",
                limitations="Daily close only; intraday timeframes not applicable.",
            )
        db.save_candles(spec.symbol, tf, df)
        return df, prov
    except Exception as ex:
        cached_df = db.load_candles(spec.symbol, tf, limit)
        db.log_event(spec.source, "ERROR", str(ex))
        if cached_df is not None and not cached_df.empty:
            prov = SourceProvenance(
                component=f"OHLCV ({spec.symbol} {tf})",
                provider=spec.source.upper(),
                source_url="",
                status=DataStatus.CACHED,
                data_type="SQLite Fallback Cache",
                refresh_freq="Paused (Upstream Error)",
                limitations="Showing last persisted SQLite candles.",
                error=str(ex),
            )
            return cached_df, prov
        prov = SourceProvenance(
            component=f"OHLCV ({spec.symbol} {tf})",
            provider=spec.source.upper(),
            source_url="",
            status=DataStatus.UNAVAILABLE,
            data_type="None",
            refresh_freq="n/a",
            error=str(ex),
        )
        return pd.DataFrame(), prov


def apply_live_tick(df: pd.DataFrame, price: Optional[float], tf_sec: int, now: Optional[float] = None) -> pd.DataFrame:
    if price is None or df is None or df.empty:
        return df
    d = df.copy()
    now = now or time.time()
    last_open = d["time"].iloc[-1].timestamp()
    if now >= last_open + tf_sec and tf_sec < 2_000_000:
        t = pd.to_datetime(int(now // tf_sec * tf_sec), unit="s", utc=True)
        row = {
            "time": t, "open": float(d["close"].iloc[-1]), "high": price, "low": price,
            "close": price, "volume": 0.0, "delta": 0.0 if d["delta"].notna().any() else np.nan,
        }
        d = pd.concat([d, pd.DataFrame([row])], ignore_index=True)
    else:
        idx = d.index[-1]
        d.loc[idx, "close"] = price
        d.loc[idx, "high"] = max(float(d.loc[idx, "high"]), price)
        d.loc[idx, "low"] = min(float(d.loc[idx, "low"]), price)
    return d


def fetch_macro_snapshot() -> Tuple[Dict[str, Optional[Dict[str, Any]]], SourceProvenance]:
    def _load():
        out: Dict[str, Optional[Dict[str, Any]]] = {}
        if yf is None:
            return out
        for label, tk in MACRO_TICKERS.items():
            try:
                fi = yf.Ticker(tk).fast_info
                last = float(fi["last_price"])
                prev = float(fi["previous_close"])
                out[label] = {"last": last, "prev": prev, "chg": (last / prev - 1.0) * 100.0}
            except Exception:
                out[label] = None
        return out

    try:
        data, stale = ttl_cached("macro_snapshot", 60.0, _load)
        prov = SourceProvenance(
            component="Cross-Asset Macro",
            provider="Yahoo Finance",
            source_url="https://finance.yahoo.com",
            status=DataStatus.CACHED if stale else DataStatus.DELAYED,
            data_type="DXY, US10Y, VIX, GC=F, SPX, WTI",
            refresh_freq="60s",
        )
        return data, prov
    except Exception as ex:
        return {}, SourceProvenance("Cross-Asset Macro", "Yahoo Finance", "", DataStatus.UNAVAILABLE, "Macro", "60s", error=str(ex))


def fetch_treasury_yield_curve() -> Tuple[Dict[str, float], SourceProvenance]:
    """Official US Treasury Daily Par Yield Curve XML feed."""
    ym = datetime.now(timezone.utc).strftime("%Y%m")
    url = f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value_month={ym}"

    def _load():
        r = httpx_get_with_retry(url, timeout=8.0)
        root = ET.fromstring(r.text)
        entries = root.findall(".//{http://www.w3.org/2005/Atom}entry")
        if not entries:
            return {}
        last_entry = entries[-1]
        props = last_entry.find(".//{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}properties")
        if props is None:
            return {}
        out: Dict[str, float] = {}
        mapping = {"BC_2YEAR": "2Y", "BC_5YEAR": "5Y", "BC_10YEAR": "10Y", "BC_30YEAR": "30Y", "NEW_DATE": "DATE"}
        for child in props:
            tag = child.tag.split("}")[-1]
            if tag in mapping and child.text:
                if tag == "NEW_DATE":
                    out["DATE"] = child.text[:10]
                else:
                    out[mapping[tag]] = float(child.text)
        return out

    try:
        data, stale = ttl_cached("treasury_curve", 3600.0, _load)
        return data, SourceProvenance(
            component="US Treasury Yield Curve",
            provider="U.S. Department of the Treasury",
            source_url=url,
            status=DataStatus.CACHED if stale else DataStatus.HISTORICAL,
            data_type="Daily Par Yield Curve XML",
            refresh_freq="Daily",
        )
    except Exception as ex:
        return {}, SourceProvenance("US Treasury Yield Curve", "US Treasury", url, DataStatus.UNAVAILABLE, "XML", "Daily", error=str(ex))


def fetch_coingecko_validation(coin_id: str = "pax-gold") -> Optional[float]:
    try:
        data, _ = ttl_cached(
            f"cg:{coin_id}", 60.0,
            lambda: httpx_get_with_retry(
                "https://api.coingecko.com/api/v3/simple/price",
                params={"ids": coin_id, "vs_currencies": "usd"},
            ).json(),
        )
        return float(data[coin_id]["usd"])
    except Exception:
        return None


def session_info(now: Optional[datetime] = None) -> Tuple[str, str]:
    now = now or datetime.now(timezone.utc)
    h = now.hour + now.minute / 60.0
    active = []
    if h >= 23 or h < 8:
        active.append("Asia")
    if 7 <= h < 16:
        active.append("London")
    if 12 <= h < 21:
        active.append("New York")
    if not active:
        active = ["Rollover / Quiet"]
    if {"London", "New York"} <= set(active):
        tip = "London–NY Overlap: peak institutional liquidity for Gold & FX."
    elif active == ["Asia"] or active == ["Rollover / Quiet"]:
        tip = "Lower liquidity window: watch for range-bound sweeps & wider spreads."
    else:
        tip = "Active regional session."
    return " + ".join(active), tip


def is_market_open(spec: InstrumentSpec, now: Optional[datetime] = None) -> str:
    if spec.category == "Crypto":
        return "OPEN (24/7)"
    now = now or datetime.now(timezone.utc)
    wd = now.weekday()  # 0=Mon, 4=Fri, 5=Sat, 6=Sun
    h = now.hour + now.minute / 60.0
    if wd == 5 or (wd == 4 and h >= 22.0) or (wd == 6 and h < 22.0):
        return "CLOSED (Weekend)"
    if 21.9 <= h <= 22.1:
        return "ROLLOVER"
    return "OPEN"


# =============================================================================
# 4. ADVANCED TECHNICAL ANALYSIS ENGINE
# =============================================================================

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    d = df.copy()
    c, h, l = d["close"], d["high"], d["low"]

    # EMAs & SMAs
    for n in (9, 20, 50, 100, 200):
        d[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    d["sma20"] = c.rolling(20, min_periods=1).mean()
    d["sma50"] = c.rolling(50, min_periods=1).mean()

    # RSI (14)
    delta_c = c.diff()
    up = delta_c.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta_c.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100.0 - 100.0 / (1.0 + up / dn.replace(0, np.nan))

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]

    # ATR (14) & ADX (14)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr_safe = d["atr"].replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    minus_di = 100.0 * pd.Series(minus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # Bollinger Bands (20, 2)
    bb_std = c.rolling(20, min_periods=1).std().fillna(0)
    d["bb_mid"] = d["sma20"]
    d["bb_up"] = d["bb_mid"] + 2.0 * bb_std
    d["bb_dn"] = d["bb_mid"] - 2.0 * bb_std

    # Session VWAP (daily reset)
    tp = (h + l + c) / 3.0
    day = d["time"].dt.floor("D")
    vv = d["volume"].replace(0, np.nan)
    d["vwap"] = (tp * d["volume"]).groupby(day).cumsum() / vv.groupby(day).cumsum()

    # Momentum & Volatility
    d["roc10"] = c.pct_change(10) * 100.0
    d["vol_ann"] = c.pct_change().rolling(20, min_periods=5).std() * np.sqrt(252) * 100.0

    # Cumulative Volume Delta (only meaningful when delta is not NaN)
    d["cvd"] = d["delta"].fillna(0.0).cumsum()
    return d


def compute_pivots_and_fib(d: pd.DataFrame) -> Dict[str, float]:
    if d is None or len(d) < 20:
        return {}
    recent = d.tail(min(100, len(d)))
    hi, lo, cl = float(recent["high"].max()), float(recent["low"].min()), float(recent["close"].iloc[-1])
    p = (hi + lo + cl) / 3.0
    rng = hi - lo
    return {
        "P": p, "R1": 2 * p - lo, "S1": 2 * p - hi,
        "R2": p + rng, "S2": p - rng,
        "swing_hi": hi, "swing_lo": lo,
        "fib_50": lo + 0.5 * rng,
        "fib_618": hi - 0.618 * rng,  # Bullish retracement from high
        "fib_786": hi - 0.786 * rng,
    }


def compute_mtf_bias_matrix(spec: InstrumentSpec, db: DatabaseManager) -> Dict[str, str]:
    """Compute directional bias across multiple timeframes without assuming LTF overrides HTF."""
    tfs = ["15m", "1h", "4h", "1d"] if spec.source != "fred_csv" else ["1d"]
    out: Dict[str, str] = {}
    for tf in tfs:
        df, _ = get_candles_with_provenance(spec, tf, db, limit=220)
        if df is None or len(df) < 55:
            out[tf] = "N/A"
            continue
        ind = compute_indicators(df)
        last = ind.iloc[-1]
        c = float(last["close"])
        e20, e50, e200 = float(last["ema20"]), float(last["ema50"]), float(last["ema200"])
        if c > e50 and e20 > e50 and e50 > e200:
            out[tf] = "BULLISH"
        elif c < e50 and e20 < e50 and e50 < e200:
            out[tf] = "BEARISH"
        elif c > e50:
            out[tf] = "LEAN BULL"
        elif c < e50:
            out[tf] = "LEAN BEAR"
        else:
            out[tf] = "NEUTRAL"
    return out


# =============================================================================
# 5. ICT & SMART MONEY CONCEPTS (SMC) ENGINE
# =============================================================================

@dataclass
class SMCStructure:
    kind: str         # BOS, CHoCH, MSS, FVG_BULL, FVG_BEAR, IFVG, OB_BULL, OB_BEAR, BREAKER, BSL, SSL
    timeframe: str
    price_low: float
    price_high: float
    bar_idx: int
    timestamp: str
    status: str       # CONFIRMED, MITIGATED, INVALIDATED, PROVISIONAL
    invalidation: float


def find_confirmed_swings(d: pd.DataFrame, n: int = 3) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """Confirmed N-bar fractal pivots only (no lookahead / no repainting)."""
    hi, lo = d["high"].values, d["low"].values
    sh, sl = [], []
    for i in range(n, len(d) - n):
        wh = hi[i - n : i + n + 1]
        if hi[i] == wh.max() and int(np.argmax(wh)) == n:
            sh.append((i, float(hi[i])))
        wl = lo[i - n : i + n + 1]
        if lo[i] == wl.min() and int(np.argmin(wl)) == n:
            sl.append((i, float(lo[i])))
    return sh, sl


def label_swings(sh: List[Tuple[int, float]], sl: List[Tuple[int, float]]) -> List[Tuple[int, float, str, str]]:
    out = []
    for lst, kind in ((sh, "H"), (sl, "L")):
        for k, (i, p) in enumerate(lst):
            if k == 0:
                continue
            up = p > lst[k - 1][1]
            lbl = ("HH" if up else "LH") if kind == "H" else ("HL" if up else "LL")
            out.append((i, p, lbl, kind))
    return sorted(out)


def analyze_smc(d: pd.DataFrame, tf: str) -> Dict[str, Any]:
    if d is None or len(d) < 30:
        return {"trend": "range", "structures": [], "swings": [], "fvg_bull": [], "fvg_bear": [],
                "ob_bull": [], "ob_bear": [], "bsl": [], "ssl": [], "sweep": None, "pdh": None, "pdl": None}

    atr = float(d["atr"].iloc[-1]) if not pd.isna(d["atr"].iloc[-1]) else float((d["high"] - d["low"]).mean())
    sh, sl = find_confirmed_swings(d, n=3)
    swings = label_swings(sh, sl)
    closes, highs, lows, opens = d["close"].values, d["high"].values, d["low"].values, d["open"].values
    times = d["time"].dt.strftime("%Y-%m-%d %H:%M").values

    trend = "range"
    if len(sh) >= 2 and len(sl) >= 2:
        hh, hl = sh[-1][1] > sh[-2][1], sl[-1][1] > sl[-2][1]
        trend = "bull" if (hh and hl) else "bear" if (not hh and not hl) else "range"

    # BOS / CHoCH / MSS detection
    struct_event = None
    cands = []
    if sh:
        seg = np.where(closes[sh[-1][0] + 1:] > sh[-1][1])[0]
        if len(seg):
            cands.append((int(sh[-1][0] + 1 + seg[0]), "up", sh[-1]))
    if sl:
        seg = np.where(closes[sl[-1][0] + 1:] < sl[-1][1])[0]
        if len(seg):
            cands.append((int(sl[-1][0] + 1 + seg[0]), "down", sl[-1]))
    if cands:
        b_idx, way, (origin_idx, lv) = max(cands)
        if way == "up":
            kind = "BOS" if trend != "bear" else "CHoCH / MSS"
        else:
            kind = "BOS" if trend != "bull" else "CHoCH / MSS"
        struct_event = {
            "event": f"{kind} {'up' if way == 'up' else 'down'}",
            "bars_ago": len(d) - 1 - b_idx,
            "break_idx": b_idx,
            "origin": origin_idx,
            "level": lv,
        }

    # Fair Value Gaps (FVG) & Inverse FVG (iFVG)
    fvg_bull, fvg_bear, ifvg = [], [], []
    for i in range(2, len(d)):
        if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) > 0.1 * atr:
            lo_z, hi_z = float(highs[i - 2]), float(lows[i])
            mitigated = bool((lows[i + 1:] <= lo_z).any())
            if not mitigated:
                fvg_bull.append((i - 2, lo_z, hi_z))
            elif (closes[i + 1:] < lo_z).any():
                ifvg.append(("iFVG_BEAR", i - 2, lo_z, hi_z))
        if highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) > 0.1 * atr:
            lo_z, hi_z = float(highs[i]), float(lows[i - 2])
            mitigated = bool((highs[i + 1:] >= hi_z).any())
            if not mitigated:
                fvg_bear.append((i - 2, lo_z, hi_z))
            elif (closes[i + 1:] > hi_z).any():
                ifvg.append(("iFVG_BULL", i - 2, lo_z, hi_z))

    # Order Blocks (OB) & Breaker Blocks
    ob_bull, ob_bear, breakers = [], [], []
    start = max(2, len(d) - 100)
    for i in range(start, len(d) - 1):
        rng = highs[i] - lows[i]
        if rng < 1.35 * atr:
            continue
        if closes[i] > opens[i] and (closes[i] - lows[i]) > 0.65 * rng:
            for j in range(i - 1, max(i - 6, 0), -1):
                if closes[j] < opens[j]:
                    if not (closes[i + 1:] < lows[j]).any():
                        ob_bull.append((j, float(lows[j]), float(highs[j])))
                    else:
                        breakers.append(("BREAKER_BEAR", j, float(lows[j]), float(highs[j])))
                    break
        if closes[i] < opens[i] and (highs[i] - closes[i]) > 0.65 * rng:
            for j in range(i - 1, max(i - 6, 0), -1):
                if closes[j] > opens[j]:
                    if not (closes[i + 1:] > highs[j]).any():
                        ob_bear.append((j, float(lows[j]), float(highs[j])))
                    else:
                        breakers.append(("BREAKER_BULL", j, float(lows[j]), float(highs[j])))
                    break

    # Liquidity Levels (BSL, SSL, EQH, EQL, Sweeps)
    bsl = sh[-4:]
    ssl = sl[-4:]
    sweep = None
    for k in range(1, 5):
        idx = len(d) - k
        if idx < 1:
            break
        for s_idx, p in bsl:
            if idx > s_idx and highs[idx] > p and closes[idx] < p:
                sweep = ("bear", p, k - 1)
                break
        if sweep:
            break
        for s_idx, p in ssl:
            if idx > s_idx and lows[idx] < p and closes[idx] > p:
                sweep = ("bull", p, k - 1)
                break
        if sweep:
            break

    eqh = [p for a, (_, p) in enumerate(bsl) for _, q in bsl[a + 1:] if abs(p - q) < 0.12 * atr]
    eql = [p for a, (_, p) in enumerate(ssl) for _, q in ssl[a + 1:] if abs(p - q) < 0.12 * atr]

    # Previous Day High/Low & Daily Open
    d_day = d.assign(_day=d["time"].dt.floor("D"))
    days = d_day["_day"].unique()
    pdh = pdl = daily_open = None
    if len(days) >= 2:
        prev_day = d_day[d_day["_day"] == days[-2]]
        curr_day = d_day[d_day["_day"] == days[-1]]
        pdh, pdl = float(prev_day["high"].max()), float(prev_day["low"].min())
        daily_open = float(curr_day["open"].iloc[0])

    # Premium / Discount Equilibrium
    eq_price = None
    if sh and sl:
        eq_price = (max(p for _, p in sh[-2:]) + min(p for _, p in sl[-2:])) / 2.0

    # Build structured SMC table
    structures: List[SMCStructure] = []
    for idx, lo_z, hi_z in fvg_bull[-4:]:
        structures.append(SMCStructure("FVG_BULL", tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", lo_z))
    for idx, lo_z, hi_z in fvg_bear[-4:]:
        structures.append(SMCStructure("FVG_BEAR", tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", hi_z))
    for idx, lo_z, hi_z in ob_bull[-2:]:
        structures.append(SMCStructure("OB_BULL", tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", lo_z))
    for idx, lo_z, hi_z in ob_bear[-2:]:
        structures.append(SMCStructure("OB_BEAR", tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", hi_z))
    for knd, idx, lo_z, hi_z in breakers[-2:]:
        structures.append(SMCStructure(knd, tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", lo_z if "BULL" in knd else hi_z))

    return {
        "trend": trend,
        "sh": sh,
        "sl": sl,
        "swings": swings,
        "struct": struct_event,
        "fvg_bull": fvg_bull[-4:],
        "fvg_bear": fvg_bear[-4:],
        "ifvg": ifvg[-3:],
        "ob_bull": ob_bull[-2:],
        "ob_bear": ob_bear[-2:],
        "breakers": breakers[-2:],
        "bsl": bsl,
        "ssl": ssl,
        "eqh": eqh,
        "eql": eql,
        "sweep": sweep,
        "pdh": pdh,
        "pdl": pdl,
        "daily_open": daily_open,
        "eq_price": eq_price,
        "structures": structures,
    }


# =============================================================================
# 6. VOLUME PROFILE & ORDER FLOW ENGINE
# =============================================================================

def compute_volume_profile(d: pd.DataFrame, bins: int = 48, window: int = 250) -> Optional[Dict[str, Any]]:
    if d is None or d.empty or d["volume"].sum() <= 0:
        return None
    w = d.tail(window)
    lo, hi = float(w["low"].min()), float(w["high"].max())
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for h_, l_, v_ in zip(w["high"].values, w["low"].values, w["volume"].values):
        a = max(0, int(np.searchsorted(edges, l_, "right") - 1))
        b = min(bins - 1, int(np.searchsorted(edges, h_, "right") - 1))
        vol[a : b + 1] += v_ / max(1, b - a + 1)

    mid = (edges[:-1] + edges[1:]) / 2.0
    poc_idx = int(vol.argmax())
    tot = float(vol.sum())
    if tot <= 0:
        return None
    acc, a, b = float(vol[poc_idx]), poc_idx, poc_idx
    while acc < 0.70 * tot and (a > 0 or b < bins - 1):
        up = vol[b + 1] if b < bins - 1 else -1.0
        dn = vol[a - 1] if a > 0 else -1.0
        if up >= dn:
            b += 1
            acc += float(vol[b])
        else:
            a -= 1
            acc += float(vol[a])

    hvn = [float(mid[i]) for i in range(1, bins - 1)
           if vol[i] > vol[i - 1] and vol[i] >= vol[i + 1] and vol[i] > 0.60 * vol.max() and i != poc_idx][:3]
    lvn = [float(mid[i]) for i in range(1, bins - 1)
           if vol[i] < vol[i - 1] and vol[i] <= vol[i + 1] and vol[i] < 0.35 * vol.max()][:3]

    last_price = float(w["close"].iloc[-1])
    vah, val, poc = float(mid[b]), float(mid[a]), float(mid[poc_idx])
    if val <= last_price <= vah:
        state = "Acceptance inside Value Area (Rotation / Balance)"
    elif last_price > vah:
        state = "Acceptance above VAH (Bullish Imbalance)"
    else:
        state = "Acceptance below VAL (Bearish Imbalance)"

    return {
        "mid": mid, "vol": vol, "poc": poc, "vah": vah, "val": val,
        "hvn": hvn, "lvn": lvn, "step": float(edges[1] - edges[0]), "state": state,
    }


def analyze_order_flow(d: pd.DataFrame, feed_stats: Optional[Dict[str, Dict[str, float]]]) -> Dict[str, Any]:
    res = {"available": False, "pts": 0.0, "ratio10": 0.0, "div": None, "absorb": None, "exhaustion": None}
    if d is None or d.empty or not d["delta"].notna().any():
        return res
    res["available"] = True
    r = d.tail(10)
    vs = float(r["volume"].sum())
    res["ratio10"] = float(r["delta"].sum() / vs) if vs > 0 else 0.0

    w = d.tail(20)
    if len(w) >= 10:
        last3 = w.tail(3)
        prev = w.iloc[:-3]
        if last3["high"].max() >= w["high"].max() and last3["cvd"].max() < prev["cvd"].max():
            res["div"] = "bear"
        elif last3["low"].min() <= w["low"].min() and last3["cvd"].min() > prev["cvd"].min():
            res["div"] = "bull"

    avgv = float(d["volume"].tail(20).mean())
    for k in range(1, 4):
        c = d.iloc[-k]
        atr_c = float(c["atr"]) if not pd.isna(c["atr"]) else 1e-6
        if c["volume"] > 1.5 * avgv and (c["high"] - c["low"]) < 0.75 * atr_c and c["volume"] > 0:
            rt = float(c["delta"] / c["volume"])
            if rt < -0.20:
                res["absorb"] = "bull"
                break
            if rt > 0.20:
                res["absorb"] = "bear"
                break

    pts = float(np.clip(res["ratio10"] * 20.0, -6.0, 6.0))
    if feed_stats and feed_stats.get("60"):
        pts += float(np.clip(feed_stats["60"]["ratio"] * 14.0, -8.0, 8.0))
    pts += {"bull": 4.0, "bear": -4.0}.get(res["div"], 0.0)
    pts += {"bull": 4.0, "bear": -4.0}.get(res["absorb"], 0.0)
    res["pts"] = float(np.clip(pts, -20.0, 20.0))
    return res


def build_footprint(trades: List[Tuple[float, float, float, int]], bin_size: float, minutes: int = 12) -> Optional[pd.DataFrame]:
    if not trades:
        return None
    a = np.array(trades)
    start = (a[-1, 0] // 60) * 60 - (minutes - 1) * 60
    a = a[a[:, 0] >= start]
    if len(a) == 0:
        return None
    df = pd.DataFrame({
        "m": (a[:, 0] // 60 * 60).astype(int),
        "lvl": np.round(a[:, 1] / bin_size) * bin_size,
        "q": a[:, 2],
        "side": a[:, 3].astype(int),
    })
    g = df.groupby(["m", "lvl", "side"])["q"].sum().unstack("side", fill_value=0).reindex(columns=[1, -1], fill_value=0)
    g.columns = ["ask", "bid"]  # ask = buyer-initiated, bid = seller-initiated
    return g.reset_index()


def detect_stacked_imbalances(fp: Optional[pd.DataFrame], bin_size: float, ratio: float = 3.0, run: int = 3) -> List[Tuple[int, str, float, float]]:
    out = []
    if fp is None or fp.empty:
        return out
    for m, g in fp.groupby("m"):
        g = g.sort_values("lvl").reset_index(drop=True)
        buy_f = [False] * len(g)
        sell_f = [False] * len(g)
        for i in range(len(g)):
            if i > 0 and abs(g.lvl[i] - g.lvl[i - 1] - bin_size) < bin_size * 0.15:
                if g.ask[i] > 0 and g.ask[i] >= ratio * max(float(g.bid[i - 1]), 1e-12):
                    buy_f[i] = True
            if i < len(g) - 1 and abs(g.lvl[i + 1] - g.lvl[i] - bin_size) < bin_size * 0.15:
                if g.bid[i] > 0 and g.bid[i] >= ratio * max(float(g.ask[i + 1]), 1e-12):
                    sell_f[i] = True
        for flags, side in ((buy_f, "buy"), (sell_f, "sell")):
            i = 0
            while i < len(flags):
                if flags[i]:
                    j = i
                    while j + 1 < len(flags) and flags[j + 1]:
                        j += 1
                    if j - i + 1 >= run:
                        out.append((int(m), side, float(g.lvl[i]), float(g.lvl[j])))
                    i = j + 1
                else:
                    i += 1
    return out


# =============================================================================
# 7. INSTITUTIONAL POSITIONING (CFTC COT) & OPTIONS GAMMA ENGINE (GEX)
# =============================================================================

def fetch_cftc_cot(spec: InstrumentSpec) -> Tuple[Optional[Dict[str, Any]], SourceProvenance]:
    if not spec.cot_keyword:
        return None, SourceProvenance(
            "CFTC COT", "CFTC Public Reporting", "https://publicreporting.cftc.gov",
            DataStatus.UNAVAILABLE, "Commitment of Traders", "Weekly",
            limitations="No mapped CFTC futures contract for this instrument.",
        )
    ds = spec.cot_dataset or "72hh-3qpy"
    url = f"https://publicreporting.cftc.gov/resource/{ds}.json"
    params = {
        "$where": f"upper(market_and_exchange_names) like '%{spec.cot_keyword.split(' - ')[0].upper()}%'",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": 12,
    }

    def _load():
        r = httpx_get_with_retry(url, params=params, timeout=8.0)
        rows = r.json()
        if not rows:
            return None
        latest = rows[0]
        prev = rows[1] if len(rows) > 1 else latest

        def f(row, k):
            try:
                return float(row.get(k, 0) or 0)
            except Exception:
                return 0.0

        if ds == "72hh-3qpy":
            mm_long = f(latest, "m_money_positions_long_all")
            mm_short = f(latest, "m_money_positions_short_all")
            comm_long = f(latest, "prod_merc_positions_long_all")
            comm_short = f(latest, "prod_merc_positions_short_all")
            prev_mm_net = f(prev, "m_money_positions_long_all") - f(prev, "m_money_positions_short_all")
        else:
            mm_long = f(latest, "noncomm_positions_long_all")
            mm_short = f(latest, "noncomm_positions_short_all")
            comm_long = f(latest, "comm_positions_long_all")
            comm_short = f(latest, "comm_positions_short_all")
            prev_mm_net = f(prev, "noncomm_positions_long_all") - f(prev, "noncomm_positions_short_all")

        mm_net = mm_long - mm_short
        comm_net = comm_long - comm_short
        oi = f(latest, "open_interest_all")
        ls_ratio = mm_long / max(mm_short, 1.0)

        # Historical crowding percentile across fetched window
        nets = []
        for row in rows:
            if ds == "72hh-3qpy":
                nets.append(f(row, "m_money_positions_long_all") - f(row, "m_money_positions_short_all"))
            else:
                nets.append(f(row, "noncomm_positions_long_all") - f(row, "noncomm_positions_short_all"))
        crowding_pct = float(sum(1 for x in nets if x <= mm_net) / max(len(nets), 1) * 100.0)

        return {
            "report_date": str(latest.get("report_date_as_yyyy_mm_dd", ""))[:10],
            "contract": latest.get("market_and_exchange_names", spec.cot_keyword),
            "mm_long": mm_long, "mm_short": mm_short, "mm_net": mm_net,
            "mm_weekly_chg": mm_net - prev_mm_net,
            "comm_long": comm_long, "comm_short": comm_short, "comm_net": comm_net,
            "open_interest": oi, "ls_ratio": ls_ratio, "crowding_pct": crowding_pct,
        }

    try:
        data, stale = ttl_cached(f"cot:{spec.symbol}", 3600.0, _load)
        if not data:
            return None, SourceProvenance("CFTC COT", "CFTC Socrata API", url, DataStatus.UNAVAILABLE, "COT", "Weekly", error="No matching rows")
        return data, SourceProvenance(
            component="Institutional Positioning (COT)",
            provider="CFTC Public Reporting API",
            source_url=url,
            status=DataStatus.CACHED if stale else DataStatus.HISTORICAL,
            data_type="Disaggregated / Legacy Futures COT",
            refresh_freq="Weekly (Tuesday snapshot released Friday 15:30 ET)",
            limitations="Reporting lag of 3+ days; reflects futures positioning only.",
        )
    except Exception as ex:
        return None, SourceProvenance("CFTC COT", "CFTC Socrata API", url, DataStatus.UNAVAILABLE, "COT", "Weekly", error=str(ex))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def compute_options_gamma(spec: InstrumentSpec, spot_price: float) -> Tuple[Optional[Dict[str, Any]], SourceProvenance]:
    """
    Computes Call Wall, Put Wall, Net GEX, and Zero-Gamma / Gamma Flip from real options chains.
    Strictly refuses to substitute equity ETF options (e.g. GLD) for Gold Futures / XAUUSD.
    """
    if not spec.options_ticker or yf is None:
        return None, SourceProvenance(
            component="Options Gamma (GEX)",
            provider="Cboe / Exchange Options",
            source_url="",
            status=DataStatus.UNAVAILABLE,
            data_type="Options Chain Gamma",
            refresh_freq="n/a",
            limitations="Reliable options chain unavailable for this instrument on free feeds (no equity proxy substitution).",
        )

    def _load():
        tk = yf.Ticker(spec.options_ticker)
        exps = tk.options
        if not exps:
            return None
        exp = exps[0]
        chain = tk.option_chain(exp)
        calls, puts = chain.calls.copy(), chain.puts.copy()
        if calls.empty or puts.empty:
            return None

        # Days to expiry
        exp_dt = datetime.strptime(exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        t_years = max(1.0 / 365.0, (exp_dt - datetime.now(timezone.utc)).total_seconds() / (365.0 * 86400.0))

        def bs_gamma(S, K, T, sigma):
            if sigma <= 0 or S <= 0 or K <= 0 or T <= 0:
                return 0.0
            d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
            return _norm_pdf(d1) / (S * sigma * math.sqrt(T))

        strikes: Dict[float, float] = {}
        call_oi = calls.groupby("strike")["openInterest"].sum()
        put_oi = puts.groupby("strike")["openInterest"].sum()
        call_wall = float(call_oi.idxmax()) if not call_oi.empty else spot_price
        put_wall = float(put_oi.idxmax()) if not put_oi.empty else spot_price

        net_gex = 0.0
        for _, r in calls.iterrows():
            oi = float(r.get("openInterest", 0) or 0)
            iv = float(r.get("impliedVolatility", 0.2) or 0.2)
            k = float(r["strike"])
            g = bs_gamma(spot_price, k, t_years, iv) * oi * 100.0 * spot_price
            net_gex += g
            strikes[k] = strikes.get(k, 0.0) + g
        for _, r in puts.iterrows():
            oi = float(r.get("openInterest", 0) or 0)
            iv = float(r.get("impliedVolatility", 0.2) or 0.2)
            k = float(r["strike"])
            g = -bs_gamma(spot_price, k, t_years, iv) * oi * 100.0 * spot_price
            net_gex += g
            strikes[k] = strikes.get(k, 0.0) + g

        sorted_k = sorted(strikes.items())
        gamma_flip = None
        for i in range(1, len(sorted_k)):
            if sorted_k[i - 1][1] * sorted_k[i][1] <= 0:
                gamma_flip = sorted_k[i][0]
                break

        avg_iv = float(pd.concat([calls["impliedVolatility"], puts["impliedVolatility"]]).dropna().median() * 100.0)
        return {
            "expiration": exp,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "gamma_flip": gamma_flip,
            "net_gex": net_gex,
            "regime": "Positive Gamma (Mean-Reverting)" if net_gex >= 0 else "Negative Gamma (Trend / Vol Expansion)",
            "median_iv": avg_iv,
            "strikes": sorted_k,
        }

    try:
        data, stale = ttl_cached(f"gex:{spec.symbol}", 300.0, _load)
        if not data:
            return None, SourceProvenance("Options Gamma (GEX)", "Yahoo Options", "", DataStatus.UNAVAILABLE, "GEX", "5m",
                                          limitations="Options chain returned empty (e.g. COMEX futures options not exposed).")
        return data, SourceProvenance(
            component="Options Gamma (GEX)",
            provider="Yahoo Finance Options Chain",
            source_url=f"https://finance.yahoo.com/quote/{spec.options_ticker}/options",
            status=DataStatus.CACHED if stale else DataStatus.DELAYED,
            data_type="Black-Scholes GEX Estimate from OI & IV",
            refresh_freq="5m",
            limitations="Assumes standard dealer long-call / short-put positioning.",
        )
    except Exception as ex:
        return None, SourceProvenance("Options Gamma (GEX)", "Yahoo Options", "", DataStatus.UNAVAILABLE, "GEX", "5m", error=str(ex))


# =============================================================================
# 8. AUTOMATED NEWS IMPACT ENGINE & ECONOMIC CALENDAR
# =============================================================================

RSS_FEEDS = [
    ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml", "Macro / Bonds / Gold"),
    ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664", "Indices / Macro"),
    ("MarketWatch", "https://feeds.marketwatch.com/marketwatch/topstories/", "Equities / Macro"),
    ("FXStreet / Crypto", "https://cointelegraph.com/rss", "Crypto"),
]


def fetch_economic_calendar() -> Tuple[List[Dict[str, Any]], SourceProvenance]:
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

    def _load():
        r = httpx_get_with_retry(url, timeout=7.0)
        raw = r.json()
        now = datetime.now(timezone.utc)
        events = []
        for e in raw:
            if e.get("impact") not in ("High", "Medium"):
                continue
            try:
                t = datetime.fromisoformat(e["date"]).astimezone(timezone.utc)
            except Exception:
                continue
            events.append({
                "title": e.get("title", ""),
                "country": e.get("country", ""),
                "impact": e.get("impact", ""),
                "time": t,
                "mins": (t - now).total_seconds() / 60.0,
                "forecast": e.get("forecast", "") or "-",
                "previous": e.get("previous", "") or "-",
                "actual": e.get("actual", "") or "-",
            })
        events.sort(key=lambda x: x["time"])
        return events

    try:
        ev, stale = ttl_cached("econ_cal", 600.0, _load)
        return ev, SourceProvenance(
            component="Economic Calendar",
            provider="Forex Factory Public Feed",
            source_url=url,
            status=DataStatus.CACHED if stale else DataStatus.LIVE,
            data_type="Weekly Macro Releases (Actual vs Forecast)",
            refresh_freq="10m",
        )
    except Exception as ex:
        return [], SourceProvenance("Economic Calendar", "Forex Factory", url, DataStatus.UNAVAILABLE, "Calendar", "10m", error=str(ex))


def classify_news_headline(title: str, target_symbol: str) -> Dict[str, Any]:
    tl = title.lower()
    bull_kw = ["rate cut", "dovish", "cooling inflation", "etf inflow", "rally", "surge", "record high", "central bank buy", "safe haven", "opec cut"]
    bear_kw = ["rate hike", "hawkish", "hotter cpi", "sec lawsuit", "crackdown", "selloff", "plunge", "yields surge", "dollar jumps", "liquidation"]
    high_kw = ["fed", "fomc", "cpi", "pce", "nfp", "payroll", "sec", "powell", "opec", "war", "tariff", "treasury"]

    b_hits = sum(1 for k in bull_kw if k in tl)
    s_hits = sum(1 for k in bear_kw if k in tl)
    importance = "High" if any(k in tl for k in high_kw) else "Medium"

    if b_hits > 0 and s_hits > 0:
        direction = "Mixed"
    elif b_hits > s_hits:
        direction = "Bullish"
    elif s_hits > b_hits:
        direction = "Bearish"
    else:
        direction = "Neutral"

    asset = target_symbol
    if any(k in tl for k in ["gold", "bullion", "xau"]):
        asset = "XAUUSD"
    elif any(k in tl for k in ["bitcoin", "btc", "crypto", "sec", "eth", "solana"]):
        asset = "BTCUSD / Crypto"
    elif any(k in tl for k in ["oil", "opec", "crude", "brent", "wti"]):
        asset = "USOIL"
    elif any(k in tl for k in ["fed", "powell", "treasury", "yield", "cpi", "pce", "jobs"]):
        asset = "USD / Gold / Bonds"

    reason = f"Keyword rule match ({direction.lower()} macro/asset catalyst). Headline sentiment does not guarantee price direction."
    conf = 75 if importance == "High" and direction != "Neutral" else 50
    return {"asset": asset, "importance": importance, "direction": direction, "reason": reason, "confidence": conf}


def fetch_news_feed(target_symbol: str) -> Tuple[List[Dict[str, Any]], SourceProvenance]:
    def _load():
        items: List[Dict[str, Any]] = []
        for pub, url, _cat in RSS_FEEDS:
            try:
                r = httpx_get_with_retry(url, timeout=6.0, retries=1)
                soup = BeautifulSoup(r.text, "xml")
                for item in soup.find_all("item")[:8]:
                    title = (item.title.text or "").strip() if item.title else ""
                    link = (item.link.text or "").strip() if item.link else ""
                    pub_date = (item.pubDate.text or "").strip() if item.pubDate else ""
                    if not title:
                        continue
                    cls = classify_news_headline(title, target_symbol)
                    items.append({
                        "Headline": title,
                        "Source": pub,
                        "Published": pub_date[:25] or "Recent",
                        "Affected Asset": cls["asset"],
                        "Importance": cls["importance"],
                        "Direction": cls["direction"],
                        "Reason": cls["reason"],
                        "Confidence": f"{cls['confidence']}%",
                        "Link": link,
                    })
            except Exception:
                continue
        return items[:24]

    try:
        news, stale = ttl_cached(f"rss_news:{target_symbol}", 300.0, _load)
        status = DataStatus.CACHED if stale else (DataStatus.LIVE if news else DataStatus.UNAVAILABLE)
        return news, SourceProvenance(
            component="Financial News RSS",
            provider="Fed / CNBC / MarketWatch / Cointelegraph RSS",
            source_url="Multiple Official RSS Feeds",
            status=status,
            data_type="Verified Headlines + Rule-Based Impact Classification",
            refresh_freq="5m",
            limitations="Finnhub / NewsAPI optional keys add deeper coverage when configured.",
        )
    except Exception as ex:
        return [], SourceProvenance("Financial News RSS", "RSS", "", DataStatus.UNAVAILABLE, "News", "5m", error=str(ex))


# =============================================================================
# 9. STRATEGY, OPPORTUNITY SCANNER, RISK MANAGEMENT & BACKTESTING ENGINE
# =============================================================================

def evaluate_setup(
    spec: InstrumentSpec,
    d: pd.DataFrame,
    smc: Dict[str, Any],
    vp: Optional[Dict[str, Any]],
    flow: Dict[str, Any],
    macro: Dict[str, Any],
    events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic multi-factor institutional confluence model."""
    last = d.iloc[-1]
    price = float(last["close"])
    atr = float(last["atr"]) if not pd.isna(last["atr"]) and last["atr"] > 0 else price * 0.005
    reasons: List[Tuple[float, str]] = []

    def add(pts: float, txt: str):
        reasons.append((float(pts), txt))

    # 1. Trend & EMA Alignment (+-20)
    e20, e50, e200 = float(last["ema20"]), float(last["ema50"]), float(last["ema200"])
    t_pts = (6 if price > e50 else -6) + (6 if e20 > e50 else -6) + (4 if e50 > e200 else -4)
    if len(d) > 6:
        t_pts += 4 if d["ema20"].iloc[-1] > d["ema20"].iloc[-6] else -4
    add(t_pts, f"EMA Stack ({'Bullish' if t_pts > 0 else 'Bearish'}): price vs EMA50/200.")

    # 2. SMC Market Structure (+-22)
    s_pts = 10 if smc["trend"] == "bull" else (-10 if smc["trend"] == "bear" else 0)
    st_ev = smc.get("struct")
    if st_ev and st_ev["bars_ago"] <= 10:
        up = "up" in st_ev["event"]
        s_pts += (12 if "CHoCH" in st_ev["event"] else 10) * (1 if up else -1)
        add(s_pts, f"SMC Structure: {st_ev['event']} ({st_ev['bars_ago']} bars ago).")
    else:
        add(s_pts, f"SMC Sequence: {smc['trend'].upper()}.")

    # 3. Volume Profile & VWAP (+-8)
    v_pts = (4 if price > last["vwap"] else -4) if not pd.isna(last["vwap"]) else 0
    if vp:
        v_pts += 4 if price > vp["poc"] else -4
    add(v_pts, f"Value Control: {'Above' if v_pts > 0 else 'Below' if v_pts < 0 else 'At'} VWAP/POC.")

    # 4. Momentum RSI / ADX (+-6)
    rsi = float(last["rsi"]) if not pd.isna(last["rsi"]) else 50.0
    rp = 6 if 53 <= rsi < 72 else (-6 if 28 < rsi <= 47 else (-5 if rsi >= 78 else (5 if rsi <= 22 else 0)))
    add(rp, f"RSI(14) = {rsi:.1f}.")

    # 5. Institutional Zones: FVG / Order Block (+-12)
    z_pts = 0.0
    near = 0.45 * atr
    for _, lo_z, hi_z in smc["fvg_bull"] + smc["ob_bull"]:
        if lo_z - near <= price <= hi_z + near:
            z_pts += 12.0
            add(12.0, "Price testing Bullish FVG / Order Block demand.")
            break
    for _, lo_z, hi_z in smc["fvg_bear"] + smc["ob_bear"]:
        if lo_z - near <= price <= hi_z + near:
            z_pts -= 12.0
            add(-12.0, "Price testing Bearish FVG / Order Block supply.")
            break

    # 6. Liquidity Sweep (+-12)
    if smc["sweep"]:
        way, lvl, ago = smc["sweep"]
        pts = 12.0 if way == "bull" else -12.0
        add(pts, f"Liquidity Sweep ({ago} bars ago) at {lvl:.{spec.digits}f} -> {way.upper()}.")

    # 7. Real Order Flow (+-20)
    if flow["available"]:
        add(flow["pts"], f"Real Order Flow: delta10={flow['ratio10']*100:+.0f}%, div={flow['div'] or 'none'}, absorb={flow['absorb'] or 'none'}.")

    # 8. Cross-Asset Macro (+-6 for Gold)
    if spec.symbol in ("XAUUSD", "GC=F") and macro:
        m_pts = 0.0
        for mk, sign in (("DXY", -1), ("US10Y", -1)):
            q = macro.get(mk)
            if q and abs(q["chg"]) > 0.05:
                m_pts += sign * np.sign(q["chg"]) * 3.0
        if m_pts != 0:
            add(m_pts, f"Macro Tailwind/Headwind (DXY & US10Y): {m_pts:+.1f}.")

    score = float(np.clip(sum(p for p, _ in reasons), -100.0, 100.0))

    # News Guardrail
    news_risk = None
    for ev in events:
        if ev["country"] == "USD" and ev["impact"] == "High" and -15 <= ev["mins"] <= 30:
            news_risk = f"{ev['title']} ({'in ' + str(int(ev['mins'])) + 'm' if ev['mins'] > 0 else str(abs(int(ev['mins']))) + 'm ago'})"
            break

    decision = "BUY" if score >= 30 else ("SELL" if score <= -30 else "WAIT")
    if news_risk:
        decision = "WAIT"

    # Trade Plan (Entry, SL, TP1, TP2, TP3, Invalidation)
    side_dir = 1 if (decision == "BUY" or (decision == "WAIT" and score >= 0)) else -1
    sl_dist = max(0.9 * atr, min(2.4 * atr, 1.5 * atr))
    if side_dir > 0 and smc["sl"]:
        cand_sl = min(p for _, p in smc["sl"][-2:]) - 0.25 * atr
        if 0.6 * atr <= (price - cand_sl) <= 2.6 * atr:
            sl_dist = price - cand_sl
    elif side_dir < 0 and smc["sh"]:
        cand_sl = max(p for _, p in smc["sh"][-2:]) + 0.25 * atr
        if 0.6 * atr <= (cand_sl - price) <= 2.6 * atr:
            sl_dist = cand_sl - price

    entry = price
    sl = entry - side_dir * sl_dist
    tp1 = entry + side_dir * 1.5 * sl_dist
    tp2 = entry + side_dir * 2.5 * sl_dist
    tp3 = entry + side_dir * 3.5 * sl_dist

    return {
        "symbol": spec.symbol,
        "price": price,
        "atr": atr,
        "score": score,
        "confidence": min(100.0, abs(score)),
        "decision": decision,
        "news_risk": news_risk,
        "reasons": sorted(reasons, key=lambda x: -abs(x[0])),
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "risk_dist": sl_dist,
        "rr1": 1.5,
        "rr2": 2.5,
        "rr3": 3.5,
        "invalidation": f"Close {'below' if side_dir > 0 else 'above'} {sl:.{spec.digits}f}",
    }


def scan_opportunities(
    symbols: List[str], tf: str, db: DatabaseManager, macro: Dict[str, Any], events: List[Dict[str, Any]]
) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        spec = INSTRUMENTS[sym]
        df, prov = get_candles_with_provenance(spec, tf, db, limit=250)
        if df is None or len(df) < 55:
            rows.append({
                "Instrument": sym, "Decision": "NO TRADE", "Score": 0.0,
                "Entry": "-", "Stop Loss": "-", "TP1": "-", "TP2": "-", "R:R": "-",
                "Data Quality": prov.status.value, "Reason": "Insufficient data",
            })
            continue
        ind = compute_indicators(df)
        smc = analyze_smc(ind, tf)
        vp = compute_volume_profile(ind, window=200)
        flow = analyze_order_flow(ind, None)
        ev = evaluate_setup(spec, ind, smc, vp, flow, macro, events)
        dec = ev["decision"] if ev["decision"] in ("BUY", "SELL") else "NO TRADE"
        top_reason = ev["reasons"][0][1] if ev["reasons"] else "-"
        rows.append({
            "Instrument": sym,
            "Decision": dec,
            "Score": round(ev["score"], 1),
            "Entry": f"{ev['entry']:.{spec.digits}f}" if dec != "NO TRADE" else "-",
            "Stop Loss": f"{ev['sl']:.{spec.digits}f}" if dec != "NO TRADE" else "-",
            "TP1": f"{ev['tp1']:.{spec.digits}f}" if dec != "NO TRADE" else "-",
            "TP2": f"{ev['tp2']:.{spec.digits}f}" if dec != "NO TRADE" else "-",
            "R:R": f"1:{ev['rr2']:.1f}" if dec != "NO TRADE" else "-",
            "Data Quality": prov.status.value,
            "Reason": top_reason,
        })
    res = pd.DataFrame(rows)
    if not res.empty:
        res["_abs"] = res["Score"].abs()
        res = res.sort_values("_abs", ascending=False).drop(columns=["_abs"]).reset_index(drop=True)
    return res


def compute_risk_plan(
    balance: float, risk_pct: float, max_daily_loss_pct: float,
    spec: InstrumentSpec, setup: Dict[str, Any]
) -> Dict[str, Any]:
    risk_amt = balance * (risk_pct / 100.0)
    max_daily_amt = balance * (max_daily_loss_pct / 100.0)
    dist = max(setup["risk_dist"], 1e-9)
    units = risk_amt / dist
    lots = units / spec.contract_size if spec.contract_size > 0 else units
    be_price = setup["entry"] + (0.5 * dist if setup["decision"] == "BUY" else -0.5 * dist)
    return {
        "risk_amt": risk_amt,
        "max_daily_amt": max_daily_amt,
        "units": units,
        "lots": lots,
        "breakeven_trigger": be_price,
    }


def run_backtest(
    df: pd.DataFrame, spread_bps: float = 2.0, slippage_bps: float = 1.0,
    is_split: float = 0.7, threshold: float = 30.0
) -> Dict[str, Any]:
    """
    No-lookahead bar-by-bar historical simulation of the EMA+RSI+Structure rule set.
    Separates In-Sample (development) vs Out-of-Sample (validation) metrics.
    """
    if df is None or len(df) < 120:
        return {"error": "Need at least 120 candles for In-Sample / Out-of-Sample backtest."}

    d = compute_indicators(df).reset_index(drop=True)
    split_idx = int(len(d) * is_split)
    cost_pct = (spread_bps + slippage_bps) / 10000.0

    def _sim(start_i: int, end_i: int) -> Dict[str, Any]:
        trades_r: List[float] = []
        i = max(55, start_i)
        while i < end_i - 5:
            row = d.iloc[i]
            c, e20, e50, e200, rsi, atr = (
                float(row["close"]), float(row["ema20"]), float(row["ema50"]),
                float(row["ema200"]), float(row["rsi"]), float(row["atr"]),
            )
            if np.isnan(atr) or atr <= 0 or np.isnan(rsi):
                i += 1
                continue
            score = (15 if c > e50 else -15) + (15 if e20 > e50 else -15) + (10 if e50 > e200 else -10)
            score += 10 if 52 <= rsi <= 70 else (-10 if 30 <= rsi <= 48 else 0)
            if abs(score) < threshold:
                i += 1
                continue

            side = 1 if score > 0 else -1
            entry = c * (1.0 + side * cost_pct)
            sl_d = 1.5 * atr
            sl = entry - side * sl_d
            tp = entry + side * 2.0 * sl_d

            exit_r = 0.0
            j = i + 1
            while j < end_i:
                hi_j, lo_j = float(d.iloc[j]["high"]), float(d.iloc[j]["low"])
                if side > 0:
                    if lo_j <= sl:
                        exit_r = -1.0 - (cost_pct * entry / sl_d)
                        break
                    if hi_j >= tp:
                        exit_r = 2.0 - (cost_pct * entry / sl_d)
                        break
                else:
                    if hi_j >= sl:
                        exit_r = -1.0 - (cost_pct * entry / sl_d)
                        break
                    if lo_j <= tp:
                        exit_r = 2.0 - (cost_pct * entry / sl_d)
                        break
                j += 1
            else:
                exit_r = ((float(d.iloc[end_i - 1]["close"]) - entry) * side) / sl_d
            trades_r.append(exit_r)
            i = j + 1

        if not trades_r:
            return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "expectancy": 0.0,
                    "max_dd_r": 0.0, "sharpe": 0.0, "avg_r": 0.0, "max_win_streak": 0, "max_loss_streak": 0}
        arr = np.array(trades_r)
        wins = arr[arr > 0]
        losses = arr[arr <= 0]
        eq = np.cumsum(arr)
        peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
        dd = float(np.max(peak - eq)) if len(eq) else 0.0
        pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else float(len(wins))
        sharpe = float(arr.mean() / arr.std() * np.sqrt(len(arr))) if arr.std() > 0 else 0.0

        mw = ml = cw = cl = 0
        for r in arr:
            if r > 0:
                cw += 1; cl = 0; mw = max(mw, cw)
            else:
                cl += 1; cw = 0; ml = max(ml, cl)

        return {
            "trades": len(arr),
            "win_rate": float(len(wins) / len(arr) * 100.0),
            "pf": pf,
            "expectancy": float(arr.mean()),
            "avg_r": float(arr.mean()),
            "max_dd_r": dd,
            "sharpe": sharpe,
            "max_win_streak": mw,
            "max_loss_streak": ml,
            "equity_r": eq.tolist(),
        }

    return {"in_sample": _sim(55, split_idx), "out_of_sample": _sim(split_idx, len(d))}


# =============================================================================
# 10. GROQ AI RESEARCH & DECISION ENGINE (openai/gpt-oss-120b)
# =============================================================================

def run_groq_ai_analysis(
    spec: InstrumentSpec,
    tf: str,
    setup: Dict[str, Any],
    smc: Dict[str, Any],
    vp: Optional[Dict[str, Any]],
    flow: Dict[str, Any],
    cot: Optional[Dict[str, Any]],
    gex: Optional[Dict[str, Any]],
    macro: Dict[str, Any],
    news: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    model_name: str = DEFAULT_GROQ_MODEL,
) -> Dict[str, Any]:
    """
    Calls Groq API (openai/gpt-oss-120b) using ONLY verified engine outputs.
    Never fabricates market prices or indicators when API key is missing.
    """
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        return {
            "status": "UNAVAILABLE",
            "error": "GROQ_API_KEY is not configured in Streamlit Secrets or environment variables.",
        }

    context_payload = {
        "instrument": spec.symbol,
        "name": spec.name,
        "timeframe": tf,
        "current_price": setup["price"],
        "atr": round(setup["atr"], spec.digits),
        "deterministic_signal": setup["decision"],
        "deterministic_score": round(setup["score"], 1),
        "entry": round(setup["entry"], spec.digits),
        "stop_loss": round(setup["sl"], spec.digits),
        "take_profits": [round(setup["tp1"], spec.digits), round(setup["tp2"], spec.digits), round(setup["tp3"], spec.digits)],
        "smc_trend": smc["trend"],
        "smc_event": smc.get("struct"),
        "liquidity_sweep": smc.get("sweep"),
        "volume_profile": {
            "poc": round(vp["poc"], spec.digits),
            "vah": round(vp["vah"], spec.digits),
            "val": round(vp["val"], spec.digits),
            "state": vp["state"],
        } if vp else "UNAVAILABLE",
        "order_flow": flow if flow["available"] else "UNAVAILABLE (No real exchange aggressor feed)",
        "cftc_cot": cot if cot else "UNAVAILABLE",
        "options_gex": {k: v for k, v in gex.items() if k != "strikes"} if gex else "UNAVAILABLE",
        "macro_snapshot": macro,
        "upcoming_high_impact_events": [
            {"title": e["title"], "mins_until": round(e["mins"], 1), "forecast": e["forecast"], "previous": e["previous"]}
            for e in events[:5] if e["country"] == "USD"
        ],
        "recent_news_headlines": [n["Headline"] for n in news[:6]],
    }

    system_prompt = (
        "You are an institutional quantitative research analyst. "
        "Analyze ONLY the verified JSON telemetry provided. NEVER invent prices, indicators, news, or institutional trades. "
        "If a field says UNAVAILABLE, state that it is unavailable. Distinguish confirmed facts from interpretation. "
        "Return a valid JSON object with keys: "
        "overall_bias, fundamental_bias, technical_bias, smc_ict_bias, order_flow_bias, "
        "institutional_positioning, gamma_context, key_liquidity_levels, support_resistance, "
        "bullish_evidence, bearish_evidence, conflicting_evidence, trade_opportunity, "
        "entry_conditions, stop_loss_rationale, take_profit_rationale, invalidation_conditions, "
        "news_risk, market_environment, cross_market_relationships, evidence_quality_score (0-100 integer)."
    )

    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(context_payload, default=str)},
                ],
                "temperature": 0.15,
                "max_tokens": 1600,
                "response_format": {"type": "json_object"},
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        parsed["status"] = "OK"
        parsed["model"] = model_name
        parsed["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        return parsed
    except Exception as ex:
        return {"status": "ERROR", "error": str(ex)}




# =============================================================================
# 10B. 8-AGENT AI TRADING DESK (VEMBIT-INSPIRED PIPELINE + GROQ COACH)
# =============================================================================

@dataclass
class DeskAgentReport:
    agent: str
    role: str
    verdict: str   # PASS, VETO, WAIT, READY, INFO
    summary: str


class AITradingDesk:
    """
    8-Agent Institutional AI Trading Desk Pipeline:
      CRAWLER -> SOCIAL -> SCAN -> VET -> SIZE -> RISK -> FILLS -> CHIEF
    Grounded strictly in deterministic engine outputs and optional Groq LLM vetting.
    RISK always retains hard veto authority.
    """

    def run_pipeline(
        self,
        spec: InstrumentSpec,
        tf: str,
        ohlcv_prov: SourceProvenance,
        setup: Dict[str, Any],
        risk_plan: Dict[str, Any],
        news: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
        macro: Dict[str, Any],
        ai_res: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        agents: List[DeskAgentReport] = []

        # 1. CRAWLER
        cal_cnt = len([e for e in events if e["country"] == "USD"])
        agents.append(DeskAgentReport(
            "CRAWLER", "Reads headlines & calendar",
            "PASS" if (news or events) else "WAIT",
            f"{len(news)} verified headlines, {cal_cnt} USD macro events loaded.",
        ))

        # 2. SOCIAL
        bull_n = sum(1 for n in news if n.get("Direction") == "Bullish")
        bear_n = sum(1 for n in news if n.get("Direction") == "Bearish")
        mood = "Bullish" if bull_n > bear_n else ("Bearish" if bear_n > bull_n else "Neutral/Mixed")
        dxy_chg = macro.get("DXY", {}).get("chg") if macro.get("DXY") else None
        mood_detail = f"News mood: {mood} ({bull_n}B/{bear_n}S)" + (f" | DXY {dxy_chg:+.2f}%" if dxy_chg is not None else "")
        agents.append(DeskAgentReport("SOCIAL", "Reads news & macro mood", "INFO", mood_detail))

        # 3. SCAN
        dec = setup["decision"]
        scan_verdict = "PASS" if dec in ("BUY", "SELL") else "WAIT"
        agents.append(DeskAgentReport(
            "SCAN", "Finds technical/SMC/OF setups", scan_verdict,
            f"{spec.symbol} ({tf}) -> {dec} | Confluence Score: {setup['score']:+.1f}/100",
        ))

        # 4. VET
        if ai_res and ai_res.get("status") == "OK":
            eq = ai_res.get("evidence_quality_score", 0)
            vet_v = "PASS" if (dec in ("BUY", "SELL") and int(eq or 0) >= 55) else "WAIT"
            vet_msg = f"Groq ({ai_res.get('model')}) vetted: {ai_res.get('overall_bias', dec)} (Quality {eq}/100)."
        else:
            vet_v = "PASS" if abs(setup["score"]) >= 35 else "WAIT"
            vet_msg = f"Deterministic vet: |score|={abs(setup['score']):.1f} (run Groq Deep Analysis for LLM vet)."
        agents.append(DeskAgentReport("VET", "AI yes/no setup validation", vet_v, vet_msg))

        # 5. SIZE
        agents.append(DeskAgentReport(
            "SIZE", "Sizes ticket & R:R", "PASS" if risk_plan["units"] > 0 else "VETO",
            f"{risk_plan['units']:,.2f} {spec.unit} ({risk_plan['lots']:,.2f} lots) | Risk ${risk_plan['risk_amt']:,.0f} | R:R 1:{setup['rr2']:.1f}",
        ))

        # 6. RISK (Hard Veto Authority)
        veto_reasons = []
        if ohlcv_prov.status == DataStatus.UNAVAILABLE:
            veto_reasons.append("Market data UNAVAILABLE")
        if setup.get("news_risk"):
            veto_reasons.append(f"High-impact news window: {setup['news_risk']}")
        if dec == "WAIT":
            veto_reasons.append(f"Confluence score {setup['score']:+.1f} inside neutral [-30, +30] band")
        if setup["rr1"] < 1.2:
            veto_reasons.append(f"R:R too low ({setup['rr1']:.1f})")

        risk_verdict = "VETO" if veto_reasons else "PASS"
        risk_msg = "VETOED: " + "; ".join(veto_reasons) if veto_reasons else "APPROVED: All risk & news guardrails clear."
        agents.append(DeskAgentReport("RISK", "Hard guardrail & veto gate", risk_verdict, risk_msg))

        # 7. FILLS
        fills_verdict = "READY" if risk_verdict == "PASS" else "WAIT"
        fills_msg = (
            f"Paper ticket ready: {dec} {spec.symbol} @ {setup['entry']:.{spec.digits}f}, SL {setup['sl']:.{spec.digits}f}, TP1 {setup['tp1']:.{spec.digits}f}."
            if risk_verdict == "PASS"
            else "Execution blocked until RISK approves setup (paper journal only)."
        )
        agents.append(DeskAgentReport("FILLS", "Paper ticket execution", fills_verdict, fills_msg))

        # 8. CHIEF
        top_why = setup["reasons"][0][1] if setup["reasons"] else "No dominant driver."
        chief_call = (
            f"{spec.symbol} ({tf}) is trading at {setup['price']:,.{spec.digits}f}. "
            f"Primary driver: {top_why} "
            f"Desk Verdict: {dec if risk_verdict == 'PASS' else 'NO TRADE / WAIT'} — {risk_msg}"
        )
        agents.append(DeskAgentReport("CHIEF", "Writes final desk call", risk_verdict, chief_call))

        return {
            "agents": agents,
            "approved": risk_verdict == "PASS",
            "chief_call": chief_call,
        }


def ask_desk_coach(question: str, spec: InstrumentSpec, tf: str, setup: Dict[str, Any], desk_res: Dict[str, Any], model_name: str) -> str:
    """Plain-English AI Trading Coach grounded in current desk telemetry."""
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        return "GROQ_API_KEY is not configured. Add it to .streamlit/secrets.toml to chat with the AI Desk Coach."
    payload = {
        "instrument": spec.symbol,
        "timeframe": tf,
        "price": setup["price"],
        "decision": setup["decision"],
        "score": round(setup["score"], 1),
        "entry": round(setup["entry"], spec.digits),
        "sl": round(setup["sl"], spec.digits),
        "tp1": round(setup["tp1"], spec.digits),
        "tp2": round(setup["tp2"], spec.digits),
        "desk_approved": desk_res["approved"],
        "chief_call": desk_res["chief_call"],
        "top_reasons": [r[1] for r in setup["reasons"][:4]],
    }
    try:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are the Chief Strategist on an institutional AI trading desk. "
                            "Answer the trader's question concisely using ONLY the verified telemetry JSON. "
                            "Never invent prices or guarantee profits. If desk_approved is false, explain why WAIT/NO TRADE is safer."
                        ),
                    },
                    {"role": "user", "content": f"Telemetry: {json.dumps(payload)}\n\nTrader Question: {question}"},
                ],
                "temperature": 0.2,
                "max_tokens": 600,
            },
            timeout=20.0,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as ex:
        return f"AI Coach error: {ex}"




# =============================================================================
# 10C. METATRADER 5 LIVE BROKER BRIDGE, REVERSAL ENGINE & AUTO-EXECUTION AGENT
# =============================================================================

MT5_TF_MAP: Dict[str, int] = {}
if mt5 is not None:
    MT5_TF_MAP = {
        "1m": mt5.TIMEFRAME_M1,
        "5m": mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
        "30m": mt5.TIMEFRAME_M30,
        "1h": mt5.TIMEFRAME_H1,
        "4h": mt5.TIMEFRAME_H4,
        "1d": mt5.TIMEFRAME_D1,
        "1w": mt5.TIMEFRAME_W1,
    }

MT5_SYMBOL_ALIASES: Dict[str, List[str]] = {
    "XAUUSD": ["XAUUSD", "XAUUSD.p", "XAUUSDm", "GOLD", "XAUUSD.a"],
    "XAGUSD": ["XAGUSD", "XAGUSD.p", "XAGUSDm", "SILVER"],
    "USOIL": ["USOIL", "WTI", "XTIUSD", "USOUSD", "CL-OIL"],
    "EURUSD": ["EURUSD", "EURUSD.p", "EURUSDm"],
    "GBPUSD": ["GBPUSD", "GBPUSD.p", "GBPUSDm"],
    "USDJPY": ["USDJPY", "USDJPY.p", "USDJPYm"],
    "AUDUSD": ["AUDUSD", "AUDUSD.p", "AUDUSDm"],
    "USDCAD": ["USDCAD", "USDCAD.p", "USDCADm"],
    "BTCUSD": ["BTCUSD", "BTCUSD.p", "BTCUSDm"],
    "ETHUSD": ["ETHUSD", "ETHUSD.p", "ETHUSDm"],
}


class MT5Bridge:
    """
    Windows MetaTrader 5 Broker Bridge (VantageMarkets-Demo).
    Never hardcodes credentials; reads MT5_LOGIN, MT5_PASSWORD, MT5_SERVER from secrets/env.
    """

    def __init__(self):
        self.connected = False
        self.last_error = ""
        self.account_info: Dict[str, Any] = {}
        self.resolved_symbols: Dict[str, str] = {}
        self.action_log: deque = deque(maxlen=50)

    def is_available(self) -> bool:
        return mt5 is not None

    def connect(self, login: Optional[int] = None, password: str = "", server: str = "") -> Tuple[bool, str]:
        if mt5 is None:
            self.connected = False
            self.last_error = "MetaTrader5 Python package not installed (Windows MT5 terminal required)."
            return False, self.last_error

        login_val = login or int(get_secret("MT5_LOGIN", "11446482") or 11446482)
        pw_val = password or get_secret("MT5_PASSWORD", "")
        srv_val = server or get_secret("MT5_SERVER", "VantageMarkets-Demo")

        try:
            if pw_val:
                ok = mt5.initialize(login=login_val, password=pw_val, server=srv_val)
            else:
                ok = mt5.initialize()
            if not ok:
                err = mt5.last_error()
                self.connected = False
                self.last_error = f"MT5 initialize failed: {err}"
                return False, self.last_error

            acc = mt5.account_info()
            if acc is None:
                self.connected = False
                self.last_error = "Connected to terminal but account_info() returned None. Please log into MT5."
                return False, self.last_error

            self.account_info = {
                "login": acc.login,
                "server": acc.server,
                "name": acc.name,
                "currency": acc.currency,
                "leverage": acc.leverage,
                "balance": float(acc.balance),
                "equity": float(acc.equity),
                "margin": float(acc.margin),
                "margin_free": float(acc.margin_free),
                "profit": float(acc.profit),
                "trade_allowed": bool(acc.trade_allowed),
                "is_demo": "demo" in str(acc.server).lower(),
            }
            self.connected = True
            self.last_error = ""
            return True, f"Connected: {acc.login} @ {acc.server} (1:{acc.leverage})"
        except Exception as ex:
            self.connected = False
            self.last_error = str(ex)
            return False, self.last_error

    def resolve_symbol(self, base_symbol: str) -> Optional[str]:
        if not self.connected or mt5 is None:
            return None
        if base_symbol in self.resolved_symbols:
            return self.resolved_symbols[base_symbol]
        candidates = MT5_SYMBOL_ALIASES.get(base_symbol, [base_symbol])
        for cand in candidates:
            info = mt5.symbol_info(cand)
            if info is not None:
                if not info.visible:
                    mt5.symbol_select(cand, True)
                self.resolved_symbols[base_symbol] = cand
                return cand
        all_syms = mt5.symbols_get() or []
        for s in all_syms:
            if s.name.upper().startswith(base_symbol.upper()):
                mt5.symbol_select(s.name, True)
                self.resolved_symbols[base_symbol] = s.name
                return s.name
        return None

    def get_live_tick(self, base_symbol: str) -> Optional[Dict[str, Any]]:
        if not self.connected or mt5 is None:
            return None
        sym = self.resolve_symbol(base_symbol)
        if not sym:
            return None
        tk = mt5.symbol_info_tick(sym)
        info = mt5.symbol_info(sym)
        if tk is None or info is None:
            return None
        return {
            "mt5_symbol": sym,
            "bid": float(tk.bid),
            "ask": float(tk.ask),
            "last": float(tk.last) if tk.last > 0 else float((tk.bid + tk.ask) / 2.0),
            "spread_pts": int(info.spread),
            "spread": float(tk.ask - tk.bid),
            "digits": int(info.digits),
            "point": float(info.point),
            "time": float(tk.time),
        }

    def get_rates(self, base_symbol: str, tf: str, count: int = 400) -> Optional[pd.DataFrame]:
        if not self.connected or mt5 is None or tf not in MT5_TF_MAP:
            return None
        sym = self.resolve_symbol(base_symbol)
        if not sym:
            return None
        rates = mt5.copy_rates_from_pos(sym, MT5_TF_MAP[tf], 0, count)
        if rates is None or len(rates) == 0:
            return None
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume"})
        df["delta"] = np.nan  # Broker tick volume is NOT exchange aggressor delta
        return validate_ohlcv(df[["time", "open", "high", "low", "close", "volume", "delta"]])

    def refresh_account(self) -> Dict[str, Any]:
        if not self.connected or mt5 is None:
            return self.account_info
        acc = mt5.account_info()
        if acc:
            self.account_info.update({
                "balance": float(acc.balance),
                "equity": float(acc.equity),
                "margin": float(acc.margin),
                "margin_free": float(acc.margin_free),
                "profit": float(acc.profit),
            })
        return self.account_info

    def get_open_positions(self) -> List[Dict[str, Any]]:
        if not self.connected or mt5 is None:
            return []
        pos_list = mt5.positions_get()
        if not pos_list:
            return []
        out = []
        for p in pos_list:
            out.append({
                "ticket": int(p.ticket),
                "symbol": str(p.symbol),
                "type": "BUY" if p.type == mt5.POSITION_TYPE_BUY else "SELL",
                "volume": float(p.volume),
                "price_open": float(p.price_open),
                "price_current": float(p.price_current),
                "sl": float(p.sl),
                "tp": float(p.tp),
                "profit": float(p.profit),
                "swap": float(p.swap),
                "time": datetime.fromtimestamp(p.time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "comment": str(p.comment),
            })
        return out

    def get_closed_trades(self, days: int = 14) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Returns (profitable_trades, losing_trades) from MT5 deal history."""
        if not self.connected or mt5 is None:
            return [], []
        end_dt = datetime.now(timezone.utc) + timedelta(hours=1)
        start_dt = end_dt - timedelta(days=days)
        deals = mt5.history_deals_get(start_dt, end_dt)
        if not deals:
            return [], []
        wins, losses = [], []
        for d in deals:
            if d.entry != mt5.DEAL_ENTRY_OUT:
                continue
            net_pl = float(d.profit + d.swap + d.commission)
            row = {
                "ticket": int(d.ticket),
                "symbol": str(d.symbol),
                "side": "SELL (Close Buy)" if d.type == mt5.DEAL_TYPE_SELL else "BUY (Close Sell)",
                "volume": float(d.volume),
                "price": float(d.price),
                "net_pl": round(net_pl, 2),
                "time_utc": datetime.fromtimestamp(d.time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "comment": str(d.comment),
            }
            if net_pl > 0:
                wins.append(row)
            elif net_pl < 0:
                losses.append(row)
        wins.reverse()
        losses.reverse()
        return wins, losses

    def calculate_lot_size(self, mt5_sym: str, risk_amt: float, sl_distance: float) -> float:
        if not self.connected or mt5 is None or sl_distance <= 0:
            return 0.01
        info = mt5.symbol_info(mt5_sym)
        if info is None or info.trade_tick_size <= 0 or info.trade_tick_value <= 0:
            return 0.01
        ticks = sl_distance / info.trade_tick_size
        loss_per_lot = ticks * info.trade_tick_value
        if loss_per_lot <= 0:
            return float(info.volume_min)
        raw_lots = risk_amt / loss_per_lot
        step = info.volume_step or 0.01
        lots = math.floor(raw_lots / step) * step
        lots = max(float(info.volume_min), min(float(info.volume_max), lots))
        return round(lots, 2)

    def _filling_mode(self, info: Any) -> int:
        if mt5 is None or info is None:
            return 0
        if info.filling_mode & 1:
            return mt5.ORDER_FILLING_FOK
        if info.filling_mode & 2:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    def send_market_order(self, base_symbol: str, side: str, risk_amt: float,
                          sl: float, tp: float, comment: str = "AI_V3") -> Tuple[bool, str]:
        if not self.connected or mt5 is None:
            return False, "MT5 not connected."
        if not self.account_info.get("is_demo", False):
            return False, "Safety block: automated execution is restricted to Demo accounts."
        sym = self.resolve_symbol(base_symbol)
        if not sym:
            return False, f"Symbol {base_symbol} not found on broker."
        info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if info is None or tick is None:
            return False, "Failed to retrieve broker tick/symbol info."

        order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
        price = float(tick.ask if side == "BUY" else tick.bid)
        sl_dist = abs(price - sl)
        if sl_dist <= 0:
            return False, "Invalid Stop Loss distance."
        lots = self.calculate_lot_size(sym, risk_amt, sl_dist)

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": lots,
            "type": order_type,
            "price": price,
            "sl": round(sl, info.digits),
            "tp": round(tp, info.digits),
            "deviation": 25,
            "magic": 303030,
            "comment": comment[:28],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(info),
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            msg = f"Order rejected: {getattr(res, 'comment', 'None')} (code={getattr(res, 'retcode', -1)})"
            self.action_log.appendleft(f"{datetime.now().strftime('%H:%M:%S')} | ERR | {sym} {side} | {msg}")
            return False, msg
        msg = f"Executed {side} {lots} {sym} @ {res.price} (SL {req['sl']}, TP {req['tp']})"
        self.action_log.appendleft(f"{datetime.now().strftime('%H:%M:%S')} | FILL | {msg}")
        return True, msg

    def modify_sl_tp(self, ticket: int, mt5_sym: str, new_sl: float, new_tp: float) -> Tuple[bool, str]:
        if not self.connected or mt5 is None:
            return False, "MT5 not connected."
        info = mt5.symbol_info(mt5_sym)
        digits = info.digits if info else 2
        req = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(ticket),
            "symbol": mt5_sym,
            "sl": round(new_sl, digits),
            "tp": round(new_tp, digits),
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            return False, f"Modify failed: {getattr(res, 'retcode', -1)}"
        self.action_log.appendleft(f"{datetime.now().strftime('%H:%M:%S')} | PROTECT | #{ticket} SL->{round(new_sl, digits)}")
        return True, "Modified SL/TP"

    def close_position(self, pos: Dict[str, Any], partial_ratio: float = 1.0, reason: str = "AI_EXIT") -> Tuple[bool, str]:
        if not self.connected or mt5 is None:
            return False, "MT5 not connected."
        sym = pos["symbol"]
        info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if info is None or tick is None:
            return False, "No tick for close."
        step = info.volume_step or 0.01
        vol = round(max(info.volume_min, math.floor((pos["volume"] * partial_ratio) / step) * step), 2)
        if partial_ratio >= 0.99:
            vol = pos["volume"]
        close_type = mt5.ORDER_TYPE_SELL if pos["type"] == "BUY" else mt5.ORDER_TYPE_BUY
        price = float(tick.bid if pos["type"] == "BUY" else tick.ask)
        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": vol,
            "type": close_type,
            "position": int(pos["ticket"]),
            "price": price,
            "deviation": 30,
            "magic": 303030,
            "comment": reason[:28],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(info),
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            return False, f"Close failed: {getattr(res, 'retcode', -1)}"
        msg = f"Closed {vol} {sym} (#{pos['ticket']}) @ {res.price} | {reason}"
        self.action_log.appendleft(f"{datetime.now().strftime('%H:%M:%S')} | EXIT | {msg}")
        return True, msg

    def emergency_close_all(self) -> List[str]:
        logs = []
        for p in self.get_open_positions():
            ok, msg = self.close_position(p, 1.0, "EMERGENCY_STOP")
            logs.append(msg)
        return logs


def detect_reversal_signals(d: pd.DataFrame, smc: Dict[str, Any], vp: Optional[Dict[str, Any]], position_side: str) -> Dict[str, Any]:
    """
    Multi-factor reversal & exhaustion detector (requires 2+ independent warnings before flagging HIGH RISK).
    position_side: 'BUY' (checks bearish reversal) or 'SELL' (checks bullish reversal).
    """
    if d is None or len(d) < 20:
        return {"score": 0, "risk": "LOW", "warnings": []}

    last = d.iloc[-1]
    prev = d.iloc[-2]
    rsi = float(last["rsi"]) if not pd.isna(last["rsi"]) else 50.0
    macd_h = float(last["macd_hist"]) if not pd.isna(last["macd_hist"]) else 0.0
    macd_h_prev = float(prev["macd_hist"]) if not pd.isna(prev["macd_hist"]) else 0.0
    price = float(last["close"])

    score = 0
    warnings: List[str] = []
    st_ev = smc.get("struct")
    sweep = smc.get("sweep")

    if position_side == "BUY":
        if st_ev and "down" in st_ev["event"] and st_ev["bars_ago"] <= 5:
            score += 35
            warnings.append(f"Bearish structure break ({st_ev['event']})")
        if rsi >= 68 and macd_h < macd_h_prev:
            score += 25
            warnings.append(f"Momentum exhaustion (RSI {rsi:.0f}, MACD hist rolling over)")
        if sweep and sweep[0] == "bear":
            score += 25
            warnings.append(f"Bearish liquidity sweep above {sweep[1]:.2f}")
        elif float(last["close"]) < float(prev["low"]) and float(last["close"]) < float(last["open"]):
            score += 20
            warnings.append("Bearish engulfing / failed continuation")
        if vp and float(prev["close"]) > vp["vah"] and price < vp["vah"]:
            score += 15
            warnings.append("Failed acceptance above VAH (re-entering Value Area)")
    else:
        if st_ev and "up" in st_ev["event"] and st_ev["bars_ago"] <= 5:
            score += 35
            warnings.append(f"Bullish structure break ({st_ev['event']})")
        if rsi <= 32 and macd_h > macd_h_prev:
            score += 25
            warnings.append(f"Bearish exhaustion (RSI {rsi:.0f}, MACD hist curling up)")
        if sweep and sweep[0] == "bull":
            score += 25
            warnings.append(f"Bullish liquidity sweep below {sweep[1]:.2f}")
        elif float(last["close"]) > float(prev["high"]) and float(last["close"]) > float(last["open"]):
            score += 20
            warnings.append("Bullish engulfing / failed continuation")
        if vp and float(prev["close"]) < vp["val"] and price > vp["val"]:
            score += 15
            warnings.append("Failed acceptance below VAL (re-entering Value Area)")

    risk = "HIGH" if score >= 60 else ("MODERATE" if score >= 35 else "LOW")
    return {"score": min(100, score), "risk": risk, "warnings": warnings}


def manage_open_positions_profit_protection(
    mt5_bridge: MT5Bridge,
    pos: Dict[str, Any],
    df_ind: pd.DataFrame,
    rev_info: Dict[str, Any],
    be_trigger_atr: float = 1.0,
    trail_atr_mult: float = 1.2,
    reversal_exit_threshold: int = 65,
) -> str:
    """
    Protects open MT5 positions:
      1. Closes in profit if multi-factor reversal score >= threshold.
      2. Moves SL to Break-Even once price moves >= be_trigger_atr in favor.
      3. Trails SL using ATR once price moves >= 1.5 * ATR in favor.
    """
    if df_ind is None or df_ind.empty:
        return "Monitoring"
    atr = float(df_ind["atr"].iloc[-1])
    if np.isnan(atr) or atr <= 0:
        return "Monitoring"

    side = pos["type"]
    entry = pos["price_open"]
    curr = pos["price_current"]
    sl = pos["sl"]
    tp = pos["tp"]
    move = (curr - entry) if side == "BUY" else (entry - curr)

    # 1. Reversal Profit Preservation
    if pos["profit"] > 0 and rev_info["score"] >= reversal_exit_threshold:
        ok, _ = mt5_bridge.close_position(pos, 1.0, f"REV_PROTECT_{rev_info['score']}")
        return "Closed on Reversal Warning" if ok else "Reversal Warning (Close Retry)"

    # 2. ATR Trailing Stop (when move >= 1.5 ATR)
    if move >= 1.5 * atr:
        target_sl = (curr - trail_atr_mult * atr) if side == "BUY" else (curr + trail_atr_mult * atr)
        should_update = (sl == 0 or target_sl > sl) if side == "BUY" else (sl == 0 or target_sl < sl)
        if should_update:
            ok, _ = mt5_bridge.modify_sl_tp(pos["ticket"], pos["symbol"], target_sl, tp)
            if ok:
                return "ATR Trailing Updated"
        return "Trailing Active"

    # 3. Break-Even Protection (when move >= 1.0 ATR)
    if move >= be_trigger_atr * atr:
        be_sl = entry + (0.1 * atr if side == "BUY" else -0.1 * atr)
        already_be = (sl >= entry) if side == "BUY" else (0 < sl <= entry)
        if not already_be:
            ok, _ = mt5_bridge.modify_sl_tp(pos["ticket"], pos["symbol"], be_sl, tp)
            if ok:
                return "Moved to Break-Even"
        return "Break-Even Active"

    return "Active (SL/TP Guarded)"


def run_multi_llm_validation(
    spec: InstrumentSpec, tf: str, setup: Dict[str, Any], rev_bull: Dict[str, Any], rev_bear: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Queries two independent Groq LLMs (openai/gpt-oss-120b + llama-3.3-70b-versatile)
    to cross-validate setup validity before automated MT5 execution.
    """
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        return {"consensus": "UNAVAILABLE", "models": {}, "approved": False}

    models = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    payload = {
        "symbol": spec.symbol, "tf": tf, "price": setup["price"],
        "deterministic_decision": setup["decision"], "score": setup["score"],
        "entry": setup["entry"], "sl": setup["sl"], "tp1": setup["tp1"], "tp2": setup["tp2"],
        "reasons": [r[1] for r in setup["reasons"][:5]],
        "bull_reversal_risk": rev_bull, "bear_reversal_risk": rev_bear,
    }
    sys_msg = (
        "You are an institutional risk & execution validator. Return JSON with keys: "
        "verdict ('BUY', 'SELL', or 'WAIT'), confidence (0-100), and reason (1 sentence). "
        "Reject trades if reversal risk is HIGH or evidence is weak."
    )
    results: Dict[str, Any] = {}
    for m in models:
        try:
            r = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": m,
                    "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": json.dumps(payload, default=str)}],
                    "temperature": 0.1, "max_tokens": 300, "response_format": {"type": "json_object"},
                },
                timeout=15.0,
            )
            r.raise_for_status()
            results[m] = json.loads(r.json()["choices"][0]["message"]["content"])
        except Exception as ex:
            results[m] = {"verdict": "ERROR", "confidence": 0, "reason": str(ex)}

    verdicts = [v.get("verdict", "WAIT") for v in results.values()]
    target = setup["decision"]
    agreed = target in ("BUY", "SELL") and all(v == target for v in verdicts)
    return {"consensus": target if agreed else "WAIT / NO CONSENSUS", "models": results, "approved": agreed}


# =============================================================================
# 11. INTERACTIVE PLOTLY CHARTING ENGINE
# =============================================================================

def build_main_chart(
    d: pd.DataFrame,
    spec: InstrumentSpec,
    tf: str,
    tzname: str,
    n_show: int,
    height: int,
    smc: Dict[str, Any],
    vp: Optional[Dict[str, Any]],
    setup: Optional[Dict[str, Any]],
    layers: Dict[str, bool],
    flow_ok: bool,
) -> go.Figure:
    start = max(0, len(d) - n_show)
    v = d.iloc[start:].copy()
    try:
        x = v["time"].dt.tz_convert(tzname).dt.tz_localize(None)
    except Exception:
        x = v["time"].dt.tz_localize(None)

    def tx(i: int):
        idx = max(0, min(len(x) - 1, i - start))
        return x.iloc[idx]

    rows = 3 if flow_ok else 2
    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.025,
        row_heights=[0.64, 0.14, 0.22] if flow_ok else [0.80, 0.20],
        specs=[[{}], [{}], [{"secondary_y": True}]][:rows],
    )

    fig.add_trace(
        go.Candlestick(
            x=x, open=v["open"], high=v["high"], low=v["low"], close=v["close"], name="OHLC",
            increasing_line_color=C_BUY, decreasing_line_color=C_SELL,
            increasing_fillcolor=C_BUY, decreasing_fillcolor=C_SELL,
        ),
        row=1, col=1,
    )

    if layers.get("ema"):
        for col, color, lbl in (("ema9", "#4CC9F0", "EMA9"), ("ema20", "#58A6FF", "EMA20"),
                                ("ema50", C_PURPLE, "EMA50"), ("ema200", "#E6EDF3", "EMA200")):
            fig.add_trace(go.Scatter(x=x, y=v[col], name=lbl, line=dict(width=1.1, color=color)), row=1, col=1)
        if v["vwap"].notna().any():
            fig.add_trace(go.Scatter(x=x, y=v["vwap"], name="VWAP", line=dict(width=1.2, color=C_WARN, dash="dot")), row=1, col=1)

    if layers.get("bb"):
        fig.add_trace(go.Scatter(x=x, y=v["bb_up"], name="BB Upper", line=dict(width=0.9, color=C_MUTED, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=v["bb_dn"], name="BB Lower", line=dict(width=0.9, color=C_MUTED, dash="dash")), row=1, col=1)

    xe = x.iloc[-1]

    def _draw_zone(i: int, lo_z: float, hi_z: float, color: str, label: str):
        if i < start - 40:
            return
        fig.add_shape(type="rect", x0=tx(i), x1=xe, y0=lo_z, y1=hi_z,
                      fillcolor=color, opacity=0.16, line_width=0, row=1, col=1)
        fig.add_annotation(x=xe, y=(lo_z + hi_z) / 2.0, text=label, showarrow=False,
                           xanchor="right", font=dict(size=9, color=C_MUTED), row=1, col=1)

    if layers.get("fvg"):
        for i, lo_z, hi_z in smc["fvg_bull"]:
            _draw_zone(i, lo_z, hi_z, C_BUY, "FVG+")
        for i, lo_z, hi_z in smc["fvg_bear"]:
            _draw_zone(i, lo_z, hi_z, C_SELL, "FVG-")

    if layers.get("ob"):
        for i, lo_z, hi_z in smc["ob_bull"]:
            _draw_zone(i, lo_z, hi_z, "#3B82F6", "OB Demand")
        for i, lo_z, hi_z in smc["ob_bear"]:
            _draw_zone(i, lo_z, hi_z, "#F97316", "OB Supply")

    if layers.get("smc"):
        for i, p, lab, kind in smc["swings"][-10:]:
            if i >= start:
                fig.add_annotation(
                    x=tx(i), y=p, text=lab, showarrow=False,
                    yshift=11 if kind == "H" else -11,
                    font=dict(size=10, color=C_SELL if lab in ("LH", "LL") else C_BUY), row=1, col=1,
                )
        st_ev = smc.get("struct")
        if st_ev and st_ev["break_idx"] >= start:
            fig.add_shape(
                type="line", x0=tx(st_ev["origin"]), x1=tx(st_ev["break_idx"]),
                y0=st_ev["level"], y1=st_ev["level"],
                line=dict(color=C_WARN, width=1.2, dash="dash"), row=1, col=1,
            )
            fig.add_annotation(
                x=tx(st_ev["break_idx"]), y=st_ev["level"], text=st_ev["event"],
                showarrow=False, yshift=10, font=dict(size=10, color=C_WARN), row=1, col=1,
            )

    if layers.get("liq"):
        for i, p in smc["bsl"][-2:]:
            fig.add_shape(type="line", x0=tx(i), x1=xe, y0=p, y1=p,
                          line=dict(color=C_MUTED, width=1, dash="dot"), row=1, col=1)
            fig.add_annotation(x=xe, y=p, text="BSL", showarrow=False, xanchor="right",
                               yshift=8, font=dict(size=9, color=C_MUTED), row=1, col=1)
        for i, p in smc["ssl"][-2:]:
            fig.add_shape(type="line", x0=tx(i), x1=xe, y0=p, y1=p,
                          line=dict(color=C_MUTED, width=1, dash="dot"), row=1, col=1)
            fig.add_annotation(x=xe, y=p, text="SSL", showarrow=False, xanchor="right",
                               yshift=-8, font=dict(size=9, color=C_MUTED), row=1, col=1)
        if smc.get("pdh"):
            fig.add_hline(y=smc["pdh"], line=dict(color="#64748B", width=0.8, dash="dot"), row=1, col=1,
                          annotation_text="PDH", annotation_position="left", annotation_font=dict(size=9, color="#94A3B8"))
        if smc.get("pdl"):
            fig.add_hline(y=smc["pdl"], line=dict(color="#64748B", width=0.8, dash="dot"), row=1, col=1,
                          annotation_text="PDL", annotation_position="left", annotation_font=dict(size=9, color="#94A3B8"))

    if layers.get("vp") and vp:
        for k, col in (("poc", "#E6EDF3"), ("vah", C_INFO), ("val", C_INFO)):
            fig.add_hline(
                y=vp[k], line=dict(color=col, width=1.1, dash="dash" if k == "poc" else "dot"),
                row=1, col=1, annotation_text=k.upper(), annotation_position="left",
                annotation_font=dict(size=10, color=col),
            )

    if layers.get("plan") and setup and setup["decision"] in ("BUY", "SELL"):
        for k, col, lab in (("entry", "#E6EDF3", "ENTRY"), ("sl", C_SELL, "STOP"),
                            ("tp1", C_BUY, "TP1"), ("tp2", C_BUY, "TP2")):
            fig.add_hline(
                y=setup[k], line=dict(color=col, width=1.3), row=1, col=1,
                annotation_text=f"{lab} {setup[k]:.{spec.digits}f}",
                annotation_position="right", annotation_font=dict(size=10, color=col),
            )

    last_price = float(v["close"].iloc[-1])
    fig.add_hline(y=last_price, line=dict(color=C_WARN, width=1, dash="dot"), row=1, col=1)

    vol_colors = np.where(v["close"] >= v["open"], C_BUY, C_SELL)
    fig.add_trace(go.Bar(x=x, y=v["volume"], marker_color=vol_colors, opacity=0.55, name="Volume"), row=2, col=1)

    if flow_ok:
        fig.add_trace(
            go.Bar(x=x, y=v["delta"], marker_color=np.where(v["delta"] >= 0, C_BUY, C_SELL), name="Delta"),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=x, y=v["cvd"] - v["cvd"].iloc[0], name="CVD", line=dict(color=C_WARN, width=1.5)),
            row=3, col=1, secondary_y=True,
        )

    fig.update_layout(
        height=height,
        margin=dict(l=8, r=72, t=8, b=8),
        paper_bgcolor=C_BG,
        plot_bgcolor=C_BG,
        font=dict(color="#C5D0DA", family="IBM Plex Sans"),
        xaxis_rangeslider_visible=False,
        showlegend=False,
        hovermode="x unified",
        dragmode="pan",
        uirevision=f"{spec.symbol}:{tf}",
    )
    fig.update_xaxes(showgrid=False, linecolor=C_BORDER, showspikes=True, spikethickness=1, spikecolor=C_MUTED)
    fig.update_yaxes(gridcolor="#18222D", linecolor=C_BORDER, side="right")
    if flow_ok:
        fig.update_yaxes(showgrid=False, secondary_y=True, row=3, col=1)
    return fig


# =============================================================================
# 12. STREAMLIT INSTITUTIONAL TERMINAL UI
# =============================================================================

@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager(DB_PATH)


@st.cache_resource
def get_live_feed() -> BinanceLiveFeed:
    syms = [s.ticker for s in INSTRUMENTS.values() if s.source == "binance"]
    return BinanceLiveFeed(syms, autostart=True)


@st.cache_resource
def get_tickdb_feed() -> TickDBLiveFeed:
    return TickDBLiveFeed(["XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "BTCUSDT", "ETHUSDT", "SOLUSDT"], autostart=True)


@st.cache_resource
def get_heatmap_tracker() -> OrderBookHeatmapTracker:
    return OrderBookHeatmapTracker(max_snapshots=40)


@st.cache_resource
def get_mt5_bridge() -> MT5Bridge:
    return MT5Bridge()


def inject_css() -> None:
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');
    html, body, [class*="css"] {{ font-family: 'IBM Plex Sans', sans-serif; }}
    .stApp {{ background: {C_BG}; color: {C_TEXT}; }}
    .block-container {{ padding-top: 1rem; padding-bottom: 1rem; max-width: 1750px; }}
    section[data-testid="stSidebar"] {{ background: {C_PANEL}; border-right: 1px solid {C_BORDER}; }}
    .mono {{ font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }}
    .topbar {{
        display:flex; gap:20px; align-items:center; justify-content:space-between; flex-wrap:wrap;
        padding:10px 16px; background:{C_PANEL}; border:1px solid {C_BORDER}; border-radius:6px; margin-bottom:10px;
    }}
    .topbar .k {{ font-size:11px; color:{C_MUTED}; text-transform:uppercase; letter-spacing:0.4px; }}
    .topbar .v {{ font-size:14px; color:{C_TEXT}; font-weight:500; }}
    .topbar .price {{ font-size:28px; line-height:1.1; font-weight:600; }}
    .badge {{ display:inline-block; padding:2px 7px; border-radius:4px; font-size:11px; font-weight:600; }}
    .panel {{ background:{C_PANEL}; border:1px solid {C_BORDER}; border-radius:6px; padding:12px 14px; margin-bottom:10px; }}
    .panel h4 {{ margin:0 0 8px 0; font-size:13px; font-weight:600; color:{C_TEXT}; text-transform:uppercase; letter-spacing:0.5px; }}
    .sigbox {{ border-radius:6px; padding:14px 16px; border:1px solid; margin-bottom:10px; }}
    .sigbox .big {{ font-size:30px; font-weight:700; line-height:1.1; }}
    .lvrow {{ display:flex; justify-content:space-between; padding:4px 0; border-bottom:1px solid {C_BORDER}; font-size:13px; }}
    .lvrow:last-child {{ border-bottom:none; }}
    .why {{ font-size:12.5px; color:#C5D0DA; padding:3px 0; }}
    .why i {{ font-style:normal; font-family:'IBM Plex Mono'; display:inline-block; width:44px; }}
    </style>
    """, unsafe_allow_html=True)


def render_app() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide", initial_sidebar_state="expanded")
    inject_css()

    db = get_db()
    feed = get_live_feed()
    tickdb_feed = get_tickdb_feed()
    heatmap_tracker = get_heatmap_tracker()
    mt5_bridge = get_mt5_bridge()

    # ---------------- LEFT CONTROL PANEL ----------------
    with st.sidebar:
        st.markdown(f"### {APP_TITLE}")
        categories = ["All"] + list(dict.fromkeys(s.category for s in INSTRUMENTS.values()))
        sel_cat = st.selectbox("Market Category", categories, index=0)
        avail_syms = [k for k, v in INSTRUMENTS.items() if sel_cat == "All" or v.category == sel_cat]
        symbol = st.selectbox("Instrument", avail_syms, format_func=lambda k: f"{k} · {INSTRUMENTS[k].name}")
        spec = INSTRUMENTS[symbol]

        tf = st.select_slider("Timeframe", list(TIMEFRAMES.keys()), value="15m")
        auto_refresh = st.checkbox("Auto-Refresh Live Feed", value=True)
        refresh_sec = st.select_slider("Refresh Interval (s)", [1, 2, 3, 5, 10], value=2) if auto_refresh else None

        with st.expander("Chart & Indicator Settings", expanded=False):
            n_show = st.slider("Candles Displayed", 60, 300, 140, 10)
            chart_height = st.slider("Chart Height (px)", 520, 920, 720, 20)
            tzname = st.text_input("Timezone", "UTC")
            layers = {
                "ema": st.checkbox("EMAs (9/20/50/200) & VWAP", True),
                "bb": st.checkbox("Bollinger Bands (20,2)", False),
                "smc": st.checkbox("SMC Structure (HH/HL/BOS/CHoCH)", True),
                "fvg": st.checkbox("Fair Value Gaps (FVG)", True),
                "ob": st.checkbox("Order Blocks (OB)", True),
                "liq": st.checkbox("Liquidity (BSL/SSL/PDH/PDL)", True),
                "vp": st.checkbox("Volume Profile (POC/VAH/VAL)", True),
                "plan": st.checkbox("Entry / SL / TP Lines", True),
            }

        with st.expander("Volume Profile & Order Flow", expanded=False):
            vp_bins = st.slider("VP Bins", 24, 80, 48, 4)
            vp_window = st.slider("VP Window (bars)", 80, 400, 250, 25)
            fp_ratio = st.slider("Footprint Imbalance Ratio", 2.0, 5.0, 3.0, 0.5)

        with st.expander("Risk Management", expanded=False):
            balance = st.number_input("Account Balance ($)", 100.0, 10_000_000.0, 10_000.0, 500.0)
            risk_pct = st.slider("Risk per Trade (%)", 0.25, 3.0, 1.0, 0.25)
            max_daily_loss_pct = st.slider("Max Daily Loss (%)", 1.0, 10.0, 3.0, 0.5)

        with st.expander("AI Configuration (Groq)", expanded=False):
            groq_model = st.text_input("Groq Model", DEFAULT_GROQ_MODEL)
            groq_ok = bool(get_secret("GROQ_API_KEY"))
            st.caption(f"GROQ_API_KEY: {'Configured' if groq_ok else 'Missing (set in secrets/env)'}")

        st.caption(spec.note)

        st.markdown("---")
        st.markdown("**VantageMarkets MT5 Bridge**")
        view_mode = st.radio(
            "Dashboard View",
            ["Live MT5 Execution View", "Full Institutional Terminal"],
            index=0,
            help="Execution View shows only active going trades, profit trades, and loss trades cleanly.",
        )
        mt5_login_in = st.number_input("MT5 Login", value=int(get_secret("MT5_LOGIN", "11446482") or 11446482), step=1)
        mt5_server_in = st.text_input("MT5 Server", value=get_secret("MT5_SERVER", "VantageMarkets-Demo"))
        if st.button("Connect / Sync MT5", use_container_width=True):
            ok_c, msg_c = mt5_bridge.connect(login=int(mt5_login_in), server=mt5_server_in)
            st.toast(msg_c)
        if not mt5_bridge.connected and mt5_bridge.is_available():
            mt5_bridge.connect(login=int(mt5_login_in), server=mt5_server_in)

        auto_exec_enabled = st.checkbox("Enable Auto-Execution (Demo Only)", value=False)
        auto_protect_enabled = st.checkbox("Enable Reversal & Profit Protection", value=True)
        require_dual_llm = st.checkbox("Require Dual-LLM Consensus", value=False)
        max_open_pos = st.slider("Max Simultaneous Trades", 1, 5, 2)
        if st.button("EMERGENCY CLOSE ALL", type="primary", use_container_width=True):
            if mt5_bridge.connected:
                logs = mt5_bridge.emergency_close_all()
                st.warning(f"Emergency Close executed: {len(logs)} positions.")
            else:
                st.error("MT5 not connected.")

    # ---------------- CORE DATA & ENGINE EXECUTION ----------------
    def render_terminal_body():
        provenance_list: List[SourceProvenance] = []
        mt5_rates = mt5_bridge.get_rates(symbol, tf, count=400) if mt5_bridge.connected else None
        mt5_tick = mt5_bridge.get_live_tick(symbol) if mt5_bridge.connected else None

        if mt5_rates is not None and not mt5_rates.empty:
            raw_df = mt5_rates
            ohlcv_prov = SourceProvenance(
                component=f"OHLCV ({symbol} {tf})",
                provider=f"Vantage MT5 ({mt5_bridge.account_info.get('server', 'Demo')})",
                source_url="local://MetaTrader5",
                status=DataStatus.LIVE,
                data_type="Broker OHLCV + Tick Volume",
                refresh_freq="Real-time MT5",
                limitations="Broker tick volume (not centralized exchange aggressor delta).",
            )
        else:
            raw_df, ohlcv_prov = get_candles_with_provenance(spec, tf, db, limit=500)
        provenance_list.append(ohlcv_prov)

        if raw_df is None or raw_df.empty:
            st.error(f"Market data unavailable for {symbol} ({ohlcv_prov.error}).")
            return

        live_tick = feed.get_price(spec.ticker) if spec.source == "binance" else None
        if mt5_tick:
            price = mt5_tick["last"]
            tick_age = max(0.0, time.time() - mt5_tick["time"])
        else:
            price = live_tick[1] if live_tick else float(raw_df["close"].iloc[-1])
            tick_age = (time.time() - live_tick[0]) if live_tick else None

        df = compute_indicators(apply_live_tick(raw_df, price, TIMEFRAMES[tf]))
        flow_ok = bool(df["delta"].notna().any())

        feed_stats = None
        if spec.source == "binance":
            feed_stats = {"60": feed.flow_window(spec.ticker, 60), "300": feed.flow_window(spec.ticker, 300)}

        smc = analyze_smc(df, tf)
        vp = compute_volume_profile(df, bins=vp_bins, window=vp_window)
        flow = analyze_order_flow(df, feed_stats)
        macro, macro_prov = fetch_macro_snapshot()
        provenance_list.append(macro_prov)

        events, cal_prov = fetch_economic_calendar()
        provenance_list.append(cal_prov)

        news, news_prov = fetch_news_feed(symbol)
        provenance_list.append(news_prov)

        cot, cot_prov = fetch_cftc_cot(spec)
        provenance_list.append(cot_prov)

        gex, gex_prov = compute_options_gamma(spec, price)
        provenance_list.append(gex_prov)

        setup = evaluate_setup(spec, df, smc, vp, flow, macro, events)
        risk_plan = compute_risk_plan(balance, risk_pct, max_daily_loss_pct, spec, setup)
        desk_res = AITradingDesk().run_pipeline(
            spec, tf, ohlcv_prov, setup, risk_plan, news, events, macro,
            st.session_state.get(f"ai_res:{symbol}:{tf}"),
        )
        rev_bull = detect_reversal_signals(df, smc, vp, "BUY")
        rev_bear = detect_reversal_signals(df, smc, vp, "SELL")

        # --- MT5 LIVE EXECUTION & PROFIT PROTECTION LOOP ---
        open_positions = mt5_bridge.get_open_positions() if mt5_bridge.connected else []
        wins_closed, losses_closed = mt5_bridge.get_closed_trades(days=14) if mt5_bridge.connected else ([], [])
        acc_info = mt5_bridge.refresh_account() if mt5_bridge.connected else {}

        # Manage open positions (BE, Trailing SL, Reversal Profit Preservation)
        pos_status_map: Dict[int, str] = {}
        if mt5_bridge.connected and auto_protect_enabled:
            for pos in open_positions:
                pos_rev = rev_bull if pos["type"] == "BUY" else rev_bear
                pos_status_map[pos["ticket"]] = manage_open_positions_profit_protection(
                    mt5_bridge, pos, df, pos_rev
                )

        # Automated Entry Execution (Demo Only, guarded by Risk & Optional Dual-LLM)
        if mt5_bridge.connected and auto_exec_enabled and desk_res["approved"]:
            already_open = any(p["symbol"].startswith(symbol) for p in open_positions)
            if len(open_positions) < max_open_pos and not already_open:
                llm_ok = True
                if require_dual_llm:
                    llm_res = run_multi_llm_validation(spec, tf, setup, rev_bull, rev_bear)
                    llm_ok = llm_res["approved"]
                if llm_ok:
                    mt5_bridge.send_market_order(
                        symbol, setup["decision"], risk_plan["risk_amt"],
                        setup["sl"], setup["tp2"], f"AI_{tf}_{int(setup['score'])}"
                    )

        # ---------------- TOP MARKET BAR ----------------
        prev_close = float(df["close"].iloc[-2]) if len(df) > 1 else price
        chg_abs = price - prev_close
        chg_pct = (chg_abs / prev_close * 100.0) if prev_close else 0.0
        chg_col = C_BUY if chg_abs >= 0 else C_SELL

        quote = {"bid": mt5_tick["bid"], "ask": mt5_tick["ask"]} if mt5_tick else (feed.get_quote(spec.ticker) if spec.source == "binance" else {})
        tdb_q = tickdb_feed.get_quote(symbol)
        if not quote and tdb_q and tdb_q.get("bid") and tdb_q.get("ask"):
            quote = {"bid": tdb_q["bid"], "ask": tdb_q["ask"]}
        if tdb_q and tdb_q.get("last") and spec.source != "binance":
            price = float(tdb_q["last"])
        bid_ask_str = f"{quote['bid']:.{spec.digits}f} / {quote['ask']:.{spec.digits}f}" if quote else "N/A"
        spread_str = f"{(quote['ask'] - quote['bid']):.{spec.digits}f}" if quote else "N/A"
        sess, sess_tip = session_info()
        mkt_state = is_market_open(spec)

        status_badge_color = {
            DataStatus.LIVE: C_BUY, DataStatus.DELAYED: C_WARN, DataStatus.CACHED: C_INFO,
            DataStatus.HISTORICAL: C_PURPLE, DataStatus.ESTIMATED: C_WARN, DataStatus.UNAVAILABLE: C_SELL,
        }[ohlcv_prov.status]

        st.markdown(f"""
        <div class="topbar">
            <div>
                <div class="k">{APP_TITLE} · {mkt_state}</div>
                <div class="price mono" style="color:{chg_col}">{symbol} {price:,.{spec.digits}f}</div>
            </div>
            <div><div class="k">Bar Change</div><div class="v mono" style="color:{chg_col}">{chg_abs:+.{spec.digits}f} ({chg_pct:+.2f}%)</div></div>
            <div><div class="k">Bid / Ask (Spread)</div><div class="v mono">{bid_ask_str} ({spread_str})</div></div>
            <div><div class="k">Session (UTC)</div><div class="v">{sess}</div></div>
            <div><div class="k">Timeframe</div><div class="v mono">{tf}</div></div>
            <div><div class="k">Feed Status</div><div class="v"><span class="badge" style="background:{status_badge_color}22;color:{status_badge_color};border:1px solid {status_badge_color}">{ohlcv_prov.status.value}</span></div></div>
            <div><div class="k">Updated</div><div class="v mono">{datetime.now().strftime('%H:%M:%S')}{' · ' + f'{tick_age:.1f}s' if tick_age is not None else ''}</div></div>
        </div>
        """, unsafe_allow_html=True)

        # ---------------- LIVE MT5 EXECUTION DASHBOARD ----------------
        if mt5_bridge.connected:
            st.success(
                f"MT5 CONNECTED: Login {acc_info.get('login')} | {acc_info.get('server')} | "
                f"Leverage 1:{acc_info.get('leverage')} | Balance ${acc_info.get('balance', 0):,.2f} | "
                f"Equity ${acc_info.get('equity', 0):,.2f}"
            )
        else:
            st.warning(f"MT5 Status: {mt5_bridge.last_error or 'Not connected yet — run on Windows PC with VantageMarkets-Demo MT5 logged in.'}")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("OPEN TRADES", len(open_positions))
        k2.metric("FLOATING P/L", f"${acc_info.get('profit', 0.0):+,.2f}" if mt5_bridge.connected else "—")
        k3.metric("PROFIT TRADES (14D)", len(wins_closed))
        k4.metric("LOSS TRADES (14D)", len(losses_closed))

        st.markdown("**Currently Going Trades (Live MT5 Positions)**")
        if open_positions:
            pos_rows = []
            for p in open_positions:
                r_info = rev_bull if p["type"] == "BUY" else rev_bear
                pos_rows.append({
                    "Ticket": p["ticket"],
                    "Symbol": p["symbol"],
                    "Direction": p["type"],
                    "Lots": p["volume"],
                    "Entry": p["price_open"],
                    "Current": p["price_current"],
                    "SL": p["sl"],
                    "TP": p["tp"],
                    "Floating P/L ($)": round(p["profit"], 2),
                    "Reversal Risk": f"{r_info['risk']} ({r_info['score']}/100)",
                    "Protection": pos_status_map.get(p["ticket"], "Active"),
                })
            st.dataframe(pd.DataFrame(pos_rows), hide_index=True, use_container_width=True)
        else:
            st.info("No open trades currently running on MT5.")

        c_win, c_loss = st.columns(2)
        with c_win:
            st.markdown("**Profitable Closed Trades**")
            if wins_closed:
                st.dataframe(pd.DataFrame(wins_closed[:15]), hide_index=True, use_container_width=True)
            else:
                st.caption("No profitable closed trades in window.")
        with c_loss:
            st.markdown("**Losing Closed Trades**")
            if losses_closed:
                st.dataframe(pd.DataFrame(losses_closed[:15]), hide_index=True, use_container_width=True)
            else:
                st.caption("No losing closed trades in window.")

        if view_mode == "Live MT5 Execution View":
            with st.expander(f"Live Chart, Reversal Radar & Multi-LLM Agent ({symbol} {tf})", expanded=False):
                st.write(f"**Bull Reversal Risk:** {rev_bull['risk']} ({rev_bull['score']}/100) — {', '.join(rev_bull['warnings']) or 'None'}")
                st.write(f"**Bear Reversal Risk:** {rev_bear['risk']} ({rev_bear['score']}/100) — {', '.join(rev_bear['warnings']) or 'None'}")
                st.plotly_chart(build_main_chart(df, spec, tf, tzname, n_show, 520, smc, vp, setup, layers, flow_ok), use_container_width=True)
            return

        # ---------------- CENTRAL CHART & RIGHT INTELLIGENCE PANEL ----------------
        col_chart, col_right = st.columns([3.0, 1.3], gap="medium")

        with col_chart:
            fig = build_main_chart(df, spec, tf, tzname, n_show, chart_height, smc, vp, setup, layers, flow_ok)
            st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "scrollZoom": True})

        with col_right:
            dec = setup["decision"]
            dec_col = C_BUY if dec == "BUY" else (C_SELL if dec == "SELL" else C_WARN)
            st.markdown(f"""
            <div class="sigbox" style="border-color:{dec_col};background:{dec_col}18">
                <div class="k" style="font-size:11px;color:{C_MUTED}">DETERMINISTIC ENGINE DECISION · {symbol} ({tf})</div>
                <div class="big" style="color:{dec_col}">{dec}</div>
                <div style="font-size:13px;color:#C5D0DA;margin-top:4px">
                    Score: <b class="mono">{setup['score']:+.1f}/100</b> · Evidence Quality: <b class="mono">{setup['confidence']:.0f}%</b>
                </div>
                {f"<div style='font-size:12px;color:{C_WARN};margin-top:4px'>News Guardrail: {setup['news_risk']}</div>" if setup['news_risk'] else ""}
            </div>
            """, unsafe_allow_html=True)

            # Intelligence Summary Card
            poc_str = f"{vp['poc']:.{spec.digits}f}" if vp else "N/A"
            cvd_str = f"{df['cvd'].iloc[-1]:+,.1f}" if flow_ok else "UNAVAILABLE"
            cot_str = f"MM Net {cot['mm_net']:+,.0f} ({cot['crowding_pct']:.0f}%ile)" if cot else "UNAVAILABLE"
            gex_str = f"CW {gex['call_wall']:,.0f} / PW {gex['put_wall']:,.0f}" if gex else "UNAVAILABLE"

            st.markdown(f"""
            <div class="panel">
                <h4>Market Intelligence</h4>
                <div class="lvrow"><span>Technical / SMC Bias</span><span class="mono">{smc['trend'].upper()}</span></div>
                <div class="lvrow"><span>Order Flow / CVD</span><span class="mono">{cvd_str}</span></div>
                <div class="lvrow"><span>Volume POC</span><span class="mono">{poc_str}</span></div>
                <div class="lvrow"><span>CFTC COT (Lag 3d+)</span><span class="mono">{cot_str}</span></div>
                <div class="lvrow"><span>Options GEX</span><span class="mono">{gex_str}</span></div>
                <div class="lvrow"><span>Session</span><span>{sess}</span></div>
            </div>
            """, unsafe_allow_html=True)

            # Trade Plan & Risk Card
            st.markdown(f"""
            <div class="panel">
                <h4>Trade Plan & Risk ({risk_pct:.2f}% = ${risk_plan['risk_amt']:,.0f})</h4>
                <div class="lvrow"><span>Entry ({dec})</span><span class="mono">{setup['entry']:.{spec.digits}f}</span></div>
                <div class="lvrow"><span>Stop Loss</span><span class="mono" style="color:{C_SELL}">{setup['sl']:.{spec.digits}f}</span></div>
                <div class="lvrow"><span>TP1 / TP2 / TP3</span><span class="mono" style="color:{C_BUY}">{setup['tp1']:.{spec.digits}f} / {setup['tp2']:.{spec.digits}f} / {setup['tp3']:.{spec.digits}f}</span></div>
                <div class="lvrow"><span>Position Size</span><span class="mono">{risk_plan['units']:,.2f} {spec.unit} ({risk_plan['lots']:,.2f} lots)</span></div>
                <div class="lvrow"><span>Max Daily Loss</span><span class="mono">${risk_plan['max_daily_amt']:,.0f} ({max_daily_loss_pct:.1f}%)</span></div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("Log Current Setup to Trade Journal", use_container_width=True):
                db.add_journal_entry(
                    symbol, tf, setup["decision"], setup["entry"], setup["sl"],
                    setup["tp1"], setup["tp2"], risk_plan["units"], setup["score"],
                    f"Confluence {setup['confidence']:.0f}% | {setup['invalidation']}",
                )
                st.toast(f"Logged {symbol} {setup['decision']} setup to SQLite Trade Journal.")

            why_html = "".join(
                f"<div class='why'><i style='color:{C_BUY if p > 0 else (C_SELL if p < 0 else C_MUTED)}'>{p:+.0f}</i>{txt}</div>"
                for p, txt in setup["reasons"]
            )
            st.markdown(f"<div class='panel'><h4>Scoring Breakdown</h4>{why_html}</div>", unsafe_allow_html=True)

        # ---------------- BOTTOM MULTI-TAB TERMINAL ----------------
        t_desk, t_scan, t_flow, t_heat, t_vp_smc, t_ai_news, t_cot_gex, t_bt, t_journal, t_health = st.tabs([
            "AI Trading Desk (8 Agents)",
            "Opportunity Scanner",
            "Order Flow & Footprint",
            "Liquidity Heatmap & Depth",
            "Volume Profile & SMC/MTF",
            "AI Research & News Impact",
            "CFTC COT & Options GEX",
            "Backtest & Performance",
            "Journal & External Workspaces",
            "System Health & Data Authenticity",
        ])

        with t_desk:
            st.markdown("**8-Agent AI Trading Desk Pipeline (CRAWLER · SOCIAL · SCAN · VET · SIZE · RISK · FILLS · CHIEF)**")
            st.info(f"**CHIEF CALL:** {desk_res['chief_call']}")
            cols_a = st.columns(4)
            for idx, ag in enumerate(desk_res["agents"]):
                v_col = C_BUY if ag.verdict in ("PASS", "READY") else (C_SELL if ag.verdict == "VETO" else C_WARN)
                with cols_a[idx % 4]:
                    st.markdown(
                        f"<div class='panel' style='border-left:3px solid {v_col}'>"
                        f"<div style='display:flex;justify-content:space-between'>"
                        f"<b>{ag.agent}</b><span class='badge' style='background:{v_col}22;color:{v_col}'>{ag.verdict}</span></div>"
                        f"<div style='font-size:11px;color:{C_MUTED};margin-bottom:4px'>{ag.role}</div>"
                        f"<div style='font-size:12.5px'>{ag.summary}</div></div>",
                        unsafe_allow_html=True,
                    )
            c_q, c_btn = st.columns([4, 1])
            with c_q:
                coach_q = st.text_input("Ask the AI Desk Coach (plain English)", placeholder=f"Should I trade {symbol} right now?", key=f"coach_q:{symbol}")
            with c_btn:
                st.write("")
                st.write("")
                ask_clicked = st.button("Ask Coach", use_container_width=True)
            if ask_clicked and coach_q.strip():
                with st.spinner("Consulting Chief Strategist..."):
                    st.session_state[f"coach_ans:{symbol}"] = ask_desk_coach(coach_q.strip(), spec, tf, setup, desk_res, groq_model)
            if st.session_state.get(f"coach_ans:{symbol}"):
                st.markdown(f"**AI Desk Coach:** {st.session_state[f'coach_ans:{symbol}']}")

        with t_scan:
            st.markdown("**Multi-Asset Opportunity Scanner — What to Trade Now?**")
            scan_list = ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "USOIL", "BTCUSD", "ETHUSD", "SOLUSD", "SPX"]
            scan_df = scan_opportunities(scan_list, tf, db, macro, events)
            st.dataframe(scan_df, hide_index=True, use_container_width=True)
            st.caption("Returns NO TRADE when deterministic confluence score is between -30 and +30 or when high-impact USD news is imminent.")

        with t_flow:
            if not flow_ok:
                st.info(f"{symbol} is sourced from {ohlcv_prov.provider} ({ohlcv_prov.status.value}). Genuine trade-level aggressor order flow is UNAVAILABLE.")
            else:
                c1, c2, c3, c4 = st.columns(4)
                w60 = feed_stats["60"] if feed_stats else {"buy": 0, "sell": 0, "delta": 0}
                w300 = feed_stats["300"] if feed_stats else {"delta": 0}
                c1.metric("Aggressive Buys (60s)", f"{w60['buy']:,.2f}")
                c2.metric("Aggressive Sells (60s)", f"{w60['sell']:,.2f}")
                c3.metric("Net Delta (60s)", f"{w60['delta']:+,.2f}")
                c4.metric("Net Delta (5m)", f"{w300['delta']:+,.2f}")

                col_fp, col_tape = st.columns([2.2, 1.0])
                with col_fp:
                    fp = build_footprint(feed.get_all_trades(spec.ticker), spec.fp_bin, minutes=12)
                    if fp is None:
                        st.info("Collecting live WebSocket trades for Bid x Ask footprint...")
                    else:
                        piv_d = fp.assign(d=fp["ask"] - fp["bid"]).pivot(index="lvl", columns="m", values="d").sort_index()
                        piv_a = fp.pivot(index="lvl", columns="m", values="ask").reindex(piv_d.index)
                        piv_b = fp.pivot(index="lvl", columns="m", values="bid").reindex(piv_d.index)
                        txt = [[("" if pd.isna(piv_a.iat[r, c]) else f"{piv_b.iat[r, c]:.1f}×{piv_a.iat[r, c]:.1f}")
                                for c in range(piv_d.shape[1])] for r in range(piv_d.shape[0])]
                        cols = [pd.to_datetime(c, unit="s", utc=True).strftime("%H:%M") for c in piv_d.columns]
                        lim = float(np.nanmax(np.abs(piv_d.values))) or 1.0
                        fp_fig = go.Figure(go.Heatmap(
                            z=piv_d.values, x=cols, y=piv_d.index, text=txt, texttemplate="%{text}",
                            textfont=dict(size=9), colorscale=[[0, C_SELL], [0.5, C_BG], [1, C_BUY]],
                            zmin=-lim, zmax=lim, showscale=False, xgap=1, ygap=1,
                        ))
                        fp_fig.update_layout(height=420, margin=dict(l=8, r=8, t=8, b=8),
                                             paper_bgcolor=C_BG, plot_bgcolor=C_BG, font=dict(color=C_TEXT),
                                             xaxis=dict(type="category"), yaxis=dict(side="right"))
                        st.plotly_chart(fp_fig, use_container_width=True, config={"displaylogo": False})
                        imbs = detect_stacked_imbalances(fp, spec.fp_bin, ratio=fp_ratio, run=3)
                        if imbs:
                            for m_ts, side, lo_i, hi_i in imbs[-4:]:
                                t_s = pd.to_datetime(m_ts, unit="s", utc=True).strftime("%H:%M")
                                st.write(f"Stacked **{side.upper()}** imbalance at {t_s} UTC: {lo_i:.{spec.digits}f} – {hi_i:.{spec.digits}f}")
                with col_tape:
                    st.markdown("**Live Trade Tape (Real Aggressor)**")
                    tape_rows = [
                        (datetime.fromtimestamp(t[0], tz=timezone.utc).strftime("%H:%M:%S"),
                         f"{t[1]:.{spec.digits}f}", f"{t[2]:.4f}", "BUY" if t[3] > 0 else "SELL")
                        for t in feed.get_tape(spec.ticker, 16)
                    ]
                    if tape_rows:
                        st.dataframe(pd.DataFrame(tape_rows, columns=["UTC", "Price", "Size", "Aggressor"]),
                                     hide_index=True, use_container_width=True)


        with t_heat:
            st.markdown("**Real-Time L2 Order Book & Resting Liquidity Heatmap (HeatCharting-Style)**")
            if spec.source != "binance":
                st.info(f"L2 resting order book heatmap requires exchange depth (live for XAUUSD/PAXGUSDT, BTCUSD, ETHUSD, SOLUSD). Current instrument {symbol} uses {ohlcv_prov.provider}.")
            else:
                snap = heatmap_tracker.poll_depth(spec.ticker, spec.fp_bin)
                hm_df = heatmap_tracker.get_heatmap_df(spec.ticker)
                c_hm, c_dom = st.columns([2.2, 1.0])
                with c_hm:
                    if hm_df is not None and not hm_df.empty:
                        hm_fig = go.Figure(go.Heatmap(
                            z=hm_df.values, x=list(hm_df.columns), y=list(hm_df.index),
                            colorscale="Viridis", colorbar=dict(title="Resting Qty"),
                        ))
                        hm_fig.add_hline(y=price, line=dict(color=C_WARN, width=1.5, dash="dot"), annotation_text="LAST")
                        hm_fig.update_layout(
                            height=420, margin=dict(l=8, r=8, t=8, b=8),
                            paper_bgcolor=C_BG, plot_bgcolor=C_BG, font=dict(color=C_TEXT),
                            yaxis=dict(side="right"),
                        )
                        st.plotly_chart(hm_fig, use_container_width=True, config={"displaylogo": False})
                        st.caption("Brighter bands show resting limit-order concentrations over time. Builds as live depth snapshots arrive.")
                    else:
                        st.info("Collecting initial L2 depth snapshots...")
                with c_dom:
                    if snap:
                        st.markdown("**Top Resting Asks & Bids**")
                        asks_df = pd.DataFrame(snap["asks"][:8][::-1], columns=["Ask Price", "Size"])
                        bids_df = pd.DataFrame(snap["bids"][:8], columns=["Bid Price", "Size"])
                        st.dataframe(asks_df, hide_index=True, use_container_width=True)
                        st.dataframe(bids_df, hide_index=True, use_container_width=True)

        with t_vp_smc:
            c_vp, c_smc = st.columns([1.2, 1.3])
            with c_vp:
                st.markdown("**Volume Profile & Value Migration**")
                if vp:
                    vp_fig = go.Figure(go.Bar(y=vp["mid"], x=vp["vol"], orientation="h", marker_color="#4C6A85", width=vp["step"] * 0.9))
                    for k, clr in (("poc", C_TEXT), ("vah", C_INFO), ("val", C_INFO)):
                        vp_fig.add_hline(y=vp[k], line=dict(color=clr, dash="dash"), annotation_text=k.upper())
                    vp_fig.add_hline(y=price, line=dict(color=C_WARN, dash="dot"))
                    vp_fig.update_layout(height=360, margin=dict(l=8, r=8, t=8, b=8),
                                         paper_bgcolor=C_BG, plot_bgcolor=C_BG, font=dict(color=C_TEXT), yaxis=dict(side="right"))
                    st.plotly_chart(vp_fig, use_container_width=True, config={"displaylogo": False})
                    st.write(f"**State:** {vp['state']}")
                    st.write(f"**HVN:** {', '.join(f'{x:.{spec.digits}f}' for x in vp['hvn']) or '-'} | **LVN:** {', '.join(f'{x:.{spec.digits}f}' for x in vp['lvn']) or '-'}")
            with c_smc:
                st.markdown("**Multi-Timeframe Bias Matrix**")
                mtf = compute_mtf_bias_matrix(spec, db)
                st.dataframe(pd.DataFrame([mtf]), hide_index=True, use_container_width=True)
                st.markdown("**Confirmed SMC / ICT Structures**")
                if smc["structures"]:
                    st.dataframe(pd.DataFrame([asdict(s) for s in smc["structures"]]), hide_index=True, use_container_width=True)
                else:
                    st.info("No active unmitigated FVG/OB structures in current window.")

        with t_ai_news:
            col_ai, col_news = st.columns([1.15, 1.35])
            with col_ai:
                st.markdown(f"**AI Trading & Research Agent (`{groq_model}`)**")
                if st.button("Run Groq AI Deep Analysis", type="primary"):
                    with st.spinner("Querying Groq API..."):
                        st.session_state[f"ai_res:{symbol}:{tf}"] = run_groq_ai_analysis(
                            spec, tf, setup, smc, vp, flow, cot, gex, macro, news, events, groq_model
                        )
                ai_res = st.session_state.get(f"ai_res:{symbol}:{tf}")
                if ai_res:
                    if ai_res.get("status") == "OK":
                        st.success(f"Generated {ai_res.get('timestamp')} · Evidence Quality: {ai_res.get('evidence_quality_score', 'N/A')}/100")
                        for k in ("overall_bias", "fundamental_bias", "technical_bias", "smc_ict_bias",
                                  "order_flow_bias", "trade_opportunity", "bullish_evidence", "bearish_evidence",
                                  "conflicting_evidence", "invalidation_conditions", "news_risk"):
                            if k in ai_res:
                                st.markdown(f"**{k.replace('_', ' ').title()}:** {ai_res[k]}")
                    else:
                        st.warning(f"AI Agent status: {ai_res.get('status')} — {ai_res.get('error')}")
                else:
                    st.info("Click 'Run Groq AI Deep Analysis' to synthesize all deterministic engines via Groq (prevents rate-limit/latency bottlenecks on live chart ticks).")

            with col_news:
                st.markdown("**Automated News Impact Engine**")
                if news:
                    st.dataframe(pd.DataFrame(news), hide_index=True, use_container_width=True,
                                 column_config={"Link": st.column_config.LinkColumn("Source Link")})
                else:
                    st.info("No RSS news items retrieved.")
                if events:
                    st.markdown("**High & Medium Impact Economic Calendar (UTC)**")
                    ev_df = pd.DataFrame([{
                        "Event": e["title"], "CCY": e["country"], "Impact": e["impact"],
                        "UTC": e["time"].strftime("%a %H:%M"),
                        "Actual": e["actual"], "Forecast": e["forecast"], "Prev": e["previous"],
                    } for e in events[:12]])
                    st.dataframe(ev_df, hide_index=True, use_container_width=True)

        with t_cot_gex:
            c_cot, c_gex = st.columns(2)
            with c_cot:
                st.markdown("**CFTC Commitments of Traders (Institutional Positioning)**")
                if cot:
                    st.write(f"**Contract:** {cot['contract']} · **Report Date:** {cot['report_date']} (Weekly Lagged)")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Managed Money Net", f"{cot['mm_net']:+,.0f}", f"{cot['mm_weekly_chg']:+,.0f} WoW")
                    m2.metric("Commercials Net", f"{cot['comm_net']:+,.0f}")
                    m3.metric("Open Interest", f"{cot['open_interest']:,.0f}")
                    st.write(f"**Long/Short Ratio:** {cot['ls_ratio']:.2f} · **12-Week Crowding Percentile:** {cot['crowding_pct']:.0f}%")
                else:
                    st.info(f"CFTC COT: {cot_prov.status.value} — {cot_prov.limitations or cot_prov.error}")
            with c_gex:
                st.markdown("**Options Gamma Exposure (GEX)**")
                if gex:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Call Wall", f"{gex['call_wall']:,.2f}")
                    m2.metric("Put Wall", f"{gex['put_wall']:,.2f}")
                    m3.metric("Gamma Flip", f"{gex['gamma_flip']:,.2f}" if gex["gamma_flip"] else "N/A")
                    st.write(f"**Regime:** {gex['regime']} · **Expiry:** {gex['expiration']} · **Median IV:** {gex['median_iv']:.1f}%")
                else:
                    st.warning(f"Options Gamma: {gex_prov.status.value} — {gex_prov.limitations or gex_prov.error}")

        with t_bt:
            st.markdown("**No-Lookahead Strategy Backtest (In-Sample 70% vs Out-of-Sample 30%)**")
            bt_spread = st.number_input("Assumed Spread (bps)", 0.0, 50.0, 2.0, 0.5)
            bt_slip = st.number_input("Assumed Slippage (bps)", 0.0, 50.0, 1.0, 0.5)
            bt = run_backtest(df, spread_bps=bt_spread, slippage_bps=bt_slip)
            if "error" in bt:
                st.info(bt["error"])
            else:
                b1, b2 = st.columns(2)
                for col_box, lbl, m in ((b1, "In-Sample (Development)", bt["in_sample"]),
                                        (b2, "Out-of-Sample (Validation)", bt["out_of_sample"])):
                    with col_box:
                        st.markdown(f"**{lbl}**")
                        st.write(f"Trades: **{m['trades']}** | Win Rate: **{m['win_rate']:.1f}%** | Profit Factor: **{m['pf']:.2f}**")
                        st.write(f"Expectancy: **{m['expectancy']:+.2f}R** | Max DD: **{m['max_dd_r']:.2f}R** | Sharpe: **{m['sharpe']:.2f}**")
                        st.write(f"Max Win/Loss Streak: **{m['max_win_streak']} / {m['max_loss_streak']}**")


        with t_journal:
            col_j, col_ext = st.columns([1.4, 1.2])
            with col_j:
                st.markdown("**SQLite Trade Journal & Paper Execution Log**")
                j_df = db.get_journal_entries(50)
                if j_df.empty:
                    st.info("No logged setups yet. Click 'Log Current Setup to Trade Journal' in the right panel.")
                else:
                    closed = j_df[j_df["status"].isin(["WIN", "LOSS", "BE"])]
                    if not closed.empty:
                        wr = (closed["pnl_r"] > 0).mean() * 100.0
                        tot_r = closed["pnl_r"].sum()
                        st.write(f"**Closed Trades:** {len(closed)} | **Win Rate:** {wr:.1f}% | **Net R:** {tot_r:+.2f}R")
                    st.dataframe(
                        j_df[["id", "time_utc", "symbol", "tf", "side", "entry", "sl", "tp1", "score", "status", "pnl_r"]],
                        hide_index=True, use_container_width=True,
                    )
                    with st.expander("Update Journal Entry Status"):
                        eid = st.number_input("Entry ID", min_value=1, step=1, value=int(j_df["id"].iloc[0]))
                        new_st = st.selectbox("Status", ["OPEN", "WIN", "LOSS", "BE"])
                        new_r = st.number_input("Realized R-Multiple", -5.0, 20.0, 0.0, 0.5)
                        if st.button("Update Entry"):
                            db.update_journal_status(int(eid), new_st, float(new_r))
                            st.success(f"Updated Entry #{int(eid)} -> {new_st} ({new_r:+.2f}R)")

            with col_ext:
                st.markdown("**External Connected Workspaces**")
                hc_sym = "XAUUSDT" if symbol == "XAUUSD" else (spec.ticker if spec.source == "binance" else "BTCUSDT")
                hc_url = f"https://heatcharting.com/chart/{hc_sym}"
                tf_url = "https://tradfye.com/terminal"
                tf_pw_set = bool(get_secret("TRADFYE_PASSWORD"))
                st.link_button(f"Open HeatCharting ({hc_sym})", hc_url, use_container_width=True)
                st.link_button("Open Tradfye Terminal", tf_url, use_container_width=True)
                st.link_button("Open Vembit AI Desk", "https://vembit.com/", use_container_width=True)
                st.caption(
                    f"Tradfye credentials: {'TRADFYE_PASSWORD configured in secrets' if tf_pw_set else 'Set TRADFYE_PASSWORD in .streamlit/secrets.toml (never hardcode in app.py)'}. "
                    "Both platforms require browser sign-in and do not expose public REST APIs."
                )
                embed_ext = st.checkbox("Attempt Inline Workspace Embed (if browser allows)", value=False)
                if embed_ext:
                    target_embed = st.radio("Workspace", ["HeatCharting", "Tradfye Terminal"], horizontal=True)
                    components.iframe(hc_url if target_embed == "HeatCharting" else tf_url, height=480, scrolling=True)

        with t_health:
            st.markdown("**Data Authenticity, Provenance & System Health**")
            st.write(f"**Binance WebSocket:** `{feed.status['ws']}` ({feed.status['host']}) · Msgs: `{feed.status['msgs']:,}` · Reconnects: `{feed.status['reconnects']}` · REST Polls: `{feed.status['rest_polls']}`")
            st.write(f"**TickDB WebSocket:** `{tickdb_feed.status['ws']}` · Msgs: `{tickdb_feed.status['msgs']:,}` · Reconnects: `{tickdb_feed.status['reconnects']}`")
            prov_rows = [{
                "Component": p.component, "Provider": p.provider, "Status": p.status.value,
                "Type": p.data_type, "Refresh": p.refresh_freq, "Age": p.age_str(),
                "Limitations / Error": p.error or p.limitations, "Source URL": p.source_url,
            } for p in provenance_list]
            st.dataframe(pd.DataFrame(prov_rows), hide_index=True, use_container_width=True)

            t_curve, t_prov = fetch_treasury_yield_curve()
            if t_curve:
                st.write(f"**US Treasury Yield Curve ({t_curve.get('DATE', '')}):** 2Y={t_curve.get('2Y', '-')}% · 5Y={t_curve.get('5Y', '-')}% · 10Y={t_curve.get('10Y', '-')}% · 30Y={t_curve.get('30Y', '-')}%")

    if refresh_sec:
        st.fragment(run_every=refresh_sec)(render_terminal_body)()
    else:
        render_terminal_body()


if __name__ == "__main__":
    render_app()
