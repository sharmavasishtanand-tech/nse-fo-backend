import os
import math
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="NSE F&O Dynamic Scanner Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)

UPSTOX_ACCESS_TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()

# Broad basket of liquid NSE F&O indices & stocks with Upstox instrument keys
WATCHLIST = [
    {"symbol": "NIFTY 50", "key": "NSE_INDEX|Nifty 50", "lot": 75, "step": 50},
    {"symbol": "BANKNIFTY", "key": "NSE_INDEX|Nifty Bank", "lot": 30, "step": 100},
    {"symbol": "FINNIFTY", "key": "NSE_INDEX|Nifty Fin Service", "lot": 65, "step": 50},
    {"symbol": "RELIANCE", "key": "NSE_EQ|INE002A01018", "lot": 500, "step": 20},
    {"symbol": "HDFCBANK", "key": "NSE_EQ|INE040A01034", "lot": 550, "step": 20},
    {"symbol": "ICICIBANK", "key": "NSE_EQ|INE090A01021", "lot": 700, "step": 10},
    {"symbol": "INFY", "key": "NSE_EQ|INE009A01021", "lot": 400, "step": 20},
    {"symbol": "TCS", "key": "NSE_EQ|INE467B01029", "lot": 175, "step": 50},
    {"symbol": "SBIN", "key": "NSE_EQ|INE062A01020", "lot": 750, "step": 10},
    {"symbol": "TATAMOTORS", "key": "NSE_EQ|INE155A01022", "lot": 550, "step": 10},
    {"symbol": "AXISBANK", "key": "NSE_EQ|INE238A01034", "lot": 625, "step": 10},
    {"symbol": "KOTAKBANK", "key": "NSE_EQ|INE237A01028", "lot": 400, "step": 20},
    {"symbol": "BHARTIARTL", "key": "NSE_EQ|INE397D01024", "lot": 475, "step": 20},
    {"symbol": "LT", "key": "NSE_EQ|INE018A01030", "lot": 150, "step": 50},
    {"symbol": "ITC", "key": "NSE_EQ|INE154A01025", "lot": 1600, "step": 5},
    {"symbol": "MARUTI", "key": "NSE_EQ|INE585B01010", "lot": 50, "step": 100},
    {"symbol": "M&M", "key": "NSE_EQ|INE101A01026", "lot": 350, "step": 20},
    {"symbol": "SUNPHARMA", "key": "NSE_EQ|INE044A01036", "lot": 350, "step": 20},
    {"symbol": "BAJFINANCE", "key": "NSE_EQ|INE296A01024", "lot": 125, "step": 100},
    {"symbol": "WIPRO", "key": "NSE_EQ|INE075A01022", "lot": 1500, "step": 5},
    {"symbol": "HCLTECH", "key": "NSE_EQ|INE860A01027", "lot": 350, "step": 20},
    {"symbol": "TATASTEEL", "key": "NSE_EQ|INE081A01020", "lot": 5500, "step": 2},
    {"symbol": "HINDALCO", "key": "NSE_EQ|INE038A01020", "lot": 1400, "step": 10},
    {"symbol": "ADANIENT", "key": "NSE_EQ|INE423A01024", "lot": 300, "step": 50},
    {"symbol": "NTPC", "key": "NSE_EQ|INE733E01010", "lot": 1500, "step": 5},
]


def get_next_expiries() -> Dict[str, str]:
    now = datetime.now()
    days_until_thu = (3 - now.weekday()) % 7 or 7
    weekly = now + timedelta(days=days_until_thu)

    # Last Thursday of current or next month
    if now.month == 12:
        last_day = datetime(now.year + 1, 1, 1) - timedelta(days=1)
    else:
        last_day = datetime(now.year, now.month + 1, 1) - timedelta(days=1)
    while last_day.weekday() != 3:
        last_day -= timedelta(days=1)
    if last_day < now:
        if now.month == 11:
            last_day = datetime(now.year + 1, 1, 1) - timedelta(days=1)
        elif now.month == 12:
            last_day = datetime(now.year + 1, 2, 1) - timedelta(days=1)
        else:
            last_day = datetime(now.year, now.month + 2, 1) - timedelta(days=1)
        while last_day.weekday() != 3:
            last_day -= timedelta(days=1)

    return {
        "weekly": weekly.strftime("%d %b %Y"),
        "monthly": last_day.strftime("%d %b %Y"),
    }


def compute_indicators(candles: List[list]) -> Optional[Dict]:
    if not candles or len(candles) < 22:
        return None

    # Upstox returns newest candle first: [timestamp, open, high, low, close, volume, oi]
    df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume", "oi"])
    df = df.iloc[::-1].reset_index(drop=True)

    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-9)
    df["rsi14"] = 100 - (100 / (1 + rs))

    tp = (df["high"] + df["low"] + df["close"]) / 3
    vol = df["volume"].replace(0, 1)
    df["vwap"] = (tp * vol).cumsum() / vol.cumsum()

    last = df.iloc[-1]
    ltp = float(last["close"])
    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    rsi = float(last["rsi14"])
    vwap = float(last["vwap"])

    # Momentum & trend score (0–100 scale)
    ema_gap_pct = abs((ema9 - ema21) / max(ema21, 1e-6)) * 100
    vwap_gap_pct = abs((ltp - vwap) / max(vwap, 1e-6)) * 100
    rsi_strength = abs(rsi - 50)

    is_bullish = (ema9 >= ema21 and ltp >= vwap) or rsi >= 55
    opt_type = "CE" if is_bullish else "PE"
    signal = "STRONG BUY" if (is_bullish and rsi >= 60) else ("STRONG SELL" if (not is_bullish and rsi <= 40) else ("BUY" if is_bullish else "SELL"))

    score = round(min(99.0, (ema_gap_pct * 35) + (vwap_gap_pct * 25) + (rsi_strength * 1.4)), 1)

    return {
        "ltp": round(ltp, 2),
        "ema9": round(ema9, 2),
        "ema21": round(ema21, 2),
        "rsi14": round(rsi, 1),
        "vwap": round(vwap, 2),
        "opt": opt_type,
        "signal": signal,
        "score": score,
    }


def fetch_instrument_setup(item: Dict, expiries: Dict[str, str]) -> Optional[Dict]:
    encoded_key = item["key"].replace("|", "%7C")
    url = f"https://api.upstox.com/v2/historical-candle/intraday/{encoded_key}/1minute"
    headers = {"Accept": "application/json"}
    if UPSTOX_ACCESS_TOKEN:
        headers["Authorization"] = f"Bearer {UPSTOX_ACCESS_TOKEN}"

    try:
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code != 200:
            return None
        candles = resp.json().get("data", {}).get("candles", [])
        metrics = compute_indicators(candles)
        if not metrics:
            return None
    except Exception:
        return None

    ltp = metrics["ltp"]
    step = item["step"]
    atm_strike = int(round(ltp / step) * step)
    opt_type = metrics["opt"]

    # Classify trade type by momentum score
    score = metrics["score"]
    if score >= 55:
        trade_type = "Intraday"
        duration = "1-3 hrs"
        expiry = expiries["weekly"] if "NIFTY" in item["symbol"] else expiries["monthly"]
        target_mult, sl_mult = 1.32, 0.82
    elif score >= 32:
        trade_type = "BTST"
        duration = "Overnight"
        expiry = expiries["monthly"]
        target_mult, sl_mult = 1.38, 0.80
    else:
        trade_type = "Delivery"
        duration = "3-6 days"
        expiry = expiries["monthly"]
        target_mult, sl_mult = 1.48, 0.76

    # Estimated ATM option premium (~1.6%–2.2% of spot) for display sizing
    est_premium = round(max(10.0, ltp * (0.011 if "NIFTY" in item["symbol"] else 0.022)), 2)
    target = round(est_premium * target_mult, 2)
    sl = round(est_premium * sl_mult, 2)

    return {
        "symbol": item["symbol"],
        "opt": opt_type,
        "type": trade_type,
        "strike": f"{atm_strike:,} {opt_type}",
        "expiry": expiry,
        "lot": item["lot"],
        "buy": est_premium,
        "sell": target,
        "sl": sl,
        "duration": duration,
        "liveLtp": ltp,
        "signal": metrics["signal"],
        "rsi14": metrics["rsi14"],
        "ema9": metrics["ema9"],
        "ema21": metrics["ema21"],
        "vwap": metrics["vwap"],
        "score": score,
    }


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "NSE F&O Dynamic Scanner Backend is running",
        "token_configured": bool(UPSTOX_ACCESS_TOKEN),
    }


@app.get("/api/snapshot")
def get_snapshot():
    expiries = get_next_expiries()
    results = []

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch_instrument_setup, item, expiries) for item in WATCHLIST]
        for f in as_completed(futures):
            res = f.result()
            if res:
                results.append(res)

    if not results:
        return {
            "status": "offline",
            "message": "Could not fetch live candles from Upstox. Check UPSTOX_ACCESS_TOKEN or market hours.",
            "items": [],
        }

    # Sort dynamically by highest momentum score and return top 10
    results.sort(key=lambda x: x["score"], reverse=True)
    top_10 = results[:10]

    return {
        "status": "live",
        "scanned_count": len(results),
        "updated_at": datetime.now().strftime("%H:%M:%S IST"),
        "items": top_10,
    }
