import os
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="NSE F&O Dynamic Option Chain Scanner v4")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)

UPSTOX_ACCESS_TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
MIN_PROFIT_THRESHOLD_INR = 5000.0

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


def _headers() -> Dict[str, str]:
    h = {"Accept": "application/json"}
    if UPSTOX_ACCESS_TOKEN:
        h["Authorization"] = f"Bearer {UPSTOX_ACCESS_TOKEN}"
    return h


def get_next_tuesday_expiries() -> Dict[str, str]:
    """
    Effective Sep 1, 2025, NSE F&O expiry day is TUESDAY:
      - Weekly expiry (NIFTY 50 only): Every Tuesday
      - Monthly expiry (BANKNIFTY, FINNIFTY & all stocks): Last Tuesday of the month
    """
    now = datetime.now()
    days_until_tue = (1 - now.weekday()) % 7
    if days_until_tue == 0 and now.hour >= 15:
        days_until_tue = 7
    weekly_tue = now + timedelta(days=days_until_tue)

    def last_tuesday(year: int, month: int) -> datetime:
        d = datetime(year + 1, 1, 1) - timedelta(days=1) if month == 12 else datetime(year, month + 1, 1) - timedelta(days=1)
        while d.weekday() != 1:
            d -= timedelta(days=1)
        return d

    monthly_tue = last_tuesday(now.year, now.month)
    if monthly_tue.date() < now.date() or (monthly_tue.date() == now.date() and now.hour >= 15):
        next_m = 1 if now.month == 12 else now.month + 1
        next_y = now.year + 1 if now.month == 12 else now.year
        monthly_tue = last_tuesday(next_y, next_m)

    return {
        "weekly": weekly_tue.strftime("%d %b %Y"),
        "weekly_iso": weekly_tue.strftime("%Y-%m-%d"),
        "monthly": monthly_tue.strftime("%d %b %Y"),
        "monthly_iso": monthly_tue.strftime("%Y-%m-%d"),
    }


def fetch_valid_expiry_iso(instrument_key: str, fallback_iso: str) -> str:
    """Pull exact active contract expiries from Upstox so we never output a non-existent date."""
    try:
        r = requests.get(
            "https://api.upstox.com/v2/option/contract",
            params={"instrument_key": instrument_key},
            headers=_headers(),
            timeout=6,
        )
        if r.status_code == 200:
            contracts = r.json().get("data", [])
            expiries = sorted({c.get("expiry") for c in contracts if c.get("expiry")})
            today_iso = datetime.now().strftime("%Y-%m-%d")
            future_exp = [e for e in expiries if e >= today_iso]
            if future_exp:
                return future_exp[0]
    except Exception:
        pass
    return fallback_iso


def fetch_real_option_chain_strike(
    instrument_key: str,
    expiry_iso: str,
    spot_ltp: float,
    opt_type: str,
    step: int,
) -> Optional[Dict]:
    """
    Pulls the actual NSE option chain from Upstox and picks the best strike by:
      - Real existing strike price & exact exchange lot/quote
      - Sweet-spot delta (~0.45–0.65 slightly ITM/ATM) for high probability of profit
      - Strong liquidity (OI + narrow bid-ask spread)
    """
    try:
        r = requests.get(
            "https://api.upstox.com/v2/option/chain",
            params={"instrument_key": instrument_key, "expiry_date": expiry_iso},
            headers=_headers(),
            timeout=8,
        )
        if r.status_code != 200:
            return None
        rows = r.json().get("data", [])
        if not rows:
            return None

        best_candidate = None
        best_rank = -1.0

        for row in rows:
            strike = row.get("strike_price")
            leg = row.get("call_options") if opt_type == "CE" else row.get("put_options")
            if not leg or strike is None:
                continue

            md = leg.get("market_data", {}) or {}
            greeks = leg.get("option_greeks", {}) or {}

            ltp = float(md.get("ltp") or 0)
            oi = float(md.get("oi") or 0)
            bid = float(md.get("bid_price") or 0)
            ask = float(md.get("ask_price") or 0)
            delta = abs(float(greeks.get("delta") or 0))

            if ltp <= 1.0:
                continue

            # Reject illiquid strikes far from spot or with wide bid-ask spreads
            spread_pct = ((ask - bid) / ltp) if (ask > bid and ltp > 0) else 0.05
            dist_pct = abs(strike - spot_ltp) / max(spot_ltp, 1.0)
            if dist_pct > 0.06:
                continue

            # Prefer slightly ITM/ATM (delta ~0.55) with tight spreads & strong OI
            delta_fit = max(0.0, 1.0 - abs(delta - 0.55) * 2.5) if delta > 0 else max(0.0, 1.0 - dist_pct * 20)
            liq_score = min(1.0, oi / 500000.0)
            spread_penalty = min(0.5, spread_pct * 2.0)
            rank = (delta_fit * 0.6) + (liq_score * 0.4) - spread_penalty

            if rank > best_rank:
                best_rank = rank
                moneyness = (
                    "ATM" if abs(strike - spot_ltp) <= step * 0.5
                    else ("ITM" if (opt_type == "CE" and strike < spot_ltp) or (opt_type == "PE" and strike > spot_ltp) else "OTM")
                )
                best_candidate = {
                    "strike_price": strike,
                    "ltp": round(ltp, 2),
                    "delta": round(delta, 2) if delta > 0 else (0.55 if moneyness == "ITM" else (0.50 if moneyness == "ATM" else 0.38)),
                    "oi": int(oi),
                    "moneyness": moneyness,
                }
        return best_candidate
    except Exception:
        return None


def compute_indicators(candles: List[list]) -> Optional[Dict]:
    if not candles or len(candles) < 22:
        return None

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

    ema_bull = ema9 >= ema21
    vwap_bull = ltp >= vwap
    rsi_bull = rsi >= 52

    bull_votes = sum([ema_bull, vwap_bull, rsi_bull])
    is_bullish = bull_votes >= 2
    opt_type = "CE" if is_bullish else "PE"
    alignment_pct = (bull_votes / 3.0) if is_bullish else ((3 - bull_votes) / 3.0)

    ema_gap_pct = abs((ema9 - ema21) / max(ema21, 1e-6)) * 100
    vwap_gap_pct = abs((ltp - vwap) / max(vwap, 1e-6)) * 100
    rsi_strength = abs(rsi - 50)

    signal = (
        "STRONG BUY" if (is_bullish and bull_votes == 3 and rsi >= 58)
        else ("STRONG SELL" if (not is_bullish and bull_votes == 0 and rsi <= 42)
        else ("BUY" if is_bullish else "SELL"))
    )

    score = round(min(99.0, (ema_gap_pct * 32) + (vwap_gap_pct * 24) + (rsi_strength * 1.2) + (alignment_pct * 20)), 1)

    return {
        "ltp": round(ltp, 2),
        "ema9": round(ema9, 2),
        "ema21": round(ema21, 2),
        "rsi14": round(rsi, 1),
        "vwap": round(vwap, 2),
        "opt": opt_type,
        "signal": signal,
        "alignment": round(alignment_pct, 2),
        "score": score,
    }


def fetch_instrument_setup(item: Dict, expiries: Dict[str, str]) -> Optional[Dict]:
    encoded_key = item["key"].replace("|", "%7C")
    url = f"https://api.upstox.com/v2/historical-candle/intraday/{encoded_key}/1minute"

    try:
        resp = requests.get(url, headers=_headers(), timeout=8)
        if resp.status_code != 200:
            return None
        candles = resp.json().get("data", {}).get("candles", [])
        metrics = compute_indicators(candles)
        if not metrics:
            return None
    except Exception:
        return None

    ltp = metrics["ltp"]
    opt_type = metrics["opt"]
    is_nifty_weekly = item["symbol"] == "NIFTY 50"

    fallback_iso = expiries["weekly_iso"] if is_nifty_weekly else expiries["monthly_iso"]
    expiry_iso = fetch_valid_expiry_iso(item["key"], fallback_iso)
    expiry_display = datetime.strptime(expiry_iso, "%Y-%m-%d").strftime("%d %b %Y")

    # Fetch real strike price & live option premium from Upstox Option Chain
    real_opt = fetch_real_option_chain_strike(item["key"], expiry_iso, ltp, opt_type, item["step"])

    if real_opt:
        strike_val = real_opt["strike_price"]
        buy_price = real_opt["ltp"]
        delta = real_opt["delta"]
        moneyness = real_opt["moneyness"]
        oi = real_opt["oi"]
        strike_source = "Live Option Chain"
    else:
        # Fallback if option chain is unavailable outside market hours
        step = item["step"]
        strike_val = int(round(ltp / step) * step)
        buy_price = round(max(10.0, ltp * (0.011 if "NIFTY" in item["symbol"] else 0.022)), 2)
        delta = 0.50
        moneyness = "ATM"
        oi = 0
        strike_source = "Estimated (Chain offline)"

    score = metrics["score"]
    if score >= 55:
        trade_type, duration = "Intraday", "1-3 hrs"
        target_mult, sl_mult = 1.32, 0.82
        risk_level, risk_note = "High", "Fast intraday swing; strict SL required"
    elif score >= 32:
        trade_type, duration = "BTST", "Overnight"
        target_mult, sl_mult = 1.38, 0.80
        risk_level, risk_note = "Medium-High", "Overnight gap risk & theta decay"
    else:
        trade_type, duration = "Delivery", "3-6 days"
        target_mult, sl_mult = 1.48, 0.76
        risk_level, risk_note = "Medium", "Multi-day time decay; verify physical delivery rules"

    target = round(buy_price * target_mult, 2)
    sl = round(buy_price * sl_mult, 2)
    profit_potential = round((target - buy_price) * item["lot"], 2)

    # Filter strictly to setups with profit potential > Rs. 5,000 per lot
    if profit_potential <= MIN_PROFIT_THRESHOLD_INR:
        return None

    max_loss_at_sl = round((buy_price - sl) * item["lot"], 2)
    investment = round(buy_price * item["lot"], 2)
    roi_pct = round(((target - buy_price) / buy_price) * 100, 1)

    # Composite probability-of-profit score (0–99%)
    # Combines indicator alignment (EMA+VWAP+RSI), option delta, and momentum strength
    prob_score = round(min(92.0, 32.0 + (metrics["alignment"] * 28.0) + (delta * 28.0) + (score * 0.12)), 1)

    strike_str = f"{int(strike_val):,} {opt_type}" if float(strike_val).is_integer() else f"{strike_val:,.1f} {opt_type}"

    return {
        "symbol": item["symbol"],
        "opt": opt_type,
        "type": trade_type,
        "strike": strike_str,
        "moneyness": moneyness,
        "delta": delta,
        "oi": oi,
        "strike_source": strike_source,
        "expiry": expiry_display,
        "lot": item["lot"],
        "buy": buy_price,
        "sell": target,
        "sl": sl,
        "investment": investment,
        "profit_potential": profit_potential,
        "max_loss_at_sl": max_loss_at_sl,
        "roi_pct": roi_pct,
        "prob_pct": prob_score,
        "risk_level": risk_level,
        "risk_note": risk_note,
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
        "message": "NSE F&O Dynamic Option Chain Scanner v4 (Profit > Rs 5,000, sorted by Probability)",
        "token_configured": bool(UPSTOX_ACCESS_TOKEN),
        "expiries": get_next_tuesday_expiries(),
    }


@app.get("/api/snapshot")
def get_snapshot():
    expiries = get_next_tuesday_expiries()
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
            "message": "No live setups with profit potential > Rs 5,000 found or Upstox token invalid.",
            "items": [],
        }

    # UNLIMITED results (> Rs 5,000 profit potential), sorted by MOST LIKELY TO BE PROFITABLE (prob_pct desc)
    results.sort(key=lambda x: (x["prob_pct"], x["profit_potential"]), reverse=True)

    return {
        "status": "live",
        "min_profit_filter": MIN_PROFIT_THRESHOLD_INR,
        "scanned_count": len(WATCHLIST),
        "matched_count": len(results),
        "updated_at": datetime.now().strftime("%H:%M:%S IST"),
        "expiries": expiries,
        "items": results,
    }
