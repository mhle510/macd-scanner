"""
MACD scanner: fetches 1 year of daily bars from Polygon, computes MACD,
saves a chart per ticker, a summary report, and data for the web dashboard.

Run:
    export POLYGON_API_KEY=your_key
    python macd.py              # all tickers in TICKERS
    python macd.py -t NVDA      # one ticker (updates just that one in the dashboard)
"""
import os
import json
import argparse
from time import sleep
from datetime import datetime, timedelta, timezone

import time
import requests
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed (works on servers / GitHub Actions)
import matplotlib.pyplot as plt

POLYGON_KEY = os.environ.get("POLYGON_API_KEY")
OUT_DIR = "charts"
DOCS_DIR = "docs"                       # GitHub Pages serves this folder
DATA_FILE = os.path.join(DOCS_DIR, "data.json")
DETAILS_FILE = os.path.join(DOCS_DIR, "details.json")
CALL_GAP = 12.5                         # Polygon free tier: 5 calls/minute
DETAILS_MAX_AGE_DAYS = 14               # refresh company/dividend info every 2 weeks
DETAILS_REFRESH_PER_RUN = 8             # stale refreshes per run (missing ones always fetched)
WINDOW = 250                            # trading days shown in the dashboard

TICKERS = [
    "VOO", "SPY", "SPYG",
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "TSLA",
    "BRK.B", "WMT", "LLY", "JPM", "XOM", "V", "JNJ", "MA", "MU", "COST",
    "ORCL", "PLTR", "NFLX", "UNH", "HD", "CVX", "COP", "PG", "EQIX",
    "JEPI", "GLD", "SPYD", "AEM", "COPX", "RGLD", "ONON", "SLV", "BTG",
    "O", "VCIT", "OILK",
]
ETFS = {"VOO", "SPY", "SPYG", "JEPI", "GLD", "SPYD", "COPX", "SLV", "VCIT", "OILK"}

_last_call = 0.0


def api_get(url: str, params: dict | None = None) -> dict:
    """GET a Polygon endpoint, spacing calls to respect the free-tier rate limit."""
    global _last_call
    wait = CALL_GAP - (time.time() - _last_call)
    if wait > 0:
        sleep(wait)
    _last_call = time.time()
    resp = requests.get(url, params={**(params or {}), "apiKey": POLYGON_KEY}, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"{url.split('?')[0]}: {resp.status_code} {resp.text[:200]}")
    return resp.json()


def get_data(ticker: str) -> pd.DataFrame:
    """Get 1 year of daily bars."""
    print(f"Working on ticker: {ticker}")
    today = datetime.now().date()
    start = (today - timedelta(days=365)).isoformat()
    js = api_get(
        f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start}/{today.isoformat()}",
        {"adjusted": "true", "limit": 1000},
    )
    df = pd.DataFrame(js["results"])
    df["t"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
    return df


def compute_ema(prices, seed, days, smoothing=2):
    """EMA seeded with the SMA value at index days-1."""
    ema = list(seed)
    alpha = smoothing / (1 + days)
    for i in range(days, len(seed)):
        ema[i] = prices.iloc[i] * alpha + ema[i - 1] * (1 - alpha)
    return ema


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["sma_12"] = df["c"].rolling(12, min_periods=1).mean()
    df["sma_26"] = df["c"].rolling(26, min_periods=1).mean()
    df["ema_12"] = compute_ema(df["c"], df["sma_12"], 12)
    df["ema_26"] = compute_ema(df["c"], df["sma_26"], 26)
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["signal"] = compute_ema(df["macd"], df["macd"].rolling(9, min_periods=1).mean(), 9)
    df["hist"] = df["macd"] - df["signal"]
    df["ma_50"] = df["c"].rolling(50).mean()
    return df


def find_cross(df: pd.DataFrame):
    above = df["macd"] > df["signal"]
    for i in range(len(df) - 1, 0, -1):
        if above.iloc[i] != above.iloc[i - 1]:
            return i
    return None


def plot_png(ticker, df, result):
    colors = ["g" if r.c > r.o else "r" for r in df.itertuples()]
    fig, (ax1, ax2) = plt.subplots(nrows=2, sharex=True, figsize=(11, 7),
                                   gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle(f"{ticker}  |  {result['state']}  |  last cross {result['last_cross']}")
    ax1.vlines(df["t"], df["l"], df["h"], color=colors, linewidth=0.8)
    ax1.bar(df["t"], (df["c"] - df["o"]).abs(),
            bottom=df[["o", "c"]].min(axis=1), color=colors, width=0.7)
    ax1.plot(df["t"], df["ema_12"], label="EMA 12")
    ax1.plot(df["t"], df["ema_26"], label="EMA 26")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax2.bar(df["t"], df["hist"], color=["g" if h >= 0 else "r" for h in df["hist"]],
            alpha=0.4, width=0.7, label="Histogram")
    ax2.plot(df["t"], df["macd"], label="MACD", color="red")
    ax2.plot(df["t"], df["signal"], label="Base Line", color="black")
    ax2.axhline(0, color="gray", linewidth=0.6)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.tick_params(axis="x", labelrotation=45)
    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUT_DIR, f"{ticker}.png"), dpi=110)
    plt.close(fig)


def macd_analysis(ticker: str, visualize: bool = True) -> dict:
    df = add_indicators(get_data(ticker))
    df = df.iloc[-WINDOW:].reset_index(drop=True)

    idx = find_cross(df)
    now_above = bool(df["macd"].iloc[-1] > df["signal"].iloc[-1])
    last, prev = df.iloc[-1], df.iloc[-2]
    ma50 = last["ma_50"]

    result = {
        "ticker": ticker,
        "type": "ETF" if ticker in ETFS else "Stock",
        "close": round(float(last["c"]), 2),
        "change_pct": round(float((last["c"] / prev["c"] - 1) * 100), 2),
        "bullish": now_above,
        "state": "MACD > Base Line (bullish)" if now_above else "MACD < Base Line (bearish)",
        "last_cross": df["t"].iloc[idx].date().isoformat() if idx else None,
        "days_ago": (len(df) - 1 - idx) if idx else None,
        "macd": round(float(last["macd"]), 3),
        "hist": round(float(last["hist"]), 3),
        "hist_rising": bool(last["hist"] > prev["hist"]),
        "above_ma50": None if pd.isna(ma50) else bool(last["c"] > ma50),
        "series": {
            "t": [d.date().isoformat() for d in df["t"]],
            **{k: [round(float(x), 4) for x in df[k]]
               for k in ["o", "h", "l", "c", "ema_12", "ema_26", "macd", "signal", "hist"]},
        },
    }

    if visualize:
        plot_png(ticker, df.iloc[-70:], result)
    return result


def write_report(results: list[dict]):
    """Write charts/README.md so GitHub shows a summary table + all charts."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"# MACD scan — {stamp}\n",
             "| Ticker | Close | State | Last cross | Days ago |",
             "|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (r["days_ago"] is None, r["days_ago"] or 0)):
        lines.append(f"| {r['ticker']} | {r['close']} | {r['state']} | "
                     f"{r['last_cross'] or '-'} | {r['days_ago'] if r['days_ago'] is not None else '-'} |")
    lines.append("")
    for r in results:
        lines.append(f"## {r['ticker']}\n\n![{r['ticker']}]({r['ticker']}.png)\n")
    with open(os.path.join(OUT_DIR, "README.md"), "w") as f:
        f.write("\n".join(lines))


def write_dashboard_data(results: list[dict], merge: bool):
    """Save docs/data.json for the dashboard. With merge=True, update only these tickers."""
    os.makedirs(DOCS_DIR, exist_ok=True)
    existing = {}
    if merge and os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            existing = {r["ticker"]: r for r in json.load(f).get("tickers", [])}
    for r in results:
        existing[r["ticker"]] = r
    payload = {
        "updated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "tickers": sorted(existing.values(), key=lambda r: r["ticker"]),
    }
    with open(DATA_FILE, "w") as f:
        json.dump(payload, f, separators=(",", ":"))


def fetch_details(ticker: str) -> dict:
    """Company/fund profile and dividend history from Polygon reference data."""
    print(f"  fetching details for {ticker}")
    info = {}
    try:
        r = api_get(f"https://api.polygon.io/v3/reference/tickers/{ticker}").get("results", {})
        addr = r.get("address") or {}
        info = {
            "name": r.get("name"),
            "description": r.get("description"),
            "list_date": r.get("list_date"),
            "market_cap": r.get("market_cap"),
            "employees": r.get("total_employees"),
            "industry": r.get("sic_description"),
            "homepage": r.get("homepage_url"),
            "exchange": r.get("primary_exchange"),
            "asset_type": r.get("type"),
            "hq": ", ".join(x for x in [addr.get("city"), addr.get("state")] if x) or None,
        }
    except Exception as e:
        print(f"    profile skipped: {e}")
    try:
        d = api_get("https://api.polygon.io/v3/reference/dividends",
                    {"ticker": ticker, "limit": 24, "order": "desc", "sort": "ex_dividend_date"})
        info["dividends"] = [
            {"ex": x.get("ex_dividend_date"), "pay": x.get("pay_date"),
             "amount": x.get("cash_amount"), "freq": x.get("frequency"), "type": x.get("dividend_type")}
            for x in d.get("results", [])
        ]
    except Exception as e:
        print(f"    dividends skipped: {e}")
        info["dividends"] = None
    info["fetched"] = datetime.now().date().isoformat()
    return info


def update_details(tickers: list[str]):
    """Keep docs/details.json filled: always fetch missing tickers, refresh a few stale ones."""
    details = {}
    if os.path.exists(DETAILS_FILE):
        with open(DETAILS_FILE) as f:
            details = json.load(f)
    today = datetime.now().date()

    def age(t):
        try:
            return (today - datetime.fromisoformat(details[t]["fetched"]).date()).days
        except Exception:
            return 10**6

    missing = [t for t in tickers if t not in details]
    stale = sorted([t for t in tickers if t in details and age(t) > DETAILS_MAX_AGE_DAYS],
                   key=age, reverse=True)[:DETAILS_REFRESH_PER_RUN]
    for t in missing + stale:
        details[t] = fetch_details(t)
        with open(DETAILS_FILE, "w") as f:      # save as we go
            json.dump(details, f, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description="MACD scanner")
    parser.add_argument("-t", "--ticker", help="single ticker (default: all)")
    args = parser.parse_args()

    if not POLYGON_KEY:
        raise SystemExit("Set the POLYGON_API_KEY environment variable first.")

    tickers = [args.ticker.upper()] if args.ticker else TICKERS
    os.makedirs(OUT_DIR, exist_ok=True)

    results = []
    for n, t in enumerate(tickers):
        try:
            r = macd_analysis(t)
            results.append(r)
            print(f"  {r['state']}, last cross {r['last_cross']}")
        except Exception as e:
            print(f"  skipped: {e}")

    if not args.ticker:
        write_report(results)
    write_dashboard_data(results, merge=bool(args.ticker))
    update_details(tickers)
    print(f"\nDone. Charts in {OUT_DIR}/, dashboard data in {DATA_FILE}")


if __name__ == "__main__":
    main()
