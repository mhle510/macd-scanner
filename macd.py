"""
MACD scanner: fetches 1 year of daily bars from Polygon, computes MACD,
saves a chart per ticker, and writes a summary report.

Run:
    export POLYGON_API_KEY=your_key
    python macd.py              # all tickers in TICKERS
    python macd.py -t NVDA      # one ticker
"""
import os
import argparse
from time import sleep
from datetime import datetime, timedelta

import requests
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed (works on servers / GitHub Actions)
import matplotlib.pyplot as plt

POLYGON_KEY = os.environ.get("POLYGON_API_KEY")
OUT_DIR = "charts"
SLEEP_SECONDS = 15  # Polygon free tier: 5 calls/minute

TICKERS = [
    "VOO", "SPY", "SPYG",
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "TSLA",
    "BRK.B", "WMT", "LLY", "JPM", "XOM", "V", "JNJ", "MA", "MU", "COST",
    "ORCL", "PLTR", "NFLX", "UNH", "HD", "CVX", "COP", "PG", "EQIX",
]


def get_data(ticker: str) -> pd.DataFrame:
    """Get 1 year of daily bars."""
    print(f"Working on ticker: {ticker}")
    today = datetime.now().date()
    start = (today - timedelta(days=365)).isoformat()
    resp = requests.get(
        f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start}/{today.isoformat()}",
        params={"adjusted": "true", "apiKey": POLYGON_KEY, "limit": 1000},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"{ticker}: {resp.text}")
    df = pd.DataFrame(resp.json()["results"])
    df["t"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
    return df


def compute_ema(prices, seed, days, smoothing=2):
    """EMA seeded with the SMA value at index days-1."""
    ema = list(seed)
    alpha = smoothing / (1 + days)
    for i in range(days, len(seed)):
        ema[i] = prices.iloc[i] * alpha + ema[i - 1] * (1 - alpha)
    return ema


def macd_analysis(ticker: str, visualize: bool = True) -> dict:
    df = get_data(ticker)

    df["sma_12"] = df["c"].rolling(12, min_periods=1).mean()
    df["sma_26"] = df["c"].rolling(26, min_periods=1).mean()
    df["ema_12"] = compute_ema(df["c"], df["sma_12"], 12)
    df["ema_26"] = compute_ema(df["c"], df["sma_26"], 26)
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["signal"] = compute_ema(df["macd"], df["macd"].rolling(9, min_periods=1).mean(), 9)
    df["hist"] = df["macd"] - df["signal"]

    df = df.iloc[-70:].reset_index(drop=True)

    # Find the most recent crossover
    above = df["macd"] > df["signal"]
    now_above = bool(above.iloc[-1])
    cross_idx = None
    for i in range(len(df) - 1, 0, -1):
        if above.iloc[i] != above.iloc[i - 1]:
            cross_idx = i
            break

    result = {
        "ticker": ticker,
        "close": round(df["c"].iloc[-1], 2),
        "state": "MACD > Signal (bullish)" if now_above else "MACD < Signal (bearish)",
        "last_cross": df["t"].iloc[cross_idx].date().isoformat() if cross_idx else "none in 70d",
        "days_ago": (len(df) - 1 - cross_idx) if cross_idx else None,
    }

    if visualize:
        colors = ["g" if r.c > r.o else "r" for r in df.itertuples()]
        fig, (ax1, ax2) = plt.subplots(nrows=2, sharex=True, figsize=(11, 7),
                                       gridspec_kw={"height_ratios": [2, 1]})
        fig.suptitle(f"{ticker}  |  {result['state']}  |  last cross {result['last_cross']}")

        ax1.vlines(df["t"], df["l"], df["h"], color=colors, linewidth=0.8)  # wicks
        ax1.bar(df["t"], (df["c"] - df["o"]).abs(),
                bottom=df[["o", "c"]].min(axis=1), color=colors, width=0.7)
        ax1.plot(df["t"], df["ema_12"], label="EMA 12")
        ax1.plot(df["t"], df["ema_26"], label="EMA 26")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.bar(df["t"], df["hist"], color=["g" if h >= 0 else "r" for h in df["hist"]],
                alpha=0.4, width=0.7, label="Histogram")
        ax2.plot(df["t"], df["macd"], label="MACD")
        ax2.plot(df["t"], df["signal"], label="Signal")
        ax2.axhline(0, color="gray", linewidth=0.6)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        ax2.tick_params(axis="x", labelrotation=45)

        plt.tight_layout()
        os.makedirs(OUT_DIR, exist_ok=True)
        plt.savefig(os.path.join(OUT_DIR, f"{ticker}.png"), dpi=110)
        plt.close(fig)

    return result


def write_report(results: list[dict]):
    """Write charts/README.md so GitHub shows a summary table + all charts."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"# MACD scan — {stamp}\n",
             "| Ticker | Close | State | Last cross | Days ago |",
             "|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (r["days_ago"] is None, r["days_ago"] or 0)):
        lines.append(f"| {r['ticker']} | {r['close']} | {r['state']} | "
                     f"{r['last_cross']} | {r['days_ago'] if r['days_ago'] is not None else '-'} |")
    lines.append("")
    for r in results:
        lines.append(f"## {r['ticker']}\n\n![{r['ticker']}]({r['ticker']}.png)\n")
    with open(os.path.join(OUT_DIR, "README.md"), "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="MACD scanner")
    parser.add_argument("-t", "--ticker", help="single ticker (default: all)")
    args = parser.parse_args()

    if not POLYGON_KEY:
        raise SystemExit("Set the POLYGON_API_KEY environment variable first.")

    tickers = [args.ticker] if args.ticker else TICKERS
    os.makedirs(OUT_DIR, exist_ok=True)

    results = []
    for n, t in enumerate(tickers):
        try:
            r = macd_analysis(t)
            results.append(r)
            print(f"  {r['state']}, last cross {r['last_cross']}")
        except Exception as e:
            print(f"  skipped: {e}")
        if n < len(tickers) - 1:
            sleep(SLEEP_SECONDS)

    write_report(results)
    print(f"\nDone. Open {OUT_DIR}/README.md")


if __name__ == "__main__":
    main()
