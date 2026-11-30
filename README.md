# MACD Scanner

Daily MACD charts and crossover summary for a watchlist of stocks.

**Dashboard:** https://mhle510.github.io/macd-scanner/  
**Static charts:** [charts/README.md](charts/README.md)

## Run on GitHub (no computer needed)
1. Repo **Settings → Secrets and variables → Actions → New repository secret**
   - Name: `POLYGON_API_KEY`, value: your Polygon key
2. **Actions** tab → **MACD scan** → **Run workflow** (optionally type one ticker).
3. After ~8 minutes, open `charts/README.md` for the table and charts.

It also runs automatically on weekdays after market close.

## Run locally
```bash
pip install -r requirements.txt
export POLYGON_API_KEY=your_key      # Windows PowerShell: $env:POLYGON_API_KEY="your_key"
python macd.py           # all tickers
python macd.py -t NVDA   # one ticker
```
Charts are saved in `charts/`.

## Edit the watchlist
Change the `TICKERS` list in `macd.py`.
