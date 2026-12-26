# QuantTerminal

I built this part of QuantTerminal to answer a question I kept coming back to when I looked at a chart. If I spotted a signal at the close and bought the next morning, what price would I actually get?

Try the default run. Only two of the six trades make money, but the account finishes slightly ahead. The June trade explains most of it. Raise slippage from 5 to 15 basis points per side and watch what happens to that small gain.

![An EMA crossover on simulated prices, with entry and exit markers, account value and the six trades](preview.png)

## Run it locally

I used Python 3.12. From the project directory on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false --theme.base light
```

Run the tests with `python -m pytest -q`.

## What the chart shows

The app generates three sets of 252 daily candles from fixed seeds. You can switch between an EMA crossover, a range breakout and an RSI recovery while keeping the same prices. All the prices and trades are simulated. You don't need a data feed, API key or brokerage account.

**Trades** shows the fills, costs and exit reason for each position. The simulator holds one long position at a time. If the price gaps below a stop, the sale starts at the opening price and slippage applies from there. The buy-and-hold line uses closing prices without costs.

**Signal study** counts every signal, even when the account already holds shares. It measures forward returns from the signal day's close, before costs. That's why its numbers can differ from the trade log.
