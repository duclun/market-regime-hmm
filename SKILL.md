---
name: market-regime
description: Analyze market regimes using Hidden Markov Models (HMM). Supports any ticker (stocks, crypto, indices), custom frequencies (daily, hourly), and date ranges. Use when you need to identify hidden market states like "Steady Accumulation", "Bearish Capitulation", or "The Chaos Realm" to inform trading strategies or market research.
---

# Market Regime Analysis

This skill uses a Hidden Markov Model (HMM) to decode "hidden" market states from price and volume data.

## Workflow

1.  **Analyze an Asset**: Use the `market_hmm_tool.py` script to identify regimes.
2.  **Interpret States**: The tool automatically maps 7 regimes to descriptive names based on volatility and returns.
3.  **Visualize**: Review the generated `.png` plots to see state transitions over time.

## Usage

Run the tool from the skill's directory:

```bash
python3 skills/market-regime/market_hmm_tool.py --ticker ^GSPC --interval 1d --days 730
```

### Parameters
- `--ticker`: Yahoo Finance ticker (e.g., `^GSPC`, `BTC-USD`, `NVDA`).
- `--interval`: Data frequency (`1d`, `1h`, `15m`, etc.).
- `--days`: Historical lookback period (e.g., `730`).
- `--end_date`: (Optional) Analysis end date in `YYYY-MM-DD` format.

## Outputs
- **Console Summary**: A table of regimes with volatility, returns, and current status.
- **Charts**: 
    - `[TICKER]_regimes.png`: Price timeline colored by regime.
    - `[TICKER]_regimes_scatter.png`: Scatter plot for distribution analysis.

## Trading Strategy Hints
- **Steady Accumulation / Healthy Upward Trend**: Generally safe for Long positions.
- **Bearish Capitulation**: High risk of further downside; consider hedging or Shorting.
- **The Chaos Realm**: Extreme risk; usually warrants staying in cash (neutral).
