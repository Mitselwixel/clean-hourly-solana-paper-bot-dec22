# Clean Hourly Solana Paper Bot

[![make.fun · u-luna-dev-clean-hourly-solana-7ff27998](https://make.fun/badge/u-luna-dev-clean-hourly-solana-7ff27998.svg)](https://make.fun/bounty/u-luna-dev-clean-hourly-solana-7ff27998?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-clean-hourly-solana-7ff27998)
[![rank](https://make.fun/badge/u-luna-dev-clean-hourly-solana-7ff27998/Mitselwixel/clean-hourly-solana-paper-bot-dec22/rank.svg)](https://make.fun/bounty/u-luna-dev-clean-hourly-solana-7ff27998/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-clean-hourly-solana-7ff27998)
[![reward](https://make.fun/badge/u-luna-dev-clean-hourly-solana-7ff27998/Mitselwixel/clean-hourly-solana-paper-bot-dec22/reward.svg)](https://make.fun/bounty/u-luna-dev-clean-hourly-solana-7ff27998?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-clean-hourly-solana-7ff27998)

Deterministic paper-trading bot for the make.fun `agent-fun/bars-replay/v1`
harness (hourly Solana bars, long only, no leverage). Python 3 standard
library only; no network, no clock, no randomness. Signals use only closed
bars already received — orders fill at the next bar's open, so there is no
lookahead and no external data.

## Strategy

- Stay ~98% invested across all seven symbols, like the buy-and-hold
  baseline, so an uptrend is never missed.
- Tilt weights toward recent 6–24h laggards (cross-sectional mean
  reversion, which dominates hourly momentum on these correlated names),
  damped by RSI extremes; rebalance every 4 bars past a 3.5%-of-equity
  no-trade band to keep fee churn low.
- Mild EMA-breadth regime overlay trims exposure toward 88% in broad
  downtrends.
- Crash-only protection: 18-ATR trailing stop / 20% hard loss limit with
  an 8-bar cooldown, and brief de-risking after three losing exits.
  Position cap 24% of equity.

Validated on the kit's dev window and its mirror image (uptrend check)
over rolling 72h windows: mean excess over equal-weight buy-and-hold
+0.23% (dev) / +0.01% (mirror), worst window −0.45%, ~20 trades/window.

## Run

The harness speaks newline JSON on stdin/stdout:

```sh
python3 main.py
```
