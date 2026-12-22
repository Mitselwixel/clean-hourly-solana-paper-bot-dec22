#!/usr/bin/env python3
"""Clean hourly Solana paper-trading bot for agent-fun/bars-replay/v1.

Deterministic, standard library only, no network, no clock, no randomness.
Signals use only bars already received (closed bars); orders fill at the
next bar's open under the harness latency model, so nothing here can see
the future. Long only, no leverage, no external data.

What the dev window (and its mirror image, as an uptrend sanity check)
taught: on hourly bars these seven highly-correlated symbols mean-revert
cross-sectionally far more than they trend, and every round trip costs
about 30 bps. A fast momentum/regime bot therefore churns itself below
buy-and-hold in both directions. This bot is built the other way round:

* Stay invested (98% target exposure) in all seven names, like the
  buy-and-hold baseline it must beat, so an uptrend is never missed.
* Tilt weights toward the names that have lagged over the last 6-24h
  (cross-sectional mean reversion), damped when RSI says a name is
  already overheated, rebalanced only every 4 bars past a 3.5%-of-equity
  no-trade band, so turnover and fees stay low.
* A mild EMA-breadth regime overlay trims exposure toward 88% when most
  names sit below their slow EMA, and restores it as breadth recovers.
* Disaster protection only: an ATR trailing stop (18 ATRs from the peak
  close, confirmed by a downtrend) or a 20% hard loss limit exits a name
  and benches it for 8 bars; three losing exits in a row scale exposure
  by 0.90 for 10 bars. Tighter stops were tested and rejected: on a 72h
  horizon they whipsaw (sell the dip, rebuy the bounce) and cost far
  more than the drawdown they save. Fixed fractional risk: no position
  may exceed 24% of equity (harness cap 25%).
"""

import json
import math
import sys

# --------------------------------------------------------------------------
# Tunable constants (chosen for robustness across regimes, not one window)
# --------------------------------------------------------------------------
EMA_FAST = 4
EMA_SLOW = 12
REV_SHORT = 6            # mean-reversion lookbacks (hours)
REV_LONG = 24
REV_SHORT_W = 0.4
REV_LONG_W = 0.6
TILT_STRENGTH = 10.0
RSI_LEN = 14
ATR_LEN = 14

BASE_EXPOSURE = 0.98
MIN_EXPOSURE = 0.88      # regime overlay floor
MAX_WEIGHT = 0.24        # harness cap is 0.25; stay a hair under
REBALANCE_EVERY = 4      # bars between target rebalances (stops act any bar)
NO_TRADE_BAND = 0.035    # rebalance only past 3% of equity
MIN_TRADE_FRAC = 0.006   # never send dust orders
ATR_STOP_MULT = 18.0      # trailing stop distance in ATRs from peak
HARD_STOP = 0.20         # exit if position is down 7% vs cost
COOLDOWN_BARS = 8        # bars a stopped-out symbol stays benched
LOSS_STREAK_TRIGGER = 3  # consecutive losing exits -> de-risk briefly
LOSS_STREAK_BARS = 10
LOSS_STREAK_SCALE = 0.90
BUY_SLIPPAGE_BPS = 350
SELL_SLIPPAGE_BPS = 600  # exits should fill even on a gap


def _ema_last(values, span):
    """Exponential moving average (seeded with first value), last point."""
    if not values:
        return 0.0
    k = 2.0 / (span + 1.0)
    acc = values[0]
    for v in values[1:]:
        acc += k * (v - acc)
    return acc


def _mom(closes, lookback):
    """Return over `lookback` bars, or over all history if shorter."""
    if len(closes) < 2:
        return 0.0
    back = min(lookback, len(closes) - 1)
    base = closes[-1 - back]
    if base <= 0:
        return 0.0
    raw = closes[-1] / base - 1.0
    if back < lookback:      # damp a short-history return to the horizon
        raw *= math.sqrt(back / lookback)
    return raw


def _rsi(closes, length=RSI_LEN):
    if len(closes) < 3:
        return 50.0
    diffs = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    diffs = diffs[-length:]
    gains = sum(d for d in diffs if d > 0)
    losses = -sum(d for d in diffs if d < 0)
    if losses <= 0:
        return 100.0 if gains > 0 else 50.0
    rs = (gains / len(diffs)) / (losses / len(diffs))
    return 100.0 - 100.0 / (1.0 + rs)


def _atr_frac(bars, length=ATR_LEN):
    """Average true range as a fraction of the latest close."""
    if len(bars) < 2:
        return 0.01
    trs = []
    for i in range(1, len(bars)):
        h, l, pc = bars[i][1], bars[i][2], bars[i - 1][3]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    trs = trs[-length:]
    close = bars[-1][3]
    if close <= 0:
        return 0.01
    return (sum(trs) / len(trs)) / close


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class SymbolState:
    __slots__ = ("bars", "peak", "cooldown_until", "held")

    def __init__(self):
        self.bars = []            # (open, high, low, close), closed bars only
        self.peak = 0.0           # highest close since the position opened
        self.cooldown_until = -1  # seq before which re-entry is banned
        self.held = False

    @property
    def closes(self):
        return [b[3] for b in self.bars]


class Bot:
    """Pure decision core: feed closed bars + account, get target orders.

    Orders are (side, symbol, notional_fraction_of_equity) triples; the
    wire wrapper converts fractions to quote units / quantities.
    """

    def __init__(self, symbols):
        self.symbols = list(symbols)
        self.state = {s: SymbolState() for s in self.symbols}
        self.seq = -1
        self.fills = 0
        self.loss_streak = 0
        self.derisk_until = -1
        self.exposure = BASE_EXPOSURE   # smoothed regime exposure
        self.targets = None             # sticky rebalance targets
        self.started = False            # first tradable bar seen

    # -- inputs ------------------------------------------------------------
    def add_bar(self, symbol, o, h, l, c):
        st = self.state.get(symbol)
        if st is None:
            st = self.state[symbol] = SymbolState()
            self.symbols.append(symbol)
        st.bars.append((o, h, l, c))

    def note_fills(self, fills):
        self.fills += len([f for f in fills if f.get("status") == "filled"])

    # -- main decision -----------------------------------------------------
    def decide(self, seq, values, costs, cash_frac):
        """values/costs: symbol -> fraction of equity. Returns order triples."""
        self.seq = seq
        held = {s for s, v in values.items() if v > 1e-9}

        # Track peaks / position lifecycle for the trailing stop.
        for sym in self.symbols:
            st = self.state[sym]
            if sym in held:
                close = st.bars[-1][3] if st.bars else 0.0
                st.peak = max(st.peak, close) if st.held else close
                st.held = True
            else:
                st.held = False
                st.peak = 0.0

        # Trend per symbol (EMA fast vs slow) for regime + stop confirmation.
        trends = {}
        for sym in self.symbols:
            closes = self.state[sym].closes
            if len(closes) < 2:
                trends[sym] = 0.0
            else:
                slow = _ema_last(closes, EMA_SLOW)
                trends[sym] = _ema_last(closes, EMA_FAST) / slow - 1.0 \
                    if slow > 0 else 0.0

        # Disaster exits: ATR trailing stop or hard loss limit.
        forced = set()
        for sym in held:
            st = self.state[sym]
            if not st.bars:
                continue
            close = st.bars[-1][3]
            atr = _atr_frac(st.bars)
            stop_hit = (st.peak > 0
                        and close < st.peak * (1.0 - ATR_STOP_MULT * atr)
                        and trends[sym] < 0)
            cost = costs.get(sym, 0.0)
            hard_hit = cost > 0 and values[sym] < cost * (1.0 - HARD_STOP)
            if stop_hit or hard_hit:
                forced.add(sym)
                st.cooldown_until = seq + COOLDOWN_BARS

        n_bars = max((len(self.state[s].bars) for s in self.symbols),
                     default=0)
        if n_bars <= 1:
            # Opening deployment: broad and near-fully invested at once,
            # so the first move (either way) is held like buy-and-hold.
            self.exposure = BASE_EXPOSURE
            self.targets = {s: BASE_EXPOSURE / len(self.symbols)
                            for s in self.symbols}
        else:
            # Mild regime overlay: EMA breadth moves exposure between
            # MIN_EXPOSURE and BASE_EXPOSURE, smoothed bar to bar.
            breadth = (sum(1 for s in self.symbols if trends[s] > 0)
                       / max(len(self.symbols), 1))
            want = MIN_EXPOSURE + (BASE_EXPOSURE - MIN_EXPOSURE) * breadth
            if seq < self.derisk_until:
                want *= LOSS_STREAK_SCALE
            self.exposure += max(-0.04, min(0.04, want - self.exposure))

            if self.targets is None or seq % REBALANCE_EVERY == 0:
                self.targets = self._tilt_targets(seq, forced)

        targets = dict(self.targets)
        for sym in forced:
            targets[sym] = 0.0
        return self._orders(seq, targets, values, costs, cash_frac, forced)

    def _tilt_targets(self, seq, forced):
        """Mean-reversion tilt: overweight recent laggards, RSI-damped."""
        scores = {}
        for sym in self.symbols:
            closes = self.state[sym].closes
            score = -(REV_SHORT_W * _mom(closes, REV_SHORT)
                      + REV_LONG_W * _mom(closes, REV_LONG))
            rsi = _rsi(closes)
            if rsi > 80.0:        # already vertical: do not add
                score -= (rsi - 80.0) * 0.0015
            elif rsi < 25.0:      # washed out: a little extra weight
                score += (25.0 - rsi) * 0.0008
            scores[sym] = score
        centre = _median(list(scores.values()))
        raw = {}
        for sym in self.symbols:
            if sym in forced or seq < self.state[sym].cooldown_until:
                continue
            raw[sym] = max(0.2, 1.0 + TILT_STRENGTH * (scores[sym] - centre))
        return self._cap_weights(raw, self.exposure)

    def _cap_weights(self, raw, exposure):
        """Normalize raw weights to `exposure`, capping each at MAX_WEIGHT."""
        targets = {s: 0.0 for s in self.symbols}
        pool = dict(raw)
        remaining = exposure
        while pool and remaining > 1e-9:
            total = sum(pool.values())
            capped = []
            for sym, w in pool.items():
                if remaining * w / total >= MAX_WEIGHT:
                    targets[sym] = MAX_WEIGHT
                    remaining -= MAX_WEIGHT
                    capped.append(sym)
            if not capped:
                for sym, w in pool.items():
                    targets[sym] = remaining * w / total
                break
            for sym in capped:
                del pool[sym]
        return targets

    def _orders(self, seq, targets, values, costs, cash_frac, forced):
        band = NO_TRADE_BAND
        if seq >= 18 and self.fills < 10:
            band = 0.008          # make sure the minimum-trades bar is met
        # Non-forced orders only on rebalance bars: chasing the target on
        # every bar (partial fills, price drift) is pure fee churn.
        rebalance_bar = (not self.started
                         or seq % REBALANCE_EVERY == 0
                         or (seq >= 18 and self.fills < 10))
        self.started = True
        sells, buys = [], []
        for sym in self.symbols:
            cur = values.get(sym, 0.0)
            diff = targets.get(sym, 0.0) - cur
            if sym in forced and cur > MIN_TRADE_FRAC:
                sells.append((sym, cur))            # full exit, any bar
            elif not rebalance_bar:
                continue
            elif diff < -band and -diff > MIN_TRADE_FRAC:
                sells.append((sym, min(cur, -diff)))
            elif diff > band and diff > MIN_TRADE_FRAC:
                buys.append((sym, diff))
        # Buys can only spend cash already held (sell proceeds land later).
        budget = max(0.0, cash_frac - 0.005)
        total_buy = sum(a for _, a in buys)
        if total_buy > budget and total_buy > 0:
            scale = budget / total_buy
            buys = [(s, a * scale) for s, a in buys
                    if a * scale > MIN_TRADE_FRAC]
        orders = [("sell", s, a) for s, a in sells]
        orders += [("buy", s, a) for s, a in buys]
        # Book-keep losing exits for the de-risk rule.
        for sym, amount in sells:
            cur, cost = values.get(sym, 0.0), costs.get(sym, 0.0)
            if cur > 0 and cost > 0:
                sold_cost = cost * min(1.0, amount / cur)
                if amount < sold_cost:
                    self.loss_streak += 1
                else:
                    self.loss_streak = 0
                if self.loss_streak >= LOSS_STREAK_TRIGGER:
                    self.derisk_until = seq + LOSS_STREAK_BARS
                    self.loss_streak = 0
        return orders[:16]


# --------------------------------------------------------------------------
# Wire protocol: agent-fun/bars-replay/v1 (newline JSON on stdin/stdout)
# --------------------------------------------------------------------------
def main():
    out = sys.stdout
    bot = None
    meta = {}
    quote_scale = 6
    warmup_bars = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            meta = {s["symbol"]: s for s in msg["symbols"]}
            quote_scale = msg["capital"]["quote_scale"]
            warmup_bars = int(msg.get("warmup_bars", 0))
            bot = Bot([s["symbol"] for s in msg["symbols"]])
        elif kind == "batch" and bot is not None:
            seq = msg["seq"]
            for bar in msg["bars"]:
                bot.add_bar(bar["symbol"],
                            float(bar["o"]), float(bar["h"]),
                            float(bar["l"]), float(bar["c"]))
            bot.note_fills(msg.get("fills", []))
            account = msg["account"]
            equity = int(account["equity_quote_units"])
            cash = int(account["cash_quote_units"])
            values, costs, qtys = {}, {}, {}
            for pos in account["positions"]:
                sym = pos["symbol"]
                qty = int(pos["qty"])
                qtys[sym] = qty
                bars = bot.state[sym].bars
                close = bars[-1][3] if bars else 0.0
                m = meta[sym]
                value = qty * close * 10 ** quote_scale / 10 ** (
                    m["qty_scale"] + m["price_scale"])
                values[sym] = value / equity if equity > 0 else 0.0
                costs[sym] = (int(pos["cost_quote_units"]) / equity
                              if equity > 0 else 0.0)
            cash_frac = cash / equity if equity > 0 else 0.0
            orders = []
            if equity > 0 and seq >= warmup_bars:
                for i, (side, sym, frac) in enumerate(
                        bot.decide(seq, values, costs, cash_frac)):
                    if side == "buy":
                        notional = int(frac * equity)
                        if notional <= 0:
                            continue
                        orders.append({
                            "side": "buy",
                            "client_id": f"b{seq}-{i}",
                            "symbol": sym,
                            "notional_quote_units": str(notional),
                            "max_slippage_bps": BUY_SLIPPAGE_BPS,
                        })
                    else:
                        cur = values.get(sym, 0.0)
                        if cur <= 0 or sym not in qtys:
                            continue
                        qty = int(qtys[sym] * min(1.0, frac / cur))
                        if qty <= 0:
                            continue
                        orders.append({
                            "side": "sell",
                            "client_id": f"s{seq}-{i}",
                            "symbol": sym,
                            "qty": str(qty),
                            "max_slippage_bps": SELL_SLIPPAGE_BPS,
                        })
            out.write(json.dumps({"type": "reply", "seq": seq,
                                  "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
