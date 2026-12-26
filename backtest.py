"""Causal strategy signals and long-only, cash-backed daily simulation."""

from dataclasses import asdict, dataclass
from operator import ge, gt, le, lt

import numpy as np
import pandas as pd

from indicators import ema, technicals
from metrics import finite, mean_interval, performance_price, return_metrics, session_series

PREDICATES = {">": gt, ">=": ge, "<": lt, "<=": le}
FEATURES = (
    "RSI",
    "MACD",
    "Histogram",
    "EMA 20 difference %",
    "EMA 50 difference %",
    "EMA 200 difference %",
    "SMA 20 difference %",
    "SMA 50 difference %",
    "Return 1D %",
    "Return 3D %",
    "Return 5D %",
    "Return 10D %",
    "Relative volume",
    "ATR %",
    "Relative strength %",
    "Bullish benchmark",
    "Breakout %",
    "Prior support distance %",
    "EMA 20 crossover",
)


def features(bars: pd.DataFrame, benchmark: pd.Series | None = None) -> pd.DataFrame:
    indicators = technicals(bars)
    close = bars.close
    for label in ("EMA 20", "EMA 50", "EMA 200", "SMA 20", "SMA 50"):
        indicators[f"{label} difference %"] = (close / indicators[label] - 1) * 100
    for days in (1, 3, 5, 10):
        indicators[f"Return {days}D %"] = close.pct_change(days) * 100
    indicators["ATR %"] *= 100
    indicators["Breakout %"] = (close / bars.high.shift().rolling(20).max() - 1) * 100
    indicators["Prior support distance %"] = (close / bars.low.shift().rolling(20).min() - 1) * 100
    difference = indicators["EMA 20"] - indicators["EMA 50"]
    indicators["EMA 20 crossover"] = (
        ((difference > 0) & (difference.shift() <= 0))
        .astype(float)
        .where(difference.shift().notna())
    )
    indicators["Relative strength %"] = np.nan
    indicators["Bullish benchmark"] = np.nan
    if benchmark is not None:
        benchmark = session_series(benchmark)
        indexed = benchmark.reindex(session_series(close).index)
        aligned = pd.Series(indexed.to_numpy(), index=close.index)
        indicators["Relative strength %"] = (
            (close / close.shift(20)) / (aligned / aligned.shift(20)) - 1
        ) * 100
        mid, long = ema(aligned, 50), ema(aligned, 200)
        indicators["Bullish benchmark"] = (
            ((aligned > mid) & (mid > long)).astype(float).where(aligned.notna() & long.notna())
        )
    return indicators


def conditions(frame: pd.DataFrame, clauses: list[tuple], join: str) -> pd.Series:
    if not clauses or join not in {"AND", "OR"}:
        raise ValueError("Specify at least one rule and an AND/OR combination.")
    evaluated = []
    for column, comparison, threshold in clauses:
        if column not in FEATURES or comparison not in PREDICATES or not np.isfinite(threshold):
            raise ValueError("Invalid research condition.")
        series = frame[column]
        evaluated.append(PREDICATES[comparison](series, threshold) & series.notna())
    mask = pd.concat(evaluated, axis=1)
    return mask.all(axis=1) if join == "AND" else mask.any(axis=1)


@dataclass(frozen=True)
class Execution:
    capital: float = 10000
    holding_days: int = 15
    allocation: float = 1.0
    stop: float = 0.0
    target: float = 0.0
    fee: float = 1
    slippage_bps: int = 5
    max_positions: int = 1
    reinvest: bool = True

    def __post_init__(self):
        numbers = [
            self.capital,
            self.holding_days,
            self.allocation,
            self.stop,
            self.target,
            self.fee,
            self.slippage_bps,
            self.max_positions,
        ]
        if (
            not all(np.isfinite(numbers))
            or not 0 < self.capital
            or not 1 <= self.holding_days <= 252
            or not 0 < self.allocation <= 1
            or not 0 <= self.stop < 1
            or not 0 <= self.target
            or not 0 <= self.fee
            or not 0 <= self.slippage_bps <= 1000
            or not 1 <= self.max_positions <= 20
        ):
            raise ValueError("Check the capital, costs, position limits and exit settings.")


def simulate(
    bars: pd.DataFrame,
    entries: pd.Series,
    config: Execution,
    exits: pd.Series | None = None,
    benchmark: pd.Series | None = None,
    *,
    check_cancel=None,
) -> dict:
    """Trade a completed-bar signal at the next open; conservatively order OHLC extremes."""
    if bars.empty or not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError("Simulation requires ordered unique historical bars.")
    prices = bars[["open", "high", "low", "close"]]
    if (
        not np.isfinite(prices.to_numpy()).all()
        or (prices <= 0).any().any()
        or (bars.high < prices.max(axis=1)).any()
        or (bars.low > prices.min(axis=1)).any()
    ):
        raise ValueError("Check for missing, nonpositive or inconsistent prices.")
    entries = entries.reindex(bars.index).fillna(False).astype(bool).shift(fill_value=False)
    exits = (
        exits.reindex(bars.index).fillna(False).astype(bool).shift(fill_value=False)
        if exits is not None
        else pd.Series(False, index=bars.index)
    )
    slip = config.slippage_bps / 10000
    cash, marked = config.capital, config.capital
    active: list[dict] = []
    trades: list[dict] = []
    equity, exposure = [], []
    for i, (date, bar) in enumerate(bars.iterrows()):
        if check_cancel and i % 128 == 0:
            check_cancel()
        remaining = []
        opened = bool(active)
        for position in active:
            stop, target = position["Stop"], position["Target"]
            hit_stop, hit_target = (
                stop is not None and bar.open <= stop,
                target is not None and bar.open >= target,
            )
            reason = "Stop gap" if hit_stop else "Target gap" if hit_target else ""
            if not reason and exits.iloc[i]:
                reason = "Exit signal"
            if reason:
                cash += close_trade(trades, position, date, i, bar.open, reason, config)
            else:
                remaining.append(position)
        active = remaining

        # Do not assume proceeds from later intraday exits are available at the open.
        if entries.iloc[i] and len(active) < config.max_positions and i < len(bars) - 1:
            paid = float(bar.open) * (1 + slip)
            available = cash - config.fee * (len(active) + 1)
            budget = min(
                available, (marked if config.reinvest else config.capital) * config.allocation
            )
            quantity = max(0, int((budget - config.fee) // paid))
            if quantity > 0:
                cash -= paid * quantity + config.fee
                active.append(
                    {
                        "Entry date": date.isoformat(),
                        "Entry price": paid,
                        "Quantity": quantity,
                        "Index": i,
                        "Stop": paid * (1 - config.stop) if config.stop else None,
                        "Target": paid * (1 + config.target) if config.target else None,
                    }
                )
                opened = True

        remaining = []
        for position in active:
            stop, target = position["Stop"], position["Target"]
            if stop is not None and bar.low <= stop:
                price, reason = min(float(bar.open), stop), "Stop"
            elif target is not None and bar.high >= target:
                price, reason = target, "Target"
            elif i - position["Index"] + 1 >= config.holding_days or i == len(bars) - 1:
                price = float(bar.close)
                reason = (
                    "Time limit"
                    if i - position["Index"] + 1 >= config.holding_days
                    else "End of sample"
                )
            else:
                remaining.append(position)
                continue
            cash += close_trade(trades, position, date, i, price, reason, config)
        active = remaining
        marked = cash + sum(position["Quantity"] * bar.close for position in active)
        exposure.append(opened)
        equity.append({"timestamp": date, "Equity": marked, "Cash": cash})
    path = pd.DataFrame(equity).set_index("timestamp")
    trade_frame = pd.DataFrame(trades)
    previous = path.Equity.shift(fill_value=config.capital)
    daily = path.Equity / previous - 1
    baseline = pd.concat(
        [pd.Series([config.capital]), path.Equity.reset_index(drop=True)], ignore_index=True
    )
    metrics = return_metrics(
        daily,
        baseline,
        trade_frame.get("Return", pd.Series(dtype=float)),
        trade_pnl=trade_frame.get("P&L"),
    )
    metrics["Time in market"] = float(np.mean(exposure))
    if benchmark is not None:
        benchmark_aligned = session_series(benchmark).reindex(session_series(bars.close).index)
        if benchmark_aligned.notna().all() and not benchmark_aligned.empty:
            index_growth = benchmark_aligned / benchmark_aligned.iloc[0]
            path["Benchmark"] = index_growth.to_numpy() * config.capital
            metrics["Benchmark return"] = finite(index_growth.iloc[-1] - 1)
            metrics["Benchmark relative (pp)"] = (
                metrics["Total return"] - metrics["Benchmark return"]
            )
    return {"equity": path, "trades": trade_frame, "metrics": metrics, "execution": asdict(config)}


def close_trade(
    trades: list, position: dict, date, index: int, price: float, reason: str, config: Execution
):
    quantity = position["Quantity"]
    slip = config.slippage_bps / 10000
    sold = price * (1 - slip)
    cost = position["Entry price"] * quantity + config.fee
    proceeds = sold * quantity - config.fee
    trades.append(
        {key: value for key, value in position.items() if key != "Index"}
        | {
            "Exit date": date.isoformat(),
            "Exit price": sold,
            "Sessions": index - position["Index"] + 1,
            "Reason": reason,
            "Fees": 2 * config.fee,
            "Slippage": (position["Entry price"] / (1 + slip) + price) * slip * quantity,
            "P&L": proceeds - cost,
            "Return": proceeds / cost - 1,
        }
    )
    return proceeds


def event_study(
    bars: pd.DataFrame,
    signal: pd.Series,
    *,
    horizons=(1, 5, 10, 20, 60),
    benchmark: pd.Series | None = None,
    missing_sessions: tuple[str, ...] = (),
    check_cancel=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    price = performance_price(bars)
    prices_by_session = session_series(price)
    labels = (
        price.index.tz_convert("America/New_York").tz_localize(None).normalize()
        if isinstance(price.index, pd.DatetimeIndex) and price.index.tz is not None
        else price.index
    )
    if missing_sessions:
        prices_by_session = prices_by_session.reindex(
            prices_by_session.index.union(pd.DatetimeIndex(missing_sessions))
        )
    benchmark_by_session = (
        session_series(benchmark).reindex(prices_by_session.index)
        if benchmark is not None
        else None
    )
    mask = signal.reindex(bars.index).fillna(False)
    samples = pd.DataFrame(index=bars.index)
    rows = []
    for steps in horizons:
        if check_cancel:
            check_cancel()
        valid_window = prices_by_session.rolling(steps + 1).count().shift(-steps).eq(steps + 1)
        outcome = (prices_by_session.shift(-steps) / prices_by_session - 1).where(valid_window)
        forward = pd.Series(outcome.reindex(labels).to_numpy(), index=bars.index)
        selected = forward[mask].dropna()
        lower, upper = mean_interval(selected)
        paired = pd.DataFrame()
        if benchmark_by_session is not None:
            benchmark_return = benchmark_by_session.shift(-steps) / benchmark_by_session - 1
            aligned = pd.Series(benchmark_return.reindex(labels).to_numpy(), index=bars.index)
            paired = pd.concat(
                [selected.rename("Asset"), aligned.rename("Benchmark")], axis=1, join="inner"
            ).dropna()
        rows.append(
            {
                "Sessions": steps,
                "Events": len(selected),
                "Baseline observations": int(forward.count()),
                "Average": finite(selected.mean()),
                "Median": finite(selected.median()),
                "10th percentile": finite(selected.quantile(0.1)),
                "Loss frequency": finite((selected < 0).mean()),
                "Unconditional": finite(forward.mean()),
                "Benchmark matches": len(paired),
                "Benchmark median": finite(paired.Benchmark.median()) if not paired.empty else None,
                "Median excess": finite((paired.Asset - paired.Benchmark).median())
                if not paired.empty
                else None,
                "95% lower (naive)": lower,
                "95% upper (naive)": upper,
            }
        )
        samples[f"{steps}D"] = selected
    return pd.DataFrame(rows), samples.dropna(how="all")
