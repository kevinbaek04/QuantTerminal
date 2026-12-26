"""Interactive replay of one year of synthetic daily prices."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from backtest import Execution, event_study, simulate
from market import RULES, SCENARIOS, sample, signal

st.set_page_config(page_title="QuantTerminal", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
<style>
[data-testid="stMainBlockContainer"] {padding-top: 3.5rem; padding-bottom: 3rem; max-width: 1550px;}
[data-testid="stSidebarUserContent"] {padding-top: 2rem;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.65rem;}
[data-testid="stMetricLabel"] p {font-size: .85rem;}
</style>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("QuantTerminal")
    st.caption("Backtesting  /  Synthetic data")
    scenario = st.selectbox("Price series", list(SCENARIOS))
    rule = st.selectbox("Entry rule", RULES)
    window = st.slider("Lookback (sessions)", 5, 30, 10)
    days = st.slider("Maximum hold (sessions)", 1, 60, 15)
    st.divider()
    st.markdown("**Execution**")
    stop = st.slider("Stop loss (%)", 0, 20, 5, help="Set to zero to remove the stop.")
    slip = st.slider("Slippage per side (bp)", 0, 50, 5)
    fee = st.number_input("Fee per order ($)", 0.0, 50.0, 1.0, step=0.5)
    st.caption("Starting cash $10,000. One long position at a time. No borrowing.")

bars = sample(scenario)
entries, overlays = signal(bars, rule, window)
config = Execution(holding_days=days, stop=stop / 100, fee=fee, slippage_bps=slip)
run = simulate(bars, entries, config, benchmark=bars.close)
path, trades, metrics = run["equity"], run["trades"], run["metrics"]
explanation = {
    "EMA crossover": f"The {window}-day EMA crosses above the {3 * window}-day EMA.",
    "Range breakout": f"The close exceeds the highest high of the previous {window} sessions.",
    "RSI recovery": f"The {window}-day RSI crosses above 30.",
}
st.title(rule)
st.caption(explanation[rule] + " Orders fill at the next open. All 252 sessions are simulated.")
fields = ["Total return", "Benchmark return", "Maximum drawdown", "Trades", "Win rate"]
labels = ["Strategy", "Buy and hold", "Max drawdown", "Trades", "Win rate"]
for col, label, key in zip(st.columns(5), labels, fields):
    value = metrics[key]
    if key == "Trades":
        display = str(value)
    else:
        display = f"{value:.2%}" if value is not None else "—"
    col.metric(label, display)

fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.62, 0.38]
)
fig.add_trace(
    go.Candlestick(
        x=bars.index,
        open=bars.open,
        high=bars.high,
        low=bars.low,
        close=bars.close,
        name="Price",
        showlegend=False,
        increasing_line_color="#168875",
        decreasing_line_color="#cf5745",
    ),
    row=1,
    col=1,
)
for color, (label, values) in zip(["#3068ca", "#d58b17"], overlays.items()):
    fig.add_trace(
        go.Scatter(x=bars.index, y=values, name=label, line=dict(color=color, width=1.7)),
        row=1,
        col=1,
    )
if not trades.empty:
    for side, symbol, color in [
        ("Entry", "triangle-up", "#007567"),
        ("Exit", "triangle-down", "#b63e34"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(trades[f"{side} date"]),
                y=trades[f"{side} price"],
                name=side,
                mode="markers",
                marker=dict(size=13, symbol=symbol, color=color, line=dict(color="white", width=1)),
                hovertemplate="%{x|%b %d} · $%{y:.2f}",
            ),
            row=1,
            col=1,
        )
for col, label, color, dash in [
    ("Equity", "Strategy", "#007567", "solid"),
    ("Benchmark", "Buy and hold", "#8390a4", "dot"),
]:
    fig.add_trace(
        go.Scatter(
            x=path.index,
            y=path[col],
            name=label,
            line=dict(color=color, dash=dash, width=2),
            hovertemplate="%{x|%b %d} · $%{y:,.2f}",
        ),
        row=2,
        col=1,
    )
fig.update_xaxes(
    rangeslider_visible=False,
    rangebreaks=[dict(bounds=["sat", "mon"])],
    showgrid=False,
    tickformat="%b",
    dtick="M1",
)
fig.update_yaxes(row=1, col=1, title_text="Price ($)")
fig.update_yaxes(row=2, col=1, title_text="Equity ($)", tickformat=",.0f")
fig.update_layout(
    height=505,
    margin=dict(t=5, b=0, l=10, r=10),
    legend=dict(orientation="h", y=1.01, yanchor="bottom"),
    hovermode="x",
    dragmode="zoom",
)
st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

ledger, study, assumptions = st.tabs(["Trades", "Signal study", "How fills work"])
with ledger:
    if trades.empty:
        st.info("No orders filled. Try a shorter lookback or another price series.")
    else:
        table = trades.copy()
        for name in ("Entry date", "Exit date"):
            table[name] = table[name].str[:10]
        columns = [
            "Entry date",
            "Exit date",
            "Quantity",
            "Entry price",
            "Exit price",
            "Reason",
            "Sessions",
            "Fees",
            "Slippage",
            "P&L",
        ]
        st.dataframe(table[columns].round(2), hide_index=True, width="stretch")
        st.download_button(
            "Download trades", table.to_csv(index=False), "simulated-trades.csv", "text/csv"
        )
with study:
    st.write("What happened after each signal, including signals while a position was open?")
    summary, _ = event_study(bars, entries)
    report = summary[["Sessions", "Events", "Average", "Median", "Unconditional"]].copy()
    for field in ("Average", "Median", "Unconditional"):
        report[field] = report[field].map(lambda x: f"{x:.2%}" if pd.notna(x) else "—")
    st.dataframe(
        report.rename(columns={"Unconditional": "All sessions, mean"}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Close-to-close returns before costs. Windows may overlap. Incomplete windows are excluded."
    )
with assumptions:
    st.markdown("""
    * Each series uses a fixed seed and weekday labels. The dates ignore exchange holidays.
    * The simulator buys whole shares at the next open, reserving fees for entry and exit.
      It skips new entries on the last day and closes remaining positions at the final close.
    * A stop triggers at the stop price or at the opening price if the market gaps below it.
      Slippage applies on both sides. A time exit uses the closing price.
    * Buy and hold tracks the first close to the last close without fees or slippage.
      The drawdown calculation includes starting cash.
    """)
