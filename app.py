"""Stock Return Prediction at Scale: a step-by-step guided dashboard.

Reads the files exported by the PySpark notebook (section 7) from ./export.
If they are missing, it runs on clearly-labelled SYNTHETIC demo data so the app always works.

The app follows the project in order (1 -> 8). Every chart and table has a short
"What it shows / How to read it / In this run" box so a newcomer can follow.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Stock Return Prediction at Scale", page_icon="📈", layout="wide")

EXPORT = Path(__file__).parent / "export"
PPY = 252 / 21  # monthly rebalances per year
Q = 0.10        # long the top 10 %, short the bottom 10 %
COLORS = {"Ridge": "#60a5fa", "RandomForest": "#34d399", "GBT": "#f472b6", "SPY": "#fbbf24", "Universe": "#94a3b8"}
REGIME_COLORS = {"Calm": "#34d399", "Normal": "#60a5fa", "Stress": "#f87171"}
ORDER = ["Calm", "Normal", "Stress"]
FEATS = ["ret_5", "ret_21", "ret_63", "mom_12_1", "vol_21", "vol_63", "range_21",
         "ma_50_ratio", "ma_200_ratio", "dd_252", "rsi_14", "log_dvol_21", "vol_z"]
FEAT_TABLE = pd.DataFrame([
    ("ret_5, ret_21, ret_63", "Momentum / reversal", "Return over the last 1 week, 1 month, 3 months"),
    ("mom_12_1", "Momentum", "Return from 12 months ago to 1 month ago (skips the last month, a classic factor)"),
    ("vol_21, vol_63", "Risk", "How much the daily return jumps around (rolling volatility)"),
    ("range_21", "Risk", "Average daily high-low range relative to the price"),
    ("ma_50_ratio, ma_200_ratio", "Trend", "Price compared with its 50-day and 200-day moving average"),
    ("dd_252", "Trend", "How far the price is below its 1-year high (drawdown)"),
    ("rsi_14", "Pressure", "Relative Strength Index: buying vs selling pressure"),
    ("log_dvol_21", "Liquidity", "Log of the dollar volume traded (how easy to trade)"),
    ("vol_z", "Liquidity", "Is volume unusually high compared with the last 3 months?"),
], columns=["Feature", "Family", "Meaning"])
MODEL_DOC = {
    "Ridge": "Linear regression with a penalty (L2). The simple baseline every fancier model must beat.",
    "RandomForest": "Many decision trees voting together. Can capture non-linear effects and interactions.",
    "GBT": "Gradient-Boosted Trees: trees built one after another, each fixing the previous one's errors.",
}
TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "JNJ", "XOM", "PG", "V", "UNH", "HD", "MA", "CVX",
           "ABBV", "PFE", "KO", "PEP", "MRK", "WMT", "BAC", "CSCO", "ORCL", "MCD", "DIS", "ADBE", "CRM", "NKE", "INTC",
           "T", "VZ", "CMCSA", "TXN", "QCOM", "HON", "UPS", "LOW", "IBM", "CAT", "GE", "MMM", "AXP", "GS", "BLK",
           "AMGN", "MDT", "COST", "SBUX", "BA"]

STEPS = ["1. The question", "2. Data & features", "3. Training the models", "4. Backtest: would it make money?",
         "5. Is the signal real?", "6. Market regimes", "7. Latest stock scores", "8. Conclusions & limits"]

st.markdown("""
<style>
div[data-testid="stMetric"]{background:rgba(148,163,184,.10);padding:.8rem 1rem;border-radius:12px;border:1px solid rgba(148,163,184,.2)}
.demo{background:#7c2d12;color:#fed7aa;padding:.6rem 1rem;border-radius:10px;margin-bottom:1rem;font-size:.92rem}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- small UI helpers
def explain(what, read, here=None):
    """Standard explanation box shown under every chart / table."""
    txt = f"**What it shows.** {what}\n\n**How to read it.** {read}"
    if here:
        txt += f"\n\n**In this run.** {here}"
    st.info(txt, icon="💡")


def show(fig, h=400):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------------- metrics (same logic as the notebook)
def perf(r):
    r = pd.Series(r).dropna()
    if len(r) < 3:
        return dict(ann_return=np.nan, ann_vol=np.nan, sharpe=np.nan, max_drawdown=np.nan, hit_rate=np.nan)
    cum = (1 + r).cumprod()
    return dict(ann_return=cum.iloc[-1] ** (PPY / len(r)) - 1, ann_vol=r.std() * np.sqrt(PPY),
                sharpe=r.mean() / r.std() * np.sqrt(PPY) if r.std() > 0 else np.nan,
                max_drawdown=(cum / cum.cummax() - 1).min(), hit_rate=(r > 0).mean())


@st.cache_data(show_spinner=False)
def long_short(p, q):
    """Gross long-short returns + turnover. Costs are applied later so the cost slider is instant."""
    rows, prev_L, prev_S = [], set(), set()
    for d, g in p.sort_values("date").groupby("date"):
        g = g.sort_values("pred")
        k = max(int(len(g) * q), 1)
        S, L = g.head(k), g.tail(k)
        Ls, Ss = set(L["ticker"]), set(S["ticker"])
        fL, fS = 1 - len(Ls & prev_L) / k, 1 - len(Ss & prev_S) / k
        rows.append({"date": d, "gross": L["fwd_ret"].mean() - S["fwd_ret"].mean(), "long_only": L["fwd_ret"].mean(),
                     "universe": g["fwd_ret"].mean(), "turnover": fL + fS})
        prev_L, prev_S = Ls, Ss
    return pd.DataFrame(rows).set_index("date")


@st.cache_data(show_spinner=False)
def ic_by_date(p):
    return p.groupby("date").apply(lambda g: g["pred"].rank().corr(g["fwd_ret"].rank())).rename("ic")


@st.cache_data(show_spinner=False)
def placebo(p, q, n=300):
    rng = np.random.default_rng(0)
    groups = [g["fwd_ret"].to_numpy() for _, g in p.groupby("date")]
    out = []
    for _ in range(n):
        r = []
        for x in groups:
            k = max(int(len(x) * q), 1)
            idx = rng.permutation(len(x))
            r.append(x[idx[:k]].mean() - x[idx[k:2 * k]].mean())
        r = np.array(r)
        out.append(r.mean() / r.std() * np.sqrt(PPY))
    return np.array(out)


# ----------------------------------------------------------------------------- data (real exports or synthetic demo)
@st.cache_data(show_spinner=False)
def make_demo():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2018-01-02", "2025-10-31")[::21]
    skill = {"Ridge": 0.025, "RandomForest": 0.04, "GBT": 0.05}
    rows = []
    for d in dates:
        alpha = rng.normal(0, 0.035, len(TICKERS))
        fwd = alpha + rng.normal(0, 0.06, len(TICKERS))
        for m, s in skill.items():
            pred = s * (alpha / 0.035) + rng.normal(0, 1, len(TICKERS)) * 0.35
            rows.append(pd.DataFrame({"date": d, "ticker": TICKERS, "fwd_ret": fwd, "pred": pred, "model": m, "year": d.year}))
    preds = pd.concat(rows, ignore_index=True)
    reg = pd.Series(rng.choice(ORDER, len(dates), p=[.45, .4, .15]), index=dates)
    reg[(reg.index >= "2020-02-01") & (reg.index <= "2020-06-30")] = "Stress"
    reg[(reg.index >= "2022-01-01") & (reg.index <= "2022-10-31")] = "Stress"
    regimes = reg.rename("regime").rename_axis("date").reset_index()
    imp = pd.DataFrame(rng.dirichlet(np.ones(len(FEATS)) * 1.5, 2).T, index=[f + "_cs" for f in FEATS],
                       columns=["RandomForest", "GBT"])
    last = preds[(preds.date == dates[-1]) & (preds.model == "GBT")].copy()
    sig = last[["date", "ticker", "pred"]].rename(columns={"pred": "score"})
    sig["rank"] = sig["score"].rank(ascending=False).astype(int)
    meta = {"generated": "demo", "data_through": str(dates[-1].date()), "n_tickers": len(TICKERS), "horizon_days": 21,
            "cost_bps": 10, "test_years": sorted(set(d.year for d in dates)), "macro_source": "synthetic",
            "disclaimer": "Research project. Not investment advice. Backtest results are hypothetical and subject to survivorship bias."}
    return dict(preds=preds, regimes=regimes, imp=imp, signals=sig.sort_values("rank"), meta=meta,
                current=pd.DataFrame({"date": [dates[-1]], "regime": ["Normal"]}), spy=None)


@st.cache_data(show_spinner=False)
def load():
    pf = EXPORT / "predictions.parquet"
    if not pf.exists():
        return make_demo(), True
    rd = lambda n, **k: pd.read_csv(EXPORT / n, **k) if (EXPORT / n).exists() else None
    preds = pd.read_parquet(pf)
    preds["date"] = pd.to_datetime(preds["date"])
    reg = rd("regimes.csv")
    if reg is not None:
        reg["date"] = pd.to_datetime(reg["date"])
    spy = rd("spy_returns.csv")
    if spy is not None:
        spy["date"] = pd.to_datetime(spy["date"])
        spy = spy.set_index("date")["spy"]
    cur = rd("current_regime.csv")
    meta = json.load(open(EXPORT / "meta.json")) if (EXPORT / "meta.json").exists() else {}
    return dict(preds=preds, regimes=reg, imp=rd("feature_importance.csv", index_col=0), signals=rd("signals_latest.csv"),
                meta=meta, current=cur, spy=spy), False


D, DEMO = load()
preds, meta = D["preds"], D["meta"]
MODELS = sorted(preds["model"].unique())

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("📈 Stock ML at Scale")
page = st.sidebar.radio("Project steps", STEPS)
st.sidebar.divider()
sel = st.sidebar.multiselect("Models to show", MODELS, default=MODELS)
cost = st.sidebar.slider("Trading cost per trade (bps)", 0, 50, int(meta.get("cost_bps", 10)),
                         help="1 bp = 0.01 %. 10 bps means each buy or sell costs 0.10 % of its value.")
st.sidebar.caption("The cost slider recomputes the backtest live from the saved predictions.")
if not sel:
    st.warning("Select at least one model in the sidebar.")
    st.stop()

# ----------------------------------------------------------------------------- derived numbers (live)
BT, IC = {}, {}
for m in sel:
    p = preds[preds["model"] == m]
    b = long_short(p, Q).copy()
    b["net"] = b["gross"] - 2 * b["turnover"] * cost / 1e4
    BT[m], IC[m] = b, ic_by_date(p)
spy = D["spy"].reindex(BT[sel[0]].index) if D["spy"] is not None else None
rows = []
for m in sel:
    s = perf(BT[m]["net"])
    ic = IC[m].dropna()
    s.update(model=m, mean_IC=ic.mean(), ICIR=ic.mean() / ic.std(), IC_t=ic.mean() / ic.std() * np.sqrt(len(ic)),
             turnover=BT[m]["turnover"].mean(), gross_sharpe=perf(BT[m]["gross"])["sharpe"])
    rows.append(s)
SUM = pd.DataFrame(rows).set_index("model")
UNIV = perf(BT[sel[0]]["universe"])
SPY = perf(spy) if spy is not None and spy.notna().sum() > 3 else None
best = SUM["sharpe"].idxmax()
R = SUM.loc[best]

st.title("Stock Return Prediction at Scale")
if DEMO:
    st.markdown('<div class="demo">⚠️ <b>Demo mode: synthetic data.</b> No notebook export found in <code>./export</code>. '
                'Every number is simulated to showcase the interface. Copy the notebook export files into '
                '<code>./export</code> and the app switches to your real results.</div>', unsafe_allow_html=True)
st.progress((STEPS.index(page) + 1) / len(STEPS), text=f"Step {STEPS.index(page) + 1} of {len(STEPS)}: {page[3:]}")

# ============================================================================= 1. QUESTION
if page == STEPS[0]:
    st.header("1. The question")
    st.markdown("""
**Can a machine-learning model predict which stocks will beat the others next month, well enough to make money
after paying trading costs?**

Predicting stock prices is notoriously hard, so the project is built to be *strict*: we avoid using future information,
we test only on data the model has never seen, and we charge realistic costs. The goal is an honest answer, not a flattering one.
""")
    c = st.columns(4)
    c[0].metric("Stocks studied", meta.get("n_tickers", preds["ticker"].nunique()))
    c[1].metric("Out-of-sample years", len(meta.get("test_years", [])))
    c[2].metric(f"Best net Sharpe ({best})", f"{R['sharpe']:.2f}")
    c[3].metric("Mean IC (best)", f"{R['mean_IC']:.3f}")
    explain("Four headline numbers for this run.",
            "*Stocks studied* = size of the universe. *Out-of-sample years* = years where models were tested on unseen data. "
            "*Sharpe* = return per unit of risk after costs (above ~0.5 is notable). *IC* = how well predictions rank the stocks "
            "(0.02-0.05 is already useful).",
            f"{best} is the best model with a net Sharpe of {R['sharpe']:.2f} and a mean IC of {R['mean_IC']:.3f}.")

    st.subheader("The pipeline in 8 steps")
    st.graphviz_chart("""digraph{rankdir=LR;bgcolor="transparent";node[shape=box,style="rounded,filled",fillcolor="#312e81",
    fontcolor=white,color="#818cf8",fontname=Helvetica];edge[color="#94a3b8"];
    A[label="1 Download\\nprices + macro"];B[label="2 Spark\\nfeatures"];C[label="3 Walk-forward\\ntraining"];
    D[label="4 Backtest\\nlong-short"];E[label="5 Robustness\\nIC + placebo"];F[label="6 Market\\nregimes"];
    G[label="7 Latest\\nscores"];H[label="8 Conclusions"];A->B->C->D->E->F->G->H;}""")
    explain("The whole project as a left-to-right flow. Each box is one page of this app (use the sidebar).",
            "Read it like a recipe: raw data becomes features, features train models, models are turned into a trading "
            "strategy, and the strategy is then stress-tested.")

    with st.expander("📚 Glossary of terms used in this app"):
        st.markdown("""
- **Return**: percentage price change. **Excess return**: return of a stock minus the average stock that day.
- **Long / short**: *long* = buy, bet the price rises. *Short* = sell borrowed shares, bet the price falls.
- **Long-short portfolio**: buy the stocks the model likes most, short the ones it likes least. It aims to profit from the model's *ranking*, whatever the market does.
- **Backtest**: replaying the strategy on past data to see what it would have earned.
- **Sharpe ratio**: yearly return divided by yearly volatility. Higher = better reward for the risk taken.
- **Drawdown**: fall from the previous peak. *Max drawdown* is the worst such fall.
- **Turnover**: share of the portfolio replaced each month. High turnover means high trading costs.
- **IC (Information Coefficient)**: rank correlation between predictions and what really happened. 0 = no skill.
- **Walk-forward**: always train on the past and test on the future, then move forward one year.
- **Embargo**: a 45-day gap between training and testing so overlapping 21-day returns cannot leak information.
- **Market regime**: a type of market environment (Calm, Normal, Stress) found automatically by clustering.
""")

# ============================================================================= 2. DATA & FEATURES
elif page == STEPS[1]:
    st.header("2. Data and features")
    st.markdown("""
**Data.** Daily prices of S&P 500 stocks from Yahoo Finance (adjusted for splits and dividends) plus macro indicators from FRED
(VIX fear index, yield curve). Everything is stored as Parquet, a compact format that Spark reads very fast.

**Features.** A model cannot read raw prices, so with **PySpark window functions** we turn each stock's history into
13 numbers per day that describe its momentum, risk, trend and liquidity.
""")
    info = pd.DataFrame({"Item": ["Stocks in universe", "Prediction horizon", "Test years", "Data through", "Macro source"],
                         "Value": [meta.get("n_tickers", "?"), f"{meta.get('horizon_days', 21)} trading days (about 1 month)",
                                   f"{min(meta.get('test_years', [0]))} to {max(meta.get('test_years', [0]))}" if meta.get("test_years") else "?",
                                   meta.get("data_through", "?"), meta.get("macro_source", "FRED")]}).astype(str)
    st.table(info.set_index("Item"))
    explain("The key facts of the dataset used in this run.",
            "Read it as the project's ID card: how many stocks, how far ahead we predict, and which years are used for testing.")

    st.subheader("The 13 features")
    st.table(FEAT_TABLE.set_index("Feature"))
    explain("Every input the models receive, grouped by family.",
            "Each row is one feature (or a small group). *Family* tells you what kind of information it carries. "
            "All features use only data up to day *t*, never the future.")

    st.subheader("Two preparation tricks")
    st.markdown("""
- **Cross-sectional z-scores.** Each feature is converted to *how the stock compares with the other stocks on the same day*
  (0 = average, +2 = much higher than peers). This stops the model from just learning the overall market level and makes it focus on **which stock is better than its peers**.
- **No look-ahead.** Trailing windows and `lag()` only; macro data is delayed by one day (publication delay);
  trades happen at the close of the day *after* the signal.
""")

# ============================================================================= 3. TRAINING
elif page == STEPS[2]:
    st.header("3. Training the models (walk-forward)")
    st.markdown("""
**Why not a random train/test split?** Random splits mix future days into training, so the model "sees the future" and results look
unrealistically good. Instead, for each test year we train **only on the past**, test on that year, then roll forward and retrain,
exactly like a real strategy would operate.
""")
    years = meta.get("test_years") or sorted(preds["year"].unique())
    seg = []
    for y in years:
        te = pd.Timestamp(f"{y}-01-01")
        emb = te - pd.Timedelta(days=45)
        seg += [dict(Year=str(y), Phase="Train", Start=pd.Timestamp("2005-01-01"), End=emb),
                dict(Year=str(y), Phase="Embargo (45d)", Start=emb, End=te),
                dict(Year=str(y), Phase="Test", Start=te, End=pd.Timestamp(f"{y + 1}-01-01"))]
    f = px.timeline(pd.DataFrame(seg), x_start="Start", x_end="End", y="Year", color="Phase",
                    color_discrete_map={"Train": "#6366f1", "Embargo (45d)": "#f59e0b", "Test": "#10b981"})
    f.update_yaxes(autorange="reversed")
    show(f, 420)
    explain("One row per test year. Purple = data the model learns from, orange = the 45-day safety gap, green = the year it is tested on.",
            "Look at any row: purple always ends **before** green begins. The model never trains on anything after the period it is judged on. "
            "As you go down the rows, the purple bar grows because the model gets more history each year.",
            f"{len(years)} walk-forward folds, so each model was trained {len(years)} separate times.")

    st.subheader("The three models compared")
    st.table(pd.DataFrame({"Model": list(MODEL_DOC.keys()), "How it works": list(MODEL_DOC.values())}).set_index("Model"))
    explain("The three algorithms from Spark MLlib.",
            "They all do the same job: take the 13 features of a stock and predict its excess return over the next 21 days. "
            "Ridge is simple and linear; Random Forest and GBT can learn complex patterns but risk memorising noise, "
            "so we keep their trees shallow.")

# ============================================================================= 4. BACKTEST
elif page == STEPS[3]:
    st.header("4. Backtest: would the predictions have made money?")
    st.markdown(f"""
Each month we **rank all stocks by predicted return**, **buy the top 10 %** and **short the bottom 10 %**, equally weighted,
and hold for one month. Every trade pays **{cost} bps** in costs. All results are on test years only (never seen in training).
""")
    fig, dd = go.Figure(), go.Figure()
    for m in sel:
        cum = (1 + BT[m]["net"]).cumprod()
        fig.add_scatter(x=cum.index, y=cum, name=f"{m} (net)", line=dict(color=COLORS.get(m), width=2.5))
        dd.add_scatter(x=cum.index, y=cum / cum.cummax() - 1, name=m, fill="tozeroy", line=dict(color=COLORS.get(m)))
    u = (1 + BT[sel[0]]["universe"]).cumprod()
    fig.add_scatter(x=u.index, y=u, name="Average stock (equal-weight)", line=dict(color=COLORS["Universe"], dash="dot"))
    if spy is not None:
        s = (1 + spy).cumprod()
        fig.add_scatter(x=s.index, y=s, name="SPY (S&P 500 fund)", line=dict(color=COLORS["SPY"], dash="dash"))
    show(fig.update_layout(title="Growth of $1 invested"), 420)
    explain("What $1 would have become by following each strategy, after costs, versus simply holding the average stock "
            + ("or the S&P 500 fund (SPY)." if spy is not None else "."),
            "A line going up and to the right is good. Compare each model with the dotted/dashed benchmarks: "
            "a model is only useful if it clearly ends above them with a smooth path.",
            f"{best} ends at ${(1 + BT[best]['net']).cumprod().iloc[-1]:.2f} per $1 "
            f"(average stock: ${u.iloc[-1]:.2f}).")

    show(dd.update_layout(title="Drawdown (fall from previous peak)", yaxis_tickformat=".0%"), 330)
    explain("How far each strategy was below its own best level at every point in time.",
            "0 % means a new high. The deeper and longer a dip, the more painful it would have been to hold the strategy.",
            f"{best}'s worst fall was {SUM.loc[best, 'max_drawdown']:.0%}.")

    tab = SUM[["ann_return", "ann_vol", "sharpe", "gross_sharpe", "max_drawdown", "hit_rate", "turnover"]].copy()
    for name, s_ in [("Average stock", UNIV), ("SPY buy & hold", SPY)]:
        if s_:
            tab.loc[name] = [s_["ann_return"], s_["ann_vol"], s_["sharpe"], np.nan, s_["max_drawdown"], s_["hit_rate"], np.nan]
    tab.columns = ["Yearly return", "Yearly risk", "Sharpe (after costs)", "Sharpe (before costs)", "Worst drop",
                   "Winning months", "Turnover / month"]
    st.dataframe(tab.style.format("{:.1%}", subset=["Yearly return", "Yearly risk", "Worst drop", "Winning months", "Turnover / month"], na_rep="-")
                 .format("{:.2f}", subset=["Sharpe (after costs)", "Sharpe (before costs)"], na_rep="-")
                 .background_gradient(subset=["Sharpe (after costs)"], cmap="RdYlGn"), width="stretch")
    explain("One summary line per strategy.",
            "*Yearly return* = average gain per year. *Yearly risk* = how bumpy it is. *Sharpe* = return divided by risk (higher is better). "
            "*Before vs after costs* shows how much trading fees eat. *Worst drop* = max drawdown. *Winning months* = share of months with a profit. "
            "*Turnover* = share of the portfolio replaced each month.",
            f"Costs reduce {best}'s Sharpe from {R['gross_sharpe']:.2f} to {R['sharpe']:.2f}, with {R['turnover']:.0%} of the portfolio traded monthly. "
            "Try moving the cost slider in the sidebar.")

# ============================================================================= 5. IS IT REAL
elif page == STEPS[4]:
    st.header("5. Is the signal real or just luck?")
    st.markdown("A good backtest can be luck. Three checks: the **IC** (does the ranking correlate with reality?), "
                "a **placebo test** (can random portfolios do as well?), and **feature importance** (what is the model using?).")

    st.subheader("5.1 Information Coefficient (IC)")
    yr = pd.DataFrame({m: IC[m].groupby(IC[m].index.year).mean() for m in sel})
    f1 = px.bar(yr, barmode="group", color_discrete_map=COLORS, title="Average IC per year")
    show(f1.update_layout(xaxis_title="", yaxis_title="IC"), 350)
    explain("Each month, the rank correlation between the model's predictions and the returns that actually happened; averaged by year.",
            "Above 0 means the model's ranking pointed in the right direction. 0.02-0.05 is already useful in finance. "
            "What matters is **consistency**: mostly positive bars across years is more convincing than one huge year.",
            f"{(yr[best] > 0).sum()} of {len(yr)} years have a positive IC for {best}.")
    st.dataframe(SUM[["mean_IC", "ICIR", "IC_t"]].rename(columns={"mean_IC": "Mean IC", "ICIR": "IC consistency (ICIR)", "IC_t": "t-statistic"})
                 .style.format("{:.3f}"), width="stretch")
    explain("Summary of the IC per model.",
            "*Mean IC* = average skill. *ICIR* = mean IC divided by its variation (stability). "
            "*t-statistic* = is the skill distinguishable from zero? Above about 2 suggests it is not just luck.",
            f"{best}: t = {R['IC_t']:.1f}. " + ("Above 2, so the signal looks statistically real." if R["IC_t"] > 2
                                                 else "Below 2, so luck cannot be ruled out."))

    st.subheader("5.2 Placebo test")
    null = placebo(preds[preds["model"] == sel[0]], Q)
    f3 = go.Figure(go.Histogram(x=null, nbinsx=30, marker_color="#475569", name="300 random portfolios"))
    for m in sel:
        g = SUM.loc[m, "gross_sharpe"]
        f3.add_vline(x=g, line_width=3, line_color=COLORS.get(m), annotation_text=f"{m} p={(null >= g).mean():.3f}")
    show(f3.update_layout(title="Sharpe of 300 random portfolios vs our models", xaxis_title="Sharpe (before costs)", yaxis_title="Count"), 380)
    pb = (null >= SUM.loc[best, "gross_sharpe"]).mean()
    explain("We built 300 portfolios that pick stocks **at random** (same dates, same size) and computed their Sharpe. "
            "The grey bars show what pure luck produces; the coloured lines are our real models.",
            "If a model's line sits far to the right of the grey bars, luck rarely does that well. "
            "The *p* value is the share of random portfolios that did at least as well: below 0.05 is the usual bar for 'unlikely to be luck'.",
            f"{best}: p = {pb:.3f}. " + ("Very few random portfolios match it." if pb < 0.05 else "Random portfolios often match it, so be careful."))

    st.subheader("5.3 What does the model use?")
    if D["imp"] is None:
        st.info("feature_importance.csv not found in ./export")
    else:
        imp = D["imp"].copy()
        imp.index = [i.replace("_cs", "") for i in imp.index]
        f = px.bar(imp.sort_values(imp.columns[0]), orientation="h", barmode="group", color_discrete_map=COLORS,
                   title="Feature importance (average over all folds)")
        show(f.update_layout(xaxis_title="Importance", yaxis_title=""), 480)
        explain("How much each feature contributed to the tree models' decisions (Ridge has no such measure).",
                "A longer bar means the model relied on that feature more. Importances add up to 1. "
                "If a few features dominate, the model is mostly built on those ideas (see the feature table in step 2).",
                f"Most important for {imp.columns[0]}: **{imp[imp.columns[0]].idxmax()}**.")

# ============================================================================= 6. REGIMES
elif page == STEPS[5]:
    st.header("6. Does it depend on the market regime?")
    st.markdown("A strategy can work in calm markets and fail in crises. We let **K-means clustering (k=3)** group the days using "
                "the VIX, the yield-curve slope, average stock volatility and average 1-month return. It is **fitted on training dates only**. "
                "Clusters are named by volatility: lowest = *Calm*, highest = *Stress*.")
    reg = D["regimes"]
    if reg is None:
        st.info("regimes.csv not found in ./export")
    else:
        if D["current"] is not None:
            st.success(f"Current market regime: **{D['current']['regime'].iloc[0]}**")
        res = {}
        for m in sel:
            x = pd.merge_asof(BT[m].reset_index()[["date", "net"]].sort_values("date"), reg.sort_values("date"), on="date")
            res[m] = x.groupby("regime")["net"].agg(["mean", "count"])
        mean = pd.DataFrame({m: res[m]["mean"] for m in sel}).reindex(ORDER)
        f = px.bar(mean, barmode="group", color_discrete_map=COLORS, title="Average monthly return of the strategy, by regime")
        f.add_hline(y=0, line_color="gray")
        show(f.update_layout(yaxis_tickformat=".1%", xaxis_title="", yaxis_title="Avg monthly return (after costs)"), 380)
        bm = mean[best].dropna()
        explain("Average monthly profit of the long-short strategy during each type of market.",
                "Bars above 0 = the strategy earned money in that regime, below 0 = it lost. "
                "If bars differ a lot, the strategy is regime-dependent and you would want to know today's regime (shown above).",
                f"For {best}, the best regime was **{bm.idxmax()}** ({bm.max():.2%} per month) and the worst **{bm.idxmin()}** ({bm.min():.2%}).")

        t = reg.copy()
        f2 = px.scatter(t, x="date", y="regime", color="regime", category_orders={"regime": ORDER},
                        color_discrete_map=REGIME_COLORS, title="Which regime was each month in?")
        show(f2.update_layout(showlegend=False, yaxis_title="", xaxis_title=""), 300)
        explain("The regime assigned to every test month.",
                "Each dot is one month. Clusters of dots on 'Stress' mark crisis periods (for example 2020 and 2022 in real data).")

        cnt = res[sel[0]]["count"].reindex(ORDER).rename("Months")
        tbl = pd.concat([mean.add_suffix(" (avg monthly return)"), cnt], axis=1)
        st.dataframe(tbl.style.format("{:.2%}", subset=tbl.columns[:-1], na_rep="-").format("{:.0f}", subset=["Months"], na_rep="-"),
                     width="stretch")
        explain("The numbers behind the bar chart plus how many months fall in each regime.",
                "A regime with very few months gives a noisy average, so do not over-interpret it.")

# ============================================================================= 7. LATEST SCORES
elif page == STEPS[6]:
    st.header("7. Latest stock scores (the live signal)")
    sg = D["signals"]
    if sg is None:
        st.info("signals_latest.csv not found in ./export")
    else:
        st.markdown(f"After the research is done, a final **GBT** is trained on all labelled data and scores every stock on the latest date "
                    f"(data through **{meta.get('data_through', '?')}**). **Rank 1 = highest predicted excess return.**")
        n = st.slider("How many stocks at each end", 5, 25, 10)
        top, bot = sg.nsmallest(n, "rank"), sg.nlargest(n, "rank")
        c1, c2 = st.columns(2)
        with c1:
            show(px.bar(top, x="score", y="ticker", orientation="h", title=f"Top {n}: long candidates",
                        color_discrete_sequence=["#34d399"]).update_yaxes(autorange="reversed"), 380)
        with c2:
            show(px.bar(bot, x="score", y="ticker", orientation="h", title=f"Bottom {n}: short candidates",
                        color_discrete_sequence=["#f87171"]), 380)
        explain("The stocks the model likes most (left) and least (right) right now.",
                "The *score* is the predicted excess return versus the average stock over the next ~21 days. "
                "Left = the stocks the strategy would buy, right = the stocks it would short.")
        txt = st.text_input("Search a ticker")
        view = sg[sg["ticker"].str.contains(txt.upper())] if txt else sg
        st.dataframe(view, width="stretch", hide_index=True)
        explain("The full list of stocks with their score, rank and key features.",
                "Use the search box to find a stock. Sort by clicking any column header.")
        st.download_button("Download signals (CSV)", sg.to_csv(index=False), "signals_latest.csv")

# ============================================================================= 8. CONCLUSIONS
else:
    st.header("8. Conclusions and limits")
    null = placebo(preds[preds["model"] == sel[0]], Q)
    pb = (null >= R["gross_sharpe"]).mean()
    lin = SUM.loc["Ridge"] if "Ridge" in SUM.index else None
    st.subheader("Answers to the research questions (for the current settings)")
    st.markdown(f"""
1. **Is there signal?** {best} has a mean IC of **{R['mean_IC']:.3f}** with t-stat **{R['IC_t']:.1f}**. {"This is statistically distinguishable from zero." if R['IC_t'] > 2 else "Luck cannot be ruled out."}
2. **Does it survive costs?** Sharpe goes from **{R['gross_sharpe']:.2f}** (before costs) to **{R['sharpe']:.2f}** (after {cost} bps), with **{R['turnover']:.0%}** monthly turnover.
3. **Do non-linear models help?** {f"Ridge net Sharpe is **{lin['sharpe']:.2f}** versus **{R['sharpe']:.2f}** for {best}." if lin is not None and best != "Ridge" else "Compare Ridge with the tree models in step 4."}
4. **Is it robust?** Placebo p-value for {best}: **{pb:.3f}**. See step 6 for the regime breakdown and step 5.3 for the features used.
5. **When does it fail?** Check the regime chart in step 6: bars below zero show the market conditions where the strategy loses money.
""")
    explain("Plain-language answers generated from the numbers in this run.",
            "They update when you change the models or the cost slider in the sidebar.")
    c1, c2 = st.columns(2)
    c1.markdown("#### Leakage checklist (what keeps the test honest)\n- Trailing windows and `lag()` only\n- Macro data delayed 1 day\n- Trade at close of *t+1*\n"
                "- Z-scores use same-day data only\n- Walk-forward splits with a 45-day embargo\n- Regimes fitted on training dates only\n- Costs charged on every rebalance")
    c2.markdown("#### Limitations (stated honestly)\n- **Survivorship bias:** only today's S&P 500 members\n- Flat costs, no market impact, free shorting\n"
                "- One universe and period (large US stocks)\n- Overlapping labels handled by embargo, not purged CV")
    st.markdown("**Stack:** PySpark, MLlib (Ridge, Random Forest, GBT, K-means), Parquet, FRED, yfinance, Streamlit, Plotly")
    st.warning(meta.get("disclaimer", "Research project. Not investment advice."))
