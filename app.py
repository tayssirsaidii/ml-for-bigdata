"""Stock Return Prediction at Scale: interactive dashboard.

Reads the files exported by the PySpark notebook (section 7) from ./export.
If they are missing, it runs on clearly-labelled SYNTHETIC demo data so the app always works.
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
COLORS = {"Ridge": "#60a5fa", "RandomForest": "#34d399", "GBT": "#f472b6", "SPY": "#fbbf24", "Universe": "#94a3b8"}
FEATS = ["ret_5", "ret_21", "ret_63", "mom_12_1", "vol_21", "vol_63", "range_21",
         "ma_50_ratio", "ma_200_ratio", "dd_252", "rsi_14", "log_dvol_21", "vol_z"]
FEAT_DOC = {
    "ret_5 / ret_21 / ret_63": "Return over 1 week / 1 month / 3 months (short-term reversal & momentum)",
    "mom_12_1": "Classic 12-1 momentum: 12 months ago to 1 month ago, skipping the last month",
    "vol_21 / vol_63": "Rolling volatility of daily returns (risk)",
    "range_21": "Average daily high-low range relative to price",
    "ma_50_ratio / ma_200_ratio": "Distance of price from its 50 / 200-day moving average (trend)",
    "dd_252": "Drawdown from the 1-year high",
    "rsi_14": "Relative Strength Index, buying vs selling pressure",
    "log_dvol_21": "Log dollar volume (liquidity)",
    "vol_z": "Unusual volume vs the last 3 months",
}
TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "JNJ", "XOM", "PG", "V", "UNH", "HD", "MA", "CVX",
           "ABBV", "PFE", "KO", "PEP", "MRK", "WMT", "BAC", "CSCO", "ORCL", "MCD", "DIS", "ADBE", "CRM", "NKE", "INTC",
           "T", "VZ", "CMCSA", "TXN", "QCOM", "HON", "UPS", "LOW", "IBM", "CAT", "GE", "MMM", "AXP", "GS", "BLK",
           "AMGN", "MDT", "COST", "SBUX", "BA"]

st.markdown("""
<style>
.hero{padding:2rem 2.2rem;border-radius:18px;background:linear-gradient(120deg,#1e3a8a 0%,#6d28d9 55%,#be185d 100%);color:#fff;margin-bottom:1rem}
.hero h1{margin:0;font-size:2.2rem;color:#fff}.hero p{margin:.4rem 0 0;font-size:1.05rem;opacity:.92}
.badge{display:inline-block;padding:.2rem .7rem;border-radius:99px;font-size:.78rem;font-weight:600;margin-right:.4rem;background:rgba(255,255,255,.18)}
.demo{background:#7c2d12;color:#fed7aa;padding:.6rem 1rem;border-radius:10px;margin-bottom:1rem;font-size:.92rem}
div[data-testid="stMetric"]{background:rgba(148,163,184,.10);padding:.8rem 1rem;border-radius:12px;border:1px solid rgba(148,163,184,.2)}
</style>""", unsafe_allow_html=True)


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
    """Gross long-short returns + turnover. Costs are applied later so the cost slider is instant and exact."""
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
    def f(g):
        return g["pred"].rank().corr(g["fwd_ret"].rank())
    return p.groupby("date").apply(f).rename("ic")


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
    reg = pd.Series(rng.choice(["Calm", "Normal", "Stress"], len(dates), p=[.45, .4, .15]), index=dates)
    reg[(reg.index >= "2020-02-01") & (reg.index <= "2020-06-30")] = "Stress"
    reg[(reg.index >= "2022-01-01") & (reg.index <= "2022-10-31")] = "Stress"
    regimes = reg.rename("regime").rename_axis("date").reset_index()
    imp = pd.DataFrame(rng.dirichlet(np.ones(len(FEATS)) * 1.5, 2).T, index=[f + "_cs" for f in FEATS],
                       columns=["RandomForest", "GBT"])
    last = preds[(preds.date == dates[-1]) & (preds.model == "GBT")].copy()
    sig = last[["date", "ticker", "pred"]].rename(columns={"pred": "score"})
    for f in FEATS:
        sig[f] = rng.normal(0, 1, len(sig))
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
page = st.sidebar.radio("Navigate", ["🏠 Overview", "💰 Backtest lab", "🎯 Signal quality", "🌦️ Market regimes",
                                      "🔎 Stock screener", "🧪 Methodology"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown("**Experiment controls**")
sel = st.sidebar.multiselect("Models", MODELS, default=MODELS)
q = st.sidebar.select_slider("Long/short bucket", [0.05, 0.10, 0.20], value=0.10, format_func=lambda x: f"top/bottom {int(x * 100)}%")
cost = st.sidebar.slider("One-way trading cost (bps)", 0, 50, int(meta.get("cost_bps", 10)))
st.sidebar.caption("Changing these re-runs the backtest live from the walk-forward predictions.")
if not sel:
    st.warning("Select at least one model in the sidebar.")
    st.stop()

# ----------------------------------------------------------------------------- derived (live, controlled by sidebar)
BT, IC = {}, {}
for m in sel:
    p = preds[preds["model"] == m]
    b = long_short(p, q).copy()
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


def style(fig, h=420):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.15))
    return fig


# ----------------------------------------------------------------------------- header
st.markdown(f"""<div class="hero"><span class="badge">PySpark MLlib</span><span class="badge">Walk-forward validation</span>
<span class="badge">K-means regimes</span><span class="badge">Streamlit</span>
<h1>Stock Return Prediction at Scale</h1>
<p>Can a big-data ML pipeline find a <b>tradable</b> edge in cross-sectional stock returns once we are strict about
look-ahead bias, honest validation and trading costs?</p></div>""", unsafe_allow_html=True)
if DEMO:
    st.markdown('<div class="demo">⚠️ <b>Demo mode: synthetic data.</b> No notebook export found in <code>./export</code>. '
                'Every number below is simulated to showcase the interface. Run the notebook, copy its export files here, '
                'and the app switches to your real results automatically.</div>', unsafe_allow_html=True)

# ============================================================================= OVERVIEW
if page.startswith("🏠"):
    c = st.columns(5)
    c[0].metric("Stocks (universe)", meta.get("n_tickers", preds["ticker"].nunique()))
    c[1].metric("Out-of-sample years", f"{len(meta.get('test_years', []))}")
    c[2].metric(f"Best net Sharpe ({best})", f"{SUM.loc[best, 'sharpe']:.2f}")
    c[3].metric("Mean IC (best)", f"{SUM.loc[best, 'mean_IC']:.3f}")
    cur = D["current"]
    c[4].metric("Current regime", cur["regime"].iloc[0] if cur is not None else "n/a")

    st.subheader("How the pipeline works")
    st.graphviz_chart("""digraph{rankdir=LR;bgcolor="transparent";node[shape=box,style="rounded,filled",fillcolor="#312e81",
    fontcolor=white,color="#818cf8",fontname=Helvetica];edge[color="#94a3b8"];
    A[label="Yahoo Finance\\nS&P 500 prices"];B[label="FRED macro\\nVIX, yield curve"];C[label="Parquet\\nstorage"];
    D[label="Spark window\\nfunctions\\n13 features"];E[label="Cross-sectional\\nz-scores"];F[label="Walk-forward\\nRidge / RF / GBT"];
    G[label="Long-short\\nbacktest + costs"];H[label="Placebo +\\nK-means regimes"];I[label="This dashboard"];
    A->C;B->C;C->D;D->E;E->F;F->G;G->H;H->I;}""")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Reading of the results")
        r = SUM.loc[best]
        st.markdown(f"""
- **Signal:** {best} reaches a mean IC of **{r.mean_IC:.3f}** (t-stat **{r.IC_t:.1f}**). {"A t-stat above 2 means the signal is statistically distinguishable from zero." if r.IC_t > 2 else "A t-stat below 2 means we cannot rule out luck."}
- **Costs matter:** gross Sharpe **{r.gross_sharpe:.2f}** becomes **{r.sharpe:.2f}** net of {cost} bps with {r.turnover:.0%} monthly turnover.
- **Non-linear vs linear:** best model by net Sharpe is **{best}**; compare with Ridge in the Backtest lab.
- **Try it:** drag the cost slider in the sidebar. The whole backtest recomputes live.""")
    with right:
        st.subheader("Why it is credible")
        st.markdown("✅ No look-ahead (lags & trailing windows)\n\n✅ Trades at close of **t+1**\n\n✅ 45-day **embargo** between train & test\n\n"
                    "✅ Regimes fitted on **training dates only**\n\n✅ **Placebo test** against 300 random portfolios\n\n✅ Costs charged on every rebalance")

# ============================================================================= BACKTEST
elif page.startswith("💰"):
    st.subheader("Backtest lab: long top-decile, short bottom-decile, monthly rebalance")
    d0, d1 = BT[sel[0]].index.min().to_pydatetime(), BT[sel[0]].index.max().to_pydatetime()
    a, b_ = st.slider("Date range", d0, d1, (d0, d1))
    fig, dd = go.Figure(), go.Figure()
    for m in sel:
        x = BT[m].loc[a:b_, "net"]
        cum = (1 + x).cumprod()
        fig.add_scatter(x=cum.index, y=cum, name=f"{m} (net)", line=dict(color=COLORS.get(m), width=2.5))
        dd.add_scatter(x=cum.index, y=cum / cum.cummax() - 1, name=m, fill="tozeroy", line=dict(color=COLORS.get(m)))
    u = (1 + BT[sel[0]].loc[a:b_, "universe"]).cumprod()
    fig.add_scatter(x=u.index, y=u, name="Equal-weight universe", line=dict(color=COLORS["Universe"], dash="dot"))
    if spy is not None:
        s = (1 + spy.loc[a:b_]).cumprod()
        fig.add_scatter(x=s.index, y=s, name="SPY", line=dict(color=COLORS["SPY"], dash="dash"))
    st.plotly_chart(style(fig.update_layout(title="Growth of $1 (out-of-sample only)")), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(style(dd.update_layout(title="Drawdown"), 330), width="stretch")
    roll = go.Figure()
    for m in sel:
        x = BT[m]["net"]
        rs = x.rolling(12).mean() / x.rolling(12).std() * np.sqrt(PPY)
        roll.add_scatter(x=rs.index, y=rs, name=m, line=dict(color=COLORS.get(m)))
    roll.add_hline(y=0, line_color="gray")
    c2.plotly_chart(style(roll.update_layout(title="Rolling 12-month Sharpe"), 330), width="stretch")

    tab = SUM[["ann_return", "ann_vol", "sharpe", "gross_sharpe", "max_drawdown", "hit_rate", "turnover"]].copy()
    for name, s in [("Equal-weight universe", UNIV), ("SPY buy&hold", SPY)]:
        if s:
            tab.loc[name] = [s["ann_return"], s["ann_vol"], s["sharpe"], np.nan, s["max_drawdown"], s["hit_rate"], np.nan]
    st.dataframe(tab.style.format("{:.2%}", subset=["ann_return", "ann_vol", "max_drawdown", "hit_rate", "turnover"])
                 .format("{:.2f}", subset=["sharpe", "gross_sharpe"]).background_gradient(subset=["sharpe"], cmap="RdYlGn"),
                 width="stretch")
    st.caption(f"Net of {cost} bps one-way cost, charged on the share of each leg replaced each month.")

# ============================================================================= SIGNAL QUALITY
elif page.startswith("🎯"):
    st.subheader("Is there a signal? Information Coefficient (IC)")
    st.markdown("IC = Spearman rank correlation between predicted and realised returns on each rebalance date. **0.02–0.05 is already useful.**")
    c1, c2 = st.columns(2)
    yr = pd.DataFrame({m: IC[m].groupby(IC[m].index.year).mean() for m in sel})
    f1 = px.bar(yr, barmode="group", color_discrete_map=COLORS, title="Mean IC by test year (is it stable?)")
    c1.plotly_chart(style(f1.update_layout(xaxis_title="", yaxis_title="IC")), width="stretch")
    f2 = go.Figure()
    for m in sel:
        f2.add_scatter(x=IC[m].index, y=IC[m].fillna(0).cumsum(), name=m, line=dict(color=COLORS.get(m)))
    c2.plotly_chart(style(f2.update_layout(title="Cumulative IC (a steady upward slope = consistent signal)")), width="stretch")
    st.dataframe(SUM[["mean_IC", "ICIR", "IC_t"]].style.format("{:.3f}"), width="stretch")

    st.subheader("Placebo test: could this be luck?")
    null = placebo(preds[preds["model"] == sel[0]], q)
    f3 = go.Figure(go.Histogram(x=null, nbinsx=30, marker_color="#475569", name="300 random portfolios"))
    for m in sel:
        g = SUM.loc[m, "gross_sharpe"]
        f3.add_vline(x=g, line_width=3, line_color=COLORS.get(m), annotation_text=f"{m} p≈{(null >= g).mean():.3f}")
    st.plotly_chart(style(f3.update_layout(title="Gross Sharpe of random portfolios vs. our models", xaxis_title="Sharpe")), width="stretch")
    st.caption("p-value = share of random portfolios that did at least as well as the model.")

# ============================================================================= REGIMES
elif page.startswith("🌦️"):
    st.subheader("Does the strategy depend on the market regime?")
    st.markdown("K-means (k=3) on VIX, yield-curve slope, average stock volatility and average 1-month return, **fitted on training dates only**. "
                "Clusters are named by volatility: lowest = Calm, highest = Stress.")
    reg = D["regimes"]
    if reg is None:
        st.info("regimes.csv not found in ./export")
    else:
        if D["current"] is not None:
            st.success(f"Current market regime: **{D['current']['regime'].iloc[0]}**")
        order = ["Calm", "Normal", "Stress"]
        res = {}
        for m in sel:
            x = pd.merge_asof(BT[m].reset_index()[["date", "net"]].sort_values("date"), reg.sort_values("date"), on="date")
            res[m] = x.groupby("regime")["net"].agg(["mean", "std", "count"])
        mean = pd.DataFrame({m: res[m]["mean"] for m in sel}).reindex(order)
        f = px.bar(mean, barmode="group", color_discrete_map=COLORS, title="Average net monthly long-short return by regime")
        f.add_hline(y=0, line_color="gray")
        c1, c2 = st.columns(2)
        c1.plotly_chart(style(f.update_layout(yaxis_tickformat=".1%", xaxis_title="")), width="stretch")
        t = reg.copy()
        t["y"] = t["regime"].map({k: i for i, k in enumerate(order)})
        f2 = px.scatter(t, x="date", y="regime", color="regime", category_orders={"regime": order},
                        color_discrete_map={"Calm": "#34d399", "Normal": "#60a5fa", "Stress": "#f87171"}, title="Regime timeline (test period)")
        c2.plotly_chart(style(f2.update_layout(showlegend=False, yaxis_title="")), width="stretch")
        st.dataframe(pd.concat(res, axis=1).reindex(order).style.format("{:.3f}", na_rep="-"), width="stretch")

# ============================================================================= SCREENER
elif page.startswith("🔎"):
    st.subheader("Live stock screener: latest model scores")
    sg = D["signals"]
    if sg is None:
        st.info("signals_latest.csv not found in ./export")
    else:
        st.caption(f"Final GBT trained on all labelled data. Data through **{meta.get('data_through', '?')}**. Rank 1 = highest predicted excess return.")
        n = st.slider("Show top / bottom N", 5, 25, 10)
        c1, c2 = st.columns(2)
        top, bot = sg.nsmallest(n, "rank"), sg.nlargest(n, "rank")
        c1.plotly_chart(style(px.bar(top, x="score", y="ticker", orientation="h", title=f"Top {n} (long candidates)",
                                      color_discrete_sequence=["#34d399"]).update_yaxes(autorange="reversed"), 380), width="stretch")
        c2.plotly_chart(style(px.bar(bot, x="score", y="ticker", orientation="h", title=f"Bottom {n} (short candidates)",
                                      color_discrete_sequence=["#f87171"]), 380), width="stretch")
        feat = st.selectbox("Explore a feature against the model score", [f for f in FEATS if f in sg.columns])
        st.plotly_chart(style(px.scatter(sg, x=feat, y="score", hover_name="ticker", color="score", color_continuous_scale="RdYlGn",
                                         trendline="ols" if len(sg) > 5 else None)), width="stretch")
        txt = st.text_input("Search ticker")
        view = sg[sg["ticker"].str.contains(txt.upper())] if txt else sg
        st.dataframe(view, width="stretch", hide_index=True)
        st.download_button("Download signals (CSV)", sg.to_csv(index=False), "signals_latest.csv")

# ============================================================================= METHODOLOGY
else:
    st.subheader("Walk-forward validation: never train on the future")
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
    st.plotly_chart(style(f.update_yaxes(autorange="reversed"), 420), width="stretch")
    st.caption("Each year the models are retrained on the past only; the embargo stops overlapping 21-day labels from leaking.")

    if D["imp"] is not None:
        imp = D["imp"].copy()
        imp.index = [i.replace("_cs", "") for i in imp.index]
        f = px.bar(imp.sort_values(imp.columns[0]), orientation="h", barmode="group", color_discrete_map=COLORS,
                   title="Average feature importance across folds")
        st.plotly_chart(style(f, 520), width="stretch")
    with st.expander("Feature dictionary (computed with Spark window functions)", expanded=True):
        st.table(pd.DataFrame({"Feature": FEAT_DOC.keys(), "Meaning": FEAT_DOC.values()}))
    c1, c2 = st.columns(2)
    c1.markdown("#### Leakage checklist\n- Trailing windows and `lag()` only\n- Macro data shifted 1 day (publication delay)\n- Trade at close of *t+1*\n"
                "- Cross-sectional z-scores use same-day data only\n- Walk-forward splits + 45-day embargo\n- Regimes fitted on training dates only\n- Costs on every rebalance")
    c2.markdown("#### Limitations (stated honestly)\n- **Survivorship bias:** today's S&P 500 members only\n- Flat 10 bps costs, no market impact, free shorting\n"
                "- One universe and period (large US stocks)\n- Overlap handled by embargo, not purged CV\n\n"
                "#### Stack\nPySpark · MLlib (Ridge, RF, GBT, K-means) · Parquet · FRED · yfinance · Streamlit · Plotly")
    st.warning(meta.get("disclaimer", "Research project. Not investment advice."))
