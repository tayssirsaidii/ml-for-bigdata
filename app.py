"""Stock Return Prediction at Scale: a step-by-step guided dashboard.

Reads the files exported by the PySpark notebook (section 7) from ./export.
If they are missing, it runs on clearly-labelled SYNTHETIC demo data so the app always works.

The app follows the project in order (1 -> 9). Every chart and table has a short
"What it shows / Reading" box, and every step that runs Spark has a box explaining
how PySpark is used in it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Stock Return Prediction at Scale", layout="wide")

EXPORT = Path(__file__).parent / "export"
PPY = 252 / 21  # monthly rebalances per year
Q = 0.10        # long the top 10 %, short the bottom 10 %
COLORS = {"Ridge": "#60a5fa", "RandomForest": "#34d399", "GBT": "#f472b6", "SPY": "#fbbf24", "Universe": "#94a3b8"}
REGIME_COLORS = {"Calm": "#34d399", "Normal": "#60a5fa", "Stress": "#f87171"}
ORDER = ["Calm", "Normal", "Stress"]
FEATS = ["ret_5", "ret_21", "ret_63", "mom_12_1", "vol_21", "vol_63", "range_21",
         "ma_50_ratio", "ma_200_ratio", "dd_252", "rsi_14", "log_dvol_21", "vol_z"]
MACRO = ["dgs10", "slope", "vix", "fedfunds"]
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
    ("dgs10, slope, vix, fedfunds", "Macro", "10-year yield, yield-curve slope, VIX fear index, Fed funds rate (same for all stocks on a day)"),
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

STEPS = ["1. The question", "2. Data & features", "3. Data exploration", "4. Training the models",
         "5. Backtest: would it make money?", "6. Is the signal real?", "7. Market regimes",
         "8. Latest stock scores", "9. Conclusions & limits"]

st.markdown("""
<style>
div[data-testid="stMetric"]{background:rgba(148,163,184,.10);padding:.8rem 1rem;border-radius:12px;border:1px solid rgba(148,163,184,.2)}
.demo{background:#7c2d12;color:#fed7aa;padding:.6rem 1rem;border-radius:10px;margin-bottom:1rem;font-size:.92rem}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- small UI helpers
def explain(what, reading):
    """Box under every chart / table: what it shows, then a short reading of the result."""
    st.info(f"**What it shows.** {what}\n\n**Reading.** {reading}")


def spark_box(how, why, code=None):
    """Explains how PySpark is used in the current step and why Spark is justified there."""
    with st.expander("How PySpark is used in this step, and why", expanded=True):
        st.markdown("**How it is used**\n\n" + how)
        st.markdown("**Why Spark here**\n\n" + why)
        if code:
            st.code(code, language="python")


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
def make_demo_eda():
    rng = np.random.default_rng(11)
    cols = [f + "_cs" for f in FEATS] + MACRO
    X = rng.normal(size=(5000, len(cols)))
    for a, b in [("ret_21_cs", "ret_63_cs"), ("vol_21_cs", "vol_63_cs"), ("ma_50_ratio_cs", "ma_200_ratio_cs"),
                 ("ret_5_cs", "ret_21_cs"), ("vol_63_cs", "range_21_cs")]:
        i, j = cols.index(a), cols.index(b)
        X[:, j] = 0.75 * X[:, i] + 0.65 * X[:, j]
    corr = pd.DataFrame(np.corrcoef(X.T), index=cols, columns=cols)
    x = np.clip(rng.standard_t(5, 200000) * 0.07, -0.5, 0.5)
    cnt, edges = np.histogram(x, bins=50, range=(-0.5, 0.5))
    hist = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "count": cnt})
    s = pd.Series(x)
    tstats = pd.DataFrame([{"count": len(s), "mean": s.mean(), "std": s.std(), "min": s.min(), "max": s.max(),
                            "skew": s.skew(), "kurtosis": s.kurt()}])
    per_stock = pd.DataFrame({"ticker": TICKERS, "count": rng.integers(1500, 4900, len(TICKERS))}).sort_values("count", ascending=False)
    years = list(range(2006, 2026))
    per_year = pd.DataFrame({"year": years, "count": (np.linspace(0.6, 1, len(years)) * len(TICKERS) * 252).astype(int)})
    missing = pd.DataFrame({"feature": cols + ["fwd_excess"], "missing": 0})
    missing.loc[missing["feature"] == "fwd_excess", "missing"] = int(len(TICKERS) * 22)
    total = int(per_stock["count"].sum())
    missing["pct"] = missing["missing"] / total * 100
    fs = pd.DataFrame({"feature": FEATS, "mean": rng.normal(0, .1, len(FEATS)), "std": rng.uniform(.02, 1, len(FEATS)),
                       "min": rng.uniform(-1.5, -.3, len(FEATS)), "max": rng.uniform(.3, 3, len(FEATS))})
    overview = {"price_rows": total + 20000, "feature_rows": total, "model_rows": int(total * 0.14),
                "labelled_rows": int(total * 0.14) - 1000, "n_tickers": len(TICKERS), "n_features": len(cols),
                "date_min": "2006-01-17", "date_max": "2025-10-31", "spark_version": "demo"}
    return dict(overview=overview, missing=missing, hist=hist, tstats=tstats, per_stock=per_stock, per_year=per_year,
                corr=corr, fstats=fs)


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
                current=pd.DataFrame({"date": [dates[-1]], "regime": ["Normal"]}), spy=None, eda=make_demo_eda())


def load_eda():
    if not (EXPORT / "eda_overview.json").exists():
        return None
    rd = lambda n, **k: pd.read_csv(EXPORT / n, **k) if (EXPORT / n).exists() else None
    return dict(overview=json.load(open(EXPORT / "eda_overview.json")), missing=rd("eda_missing.csv"),
                hist=rd("eda_target_hist.csv"), tstats=rd("eda_target_stats.csv"), per_stock=rd("eda_obs_per_stock.csv"),
                per_year=rd("eda_obs_per_year.csv"), corr=rd("eda_corr.csv", index_col=0), fstats=rd("eda_feature_stats.csv"))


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
                meta=meta, current=cur, spy=spy, eda=load_eda()), False


D, DEMO = load()
preds, meta = D["preds"], D["meta"]
MODELS = sorted(preds["model"].unique())

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Stock ML at Scale")
page = st.sidebar.radio("Project steps", STEPS)
PI = STEPS.index(page)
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
    st.markdown('<div class="demo"><b>Demo mode: synthetic data.</b> No notebook export found in <code>./export</code>. '
                'Every number is simulated to showcase the interface. Copy the notebook export files into '
                '<code>./export</code> and the app switches to your real results.</div>', unsafe_allow_html=True)
st.progress((PI + 1) / len(STEPS), text=f"Step {PI + 1} of {len(STEPS)}: {page[3:]}")

# ============================================================================= 1. QUESTION
if PI == 0:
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
    ic_note = "above" if R['mean_IC'] >= 0.02 else "below"
    explain("Four headline numbers: the size of the universe, the number of out-of-sample test years, the best net Sharpe (return per unit of risk after costs) and the best mean IC (how well predictions rank stocks).",
            f"{best} is the best model, with a net Sharpe of {R['sharpe']:.2f} and a mean IC of {R['mean_IC']:.3f}, {ic_note} the 0.02 level usually considered a usable signal.")

    st.subheader("The pipeline in 9 steps")
    st.graphviz_chart("""digraph{rankdir=LR;bgcolor="transparent";node[shape=box,style="rounded,filled",fillcolor="#312e81",
    fontcolor=white,color="#818cf8",fontname=Helvetica];edge[color="#94a3b8"];
    A[label="2 Spark\\nfeatures"];B[label="3 Data\\nexploration"];C[label="4 Walk-forward\\ntraining"];
    D[label="5 Backtest\\nlong-short"];E[label="6 Robustness\\nIC + placebo"];F[label="7 Market\\nregimes"];
    G[label="8 Latest\\nscores"];H[label="9 Conclusions"];A->B->C->D->E->F->G->H;}""")
    explain("The project as a left-to-right flow (step 1 is this page); each box is one page of this app.",
            "The project moves from data (steps 2 and 3) to modelling (step 4), then to evaluation (steps 5, 6 and 7), the live scores (step 8) and the conclusions (step 9).")

    spark_box(
        """Spark runs **offline in the notebook** and does all the heavy work: reading and cleaning prices, building features, training the models and
clustering the market. It then writes **small files** to `./export`. This Streamlit app only reads those files (the "batch scoring" pattern),
because Spark and Java are too heavy for free web hosting.""",
        """- **Data volume.** 150 stocks over 20 years is already about 750,000 price rows, and every feature needs rolling calculations over each stock's own history.
  With 500 stocks, or intraday prices, the table is several times larger.
- **Window functions at scale.** Spark has native, parallel window functions (`lag`, `lead`, trailing averages and volatilities) that run on all CPU cores.
- **Same code from laptop to cluster.** The notebook runs in `local[*]` mode, but the identical code runs on a cluster when the data grows.
- **One engine for data and models.** Spark MLlib trains the models on the same distributed tables, so there is no hand-over between tools.
- **Honest scope.** At 150 stocks a single machine could still cope; the pipeline is built so it keeps working when the universe or the history grows.""",
        """spark = (SparkSession.builder.master("local[*]").appName("stock-return-ml")
         .config("spark.driver.memory", "8g")
         .config("spark.sql.shuffle.partitions", "32")   # fewer partitions = faster on one machine
         .config("spark.sql.ansi.enabled", "false")      # bad numbers give NULL instead of crashing
         .getOrCreate())""")
    st.subheader("Where Spark is used, and why")
    st.table(pd.DataFrame([
        ("2. Data & features", "`spark.read.parquet`, `Window`, `lag/lead`, `groupBy`, `join`",
         "Rolling features per stock and z-scores per day over about 750,000 rows"),
        ("3. Data exploration", "`agg`, `groupBy`, `sample`, `ml.stat.Correlation`",
         "Statistics over every row; only small summaries reach pandas"),
        ("4. Training", "`VectorAssembler`, `LinearRegression`, `RandomForestRegressor`, `GBTRegressor`",
         "27 model fits (3 models x 9 folds), trained in parallel with one API"),
        ("7. Regimes", "`groupBy`, then `Pipeline`: `VectorAssembler`, `StandardScaler`, `KMeans`",
         "Averaging across all stock-days is heavy; the clustering reuses the same MLlib pipeline"),
        ("8. Latest scores", "`fit` and `transform` of a final GBT",
         "Same model code and feature vector as training, on all labelled rows"),
    ], columns=["Step", "Spark tools", "Why Spark here"]).set_index("Step"))
    explain("The steps that use Spark, the Spark tools they rely on, and the reason for using it there.",
            "Spark carries the data-heavy stages (features, exploration, training) and is reused for the regimes and the final scores. "
            "Steps 5, 6 and 9 work on small tables of predictions, so they run in pandas. The feature importance chart in step 6 is read from the Spark models trained in step 4.")

    with st.expander("Glossary of terms used in this app"):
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
- **Window function (Spark)**: a calculation over a group of rows, for example "the last 21 days of this stock".
- **Lazy evaluation (Spark)**: Spark only plans the work until an action (count, write, toPandas) forces it to run.
""")

# ============================================================================= 2. DATA & FEATURES
elif PI == 1:
    st.header("2. Data and features")
    st.markdown("""
**Data.** Daily prices of S&P 500 stocks from Yahoo Finance (adjusted for splits and dividends) plus macro indicators from FRED
(VIX fear index, yield curve). Everything is stored as Parquet, a compact format that Spark reads very fast.

**Features.** A model cannot read raw prices, so we turn each stock's history into
13 numbers per day that describe its momentum, risk, trend and liquidity (plus 4 macro variables).
""")
    spark_box(
        """This is the heaviest Spark step. The notebook does five things with the DataFrame API:

1. **Read and clean**: `spark.read.parquet`, then drop missing or non-positive prices and duplicates (one row per stock per day).
2. **Window per stock**: `Window.partitionBy("ticker").orderBy("date")` makes Spark treat each stock as its own ordered timeline, so
   `lag("close", 21)` means "this stock's price 21 trading days ago". Trailing windows (`rowsBetween(-(n-1), 0)`) give rolling averages and volatilities.
3. **Target**: `lead()` looks *forward* to compute the next 21-day return. It is the only place the future is used.
4. **Cross-sectional normalisation**: a second window, `Window.partitionBy("date")`, groups all stocks on the same day to compute z-scores and the excess-return target.
5. **Join, sample and save**: join macro data by date, build a market table with `groupBy("date").agg(...)`, keep every 10th (train) and 21st (test) day with `row_number() % n`,
   and `write.parquet` so later steps reuse the result.""",
        """- **Many rolling calculations on many rows.** Thirteen features, each a rolling window per stock over about 750,000 rows. Spark computes them as one parallel plan,
  split by stock.
- **Two different groupings.** Features group rows by stock, z-scores group rows by date. Spark moves the data between partitions for each grouping automatically;
  doing the same with repeated pandas group-bys on a growing table is slow and memory-hungry.
- **Lazy evaluation.** Spark only builds a plan until the `write` or `count`, then optimises and runs the whole chain once. The result is saved as Parquet and cached,
  so later steps never recompute it.
- **It scales.** Going from 150 to 500 stocks changes one number in the configuration, not the code.""",
        """w = Window.partitionBy("ticker").orderBy("date")        # one ordered timeline per stock
def roll(n): return w.rowsBetween(-(n - 1), 0)         # trailing window: last n rows ending today

df = (px.withColumn("ret_21", F.col("close") / F.lag("close", 21).over(w) - 1)
        .withColumn("vol_21", F.stddev("ret_1").over(roll(21)))
        .withColumn("ma_50_ratio", F.col("close") / F.avg("close").over(roll(50)) - 1)
        # TARGET: the only place we look forward
        .withColumn("fwd_ret", F.lead("close", 1 + 21).over(w) / F.lead("close", 1).over(w) - 1))

wd = Window.partitionBy("date")                         # all stocks on the same day
mu, sd = F.avg("ret_21").over(wd), F.stddev("ret_21").over(wd)
df = df.withColumn("ret_21_cs", F.greatest(F.lit(-3.0), F.least(F.lit(3.0), (F.col("ret_21") - mu) / sd)))""")

    info = pd.DataFrame({"Item": ["Stocks in universe", "Prediction horizon", "Test years", "Data through", "Macro source"],
                         "Value": [meta.get("n_tickers", "?"), f"{meta.get('horizon_days', 21)} trading days (about 1 month)",
                                   f"{min(meta.get('test_years', [0]))} to {max(meta.get('test_years', [0]))}" if meta.get("test_years") else "?",
                                   meta.get("data_through", "?"), meta.get("macro_source", "FRED")]}).astype(str)
    st.table(info.set_index("Item"))
    yrs = meta.get("test_years") or []
    ytxt = f"{min(yrs)} to {max(yrs)}" if yrs else "unknown years"
    explain("The key facts of the dataset used in this run.",
            f"The universe has {meta.get('n_tickers', '?')} stocks, the target is the return over the next {meta.get('horizon_days', 21)} trading days, and the models are tested on {ytxt}.")

    st.subheader("The features")
    st.table(FEAT_TABLE.set_index("Feature"))
    explain("Every input the models receive, grouped by family.",
            "The stock features cover momentum, risk, trend, buying pressure and liquidity, and four macro variables describe the market as a whole. Every feature uses data up to day t only.")

    st.subheader("Two preparation tricks")
    st.markdown("""
- **Cross-sectional z-scores.** Each feature is converted to *how the stock compares with the other stocks on the same day*
  (0 = average, +2 = much higher than peers, clipped at ±3). This stops the model from just learning the overall market level and makes it focus on **which stock is better than its peers**.
  The target is demeaned the same way: the model predicts **excess return versus the average stock**.
- **No look-ahead.** Trailing windows and `lag()` only; macro data is delayed by one day (publication delay);
  trades happen at the close of the day *after* the signal.
""")

# ============================================================================= 3. DATA EXPLORATION
elif PI == 2:
    st.header("3. Data exploration (EDA)")
    st.markdown("Before modelling, we look at the data: how big is it, is anything missing, what does the target look like, "
                "and are the features redundant? This protects us from surprises later.")
    eda = D["eda"]
    spark_box(
        """The exploration runs in Spark on the **full dataset** (every stock-day row), not on a sample, using four patterns:

- **Aggregations** (`agg`, `count`, `sum(isNull)`): dataset size and missing values for every column in a single pass.
- **`groupBy`**: observations per stock and per year. The target histogram is also built in Spark by giving each value a bin with `floor()` and counting.
- **Sampling** (`sample(False, 0.10, seed=42)`): 10 % of the rows for the correlation matrix, computed with Spark MLlib `Correlation`.
- **Only small results leave Spark**: `.toPandas()` is called on results of a few hundred rows at most, which is what this page plots.""",
        """- **Statistics over every row.** Counting nulls, building a histogram and counting rows per stock touch all 718,000 rows. Spark does each in one parallel pass.
- **Small memory footprint.** The notebook and this dashboard never hold the full table in pandas. Only the summaries are collected, so the same exploration still
  works if the data grows ten times.
- **Correlation on a sample.** A 10 % sample is enough to estimate correlations, and MLlib computes the matrix without leaving Spark.""",
        """# missing values for every column, computed in one Spark pass
missing = eda_df.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in check_cols])

# histogram of the target computed inside Spark: bin index = floor((x + 0.5) / 0.02)
hist = (eda_df.withColumn("b", F.floor((F.col("fwd_excess") + 0.5) / 0.02))
              .groupBy("b").count().orderBy("b"))

# correlation matrix with Spark MLlib on a 10% sample
vec = VectorAssembler(inputCols=FEATURE_COLS, outputCol="v").transform(sample_df)
corr = Correlation.corr(vec, "v", "pearson").head()[0].toArray()""")

    if eda is None:
        st.warning("EDA files not found in `./export`. In the notebook, paste and run the cell from `eda_export_cell.py` "
                   "after the export cell, then copy the new `eda_*.csv` and `eda_overview.json` files into `./export`.")
    else:
        ov = eda["overview"]
        c = st.columns(4)
        c[0].metric("Rows (stock-days)", f"{ov['feature_rows']:,}")
        c[1].metric("Stocks", ov["n_tickers"])
        c[2].metric("Model features", ov["n_features"])
        c[3].metric("Period", f"{str(ov['date_min'])[:4]} - {str(ov['date_max'])[:4]}")
        per_stock_rows = ov['feature_rows'] / max(ov['n_tickers'], 1)
        explain("The size of the full prepared dataset, before any train/test sampling.",
                f"{ov['feature_rows']:,} stock-day rows covering {ov['n_tickers']} stocks from {ov['date_min']} to {ov['date_max']}, about {per_stock_rows:,.0f} rows per stock.")

        st.subheader("3.1 How the data shrinks through the Spark pipeline")
        stages = pd.DataFrame({
            "Stage": ["Clean price rows", "Daily feature table", "Modelling rows (sampled)", "Labelled rows"],
            "What Spark did": ["Read Parquet, drop missing / non-positive prices and duplicates",
                               "Window functions, z-scores, macro join (needs 252 days of history)",
                               "Kept every 10th day (train) and 21st day (test) plus the latest date",
                               "Kept rows whose 21-day future return is known"],
            "Rows": [ov["price_rows"], ov["feature_rows"], ov["model_rows"], ov["labelled_rows"]]})
        st.dataframe(stages.style.format({"Rows": "{:,}"}), width="stretch", hide_index=True)
        keep = ov['model_rows'] / ov['feature_rows']
        warm = 1 - ov['feature_rows'] / ov['price_rows']
        explain("The number of rows after each Spark stage.",
                f"The feature table is {warm:.1%} smaller than the cleaned prices, because each stock needs about a year of history before its features exist. "
                f"Sampling keeps {keep:.0%} of the feature rows, and {ov['labelled_rows']:,} of them have a known 21-day target.")

        st.subheader("3.2 Missing values")
        ms = eda["missing"].copy()
        ms.columns = ["Column", "Missing values", "Percentage"]
        st.dataframe(ms.sort_values("Missing values", ascending=False).style.format({"Missing values": "{:,}", "Percentage": "{:.2f}%"}),
                     width="stretch", hide_index=True, height=300)
        n_bad = int((ms[ms["Column"] != "fwd_excess"]["Missing values"] > 0).sum())
        tg = ms[ms["Column"] == "fwd_excess"]
        tg_txt = (f" The target is empty for {int(tg['Missing values'].iloc[0]):,} rows ({tg['Percentage'].iloc[0]:.2f}%): the latest days, whose future return is not known yet, kept on purpose to score the latest date."
                  if len(tg) else "")
        explain("How many values are empty in each model column.",
                ("No feature column has missing values." if n_bad == 0 else f"{n_bad} feature columns have missing values.") + tg_txt)

        st.subheader("3.3 The target: 21-day excess return")
        h = eda["hist"].copy()
        h["mid"] = (h["bin_left"] + h["bin_right"]) / 2
        f = px.bar(h, x="mid", y="count", title="Distribution of 21-day excess returns")
        f.update_traces(marker_color="#60a5fa")
        show(f.update_layout(xaxis_title="Excess return vs the average stock", yaxis_title="Number of stock-days", xaxis_tickformat=".0%"), 380)
        ts = eda["tstats"].iloc[0]
        sk = ts['skew']
        sk_txt = ("big gains are slightly more extreme than big losses" if sk > 0.1
                  else "big losses are slightly more extreme than big gains" if sk < -0.1 else "gains and losses are about equally extreme")
        tail_txt = "fat tails, so very large moves happen more often than a normal curve predicts" if ts['kurtosis'] > 1 else "tails close to a normal curve"
        explain("How often each excess return occurred. Excess return is a stock's next-month return minus the average stock's on the same day.",
                f"Centred at {ts['mean']:.2%} with a typical spread of {ts['std']:.1%}. Skewness is {sk:.2f} ({sk_txt}) and kurtosis is {ts['kurtosis']:.1f}, which means {tail_txt}.")
        tt = eda["tstats"].rename(columns={"count": "Count", "mean": "Mean", "std": "Std dev", "min": "Min", "max": "Max",
                                           "skew": "Skewness", "kurtosis": "Kurtosis"})
        st.dataframe(tt.style.format({"Count": "{:,.0f}", "Mean": "{:.3f}", "Std dev": "{:.3f}", "Min": "{:.3f}", "Max": "{:.3f}",
                                      "Skewness": "{:.2f}", "Kurtosis": "{:.2f}"}), width="stretch", hide_index=True)
        explain("The numbers behind the histogram.",
                f"{ts['count']:,.0f} labelled observations, with excess returns from {ts['min']:.1%} to {ts['max']:.1%}.")

        st.subheader("3.4 Coverage: observations per year and per stock")
        c1, c2 = st.columns(2)
        with c1:
            show(px.bar(eda["per_year"], x="year", y="count", title="Rows per year").update_traces(marker_color="#34d399")
                 .update_layout(xaxis_title="", yaxis_title="Rows"), 340)
        with c2:
            show(px.bar(eda["per_stock"], x="ticker", y="count", title="Rows per stock").update_traces(marker_color="#f472b6")
                 .update_layout(xaxis_title="", yaxis_title="Rows", xaxis_tickangle=-90), 340)
        pc = eda["per_stock"]["count"]
        py = eda["per_year"]["count"]
        trend = "grows over the years" if py.iloc[-1] > py.iloc[0] * 1.1 else "stays roughly even across the years"
        hist_txt = "history length varies a lot between stocks" if pc.min() / pc.max() < 0.5 else "history length is similar across stocks"
        explain("How much data there is per year (left) and per stock (right).",
                f"Rows per year {trend}, from {int(py.min()):,} to {int(py.max()):,}. Stocks have between {int(pc.min()):,} and {int(pc.max()):,} rows (median {int(pc.median()):,}), so {hist_txt}.")

        st.subheader("3.5 Are the features redundant? Correlation heatmap")
        cr = eda["corr"]
        f = px.imshow(cr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", title="Correlation between model features")
        show(f.update_layout(xaxis_tickangle=-90), 620)
        iu = np.triu_indices_from(cr.values, k=1)
        pairs = pd.DataFrame({"Feature A": cr.index[iu[0]], "Feature B": cr.columns[iu[1]], "Correlation": cr.values[iu]})
        top = pairs.reindex(pairs["Correlation"].abs().sort_values(ascending=False).index).head(6)
        n_hi = int((pairs["Correlation"].abs() > 0.8).sum())
        explain("The correlation between every pair of features, from -1 to +1, computed with Spark MLlib on a 10 % sample.",
                f"{n_hi} feature pairs have an absolute correlation above 0.8. The strongest is {top.iloc[0]['Feature A']} with {top.iloc[0]['Feature B']} ({top.iloc[0]['Correlation']:.2f}); "
                "features like these carry nearly the same information, so importance can be shared between them.")
        st.dataframe(top.style.format({"Correlation": "{:.2f}"}), width="stretch", hide_index=True)
        ac = top["Correlation"].abs()
        explain("The six most correlated feature pairs.",
                f"Their absolute correlations run from {ac.max():.2f} down to {ac.min():.2f}.")

        st.subheader("3.6 Scale of the raw features")
        fs = eda["fstats"].rename(columns={"feature": "Feature", "mean": "Mean", "std": "Std dev", "min": "Min", "max": "Max"})
        st.dataframe(fs.style.format({"Mean": "{:.3f}", "Std dev": "{:.3f}", "Min": "{:.3f}", "Max": "{:.3f}"}), width="stretch", hide_index=True)
        sd_ = fs.set_index("Feature")["Std dev"]
        explain("Basic statistics of each feature before normalisation.",
                f"Standard deviations run from {sd_.min():.3f} ({sd_.idxmin()}) to {sd_.max():.3f} ({sd_.idxmax()}), a factor of about {sd_.max() / max(sd_.min(), 1e-9):,.0f}, so the raw features are on very different scales.")

# ============================================================================= 4. TRAINING
elif PI == 3:
    st.header("4. Training the models (walk-forward)")
    st.markdown("""
**Why not a random train/test split?** Random splits mix future days into training, so the model "sees the future" and results look
unrealistically good. Instead, for each test year we train **only on the past**, test on that year, then roll forward and retrain,
exactly like a real strategy would operate.
""")
    spark_box(
        """Training uses **Spark MLlib**:

- **`VectorAssembler`** packs the 17 feature columns into one `features` vector column, the format every MLlib model expects.
- **Estimators** (`LinearRegression` with `elasticNetParam=0` = Ridge, `RandomForestRegressor`, `GBTRegressor`) are configured once in `make_models()`.
- **For each test year**: `filter` the training rows (dates before *test year start - 45 days*), `cache()` them in memory, call `.fit()`, then `.transform()` the test rows to get predictions.
- Only the **predictions** (a few thousand rows per model) are collected with `.toPandas()` and saved as `predictions.parquet`. That file feeds the dashboard.
- Tree models expose **`featureImportances`**, saved for the feature importance chart in step 6.""",
        """- **Many expensive fits.** 3 models x 9 yearly folds is 27 trainings, each on up to about 68,000 rows and 17 features. Tree ensembles are the costly part,
  and MLlib builds trees in parallel across cores (or machines on a cluster).
- **One API for all models.** Linear and tree models share the same `fit` and `transform` calls on the same feature vector, so the walk-forward loop treats them identically.
- **Reuse in memory.** `cache()` keeps each fold's training set in memory, so the three models do not re-read and re-filter it.
- **Scalability.** At 150 stocks a single-machine library could also train these models; MLlib is used so the same training code keeps working with 500 stocks or more.""",
        """asm = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features", handleInvalid="skip")

for y in test_years:                                     # walk-forward: one fold per year
    tr = data.filter(F.col("train_ok") & (F.col("date") < train_end)).cache()
    te = data.filter(F.col("test_ok") & (F.year("date") == y))
    for name in ["Ridge", "RandomForest", "GBT"]:
        fitted = make_models()[name].fit(tr)             # trained in parallel by Spark
        p = fitted.transform(te).select("date", "ticker", "fwd_ret", "pred").toPandas()""")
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
    explain("One row per test year: purple is the training period, orange the 45-day embargo, green the test year.",
            f"{len(years)} yearly folds from {years[0]} to {years[-1]}. Training grows from about {int(years[0]) - 2005} to {int(years[-1]) - 2005} years of history, "
            "and every test year is separated from its training data by 45 days.")

    st.subheader("The three models compared")
    st.table(pd.DataFrame({"Model": list(MODEL_DOC.keys()), "How it works": list(MODEL_DOC.values())}).set_index("Model"))
    explain("The three algorithms from Spark MLlib.",
            "Ridge is the linear baseline; Random Forest and GBT are the non-linear models. All three are trained on identical folds and features, so differences in results come from the model alone.")

# ============================================================================= 5. BACKTEST
elif PI == 4:
    st.header("5. Backtest: would the predictions have made money?")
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
    ends = ", ".join(f"{m} {(1 + BT[m]['net']).cumprod().iloc[-1]:.2f}" for m in sel)
    bv = (1 + BT[best]['net']).cumprod().iloc[-1]
    rel = "above" if bv > u.iloc[-1] else "below"
    spy_txt = f" and {(1 + spy.dropna()).cumprod().iloc[-1]:.2f} for SPY" if spy is not None and spy.notna().sum() > 0 else ""
    explain("What 1 USD would have become by following each strategy after costs, compared with holding the average stock" + (" or the S&P 500 fund (SPY)." if spy is not None else "."),
            f"Final value per 1 USD: {ends}. The average stock ends at {u.iloc[-1]:.2f}{spy_txt}, so {best} finishes {rel} the average stock.")

    show(dd.update_layout(title="Drawdown (fall from previous peak)", yaxis_tickformat=".0%"), 330)
    dds = ", ".join(f"{m} {SUM.loc[m, 'max_drawdown']:.0%}" for m in sel)
    deep = f" The deepest drawdown belongs to {SUM['max_drawdown'].idxmin()}." if len(sel) > 1 else ""
    explain("How far each strategy was below its own best level at every point in time.",
            f"Worst falls: {dds}.{deep}")

    tab = SUM[["ann_return", "ann_vol", "sharpe", "gross_sharpe", "max_drawdown", "hit_rate", "turnover"]].copy()
    for name, s_ in [("Average stock", UNIV), ("SPY buy & hold", SPY)]:
        if s_:
            tab.loc[name] = [s_["ann_return"], s_["ann_vol"], s_["sharpe"], np.nan, s_["max_drawdown"], s_["hit_rate"], np.nan]
    tab.columns = ["Yearly return", "Yearly risk", "Sharpe (after costs)", "Sharpe (before costs)", "Worst drop",
                   "Winning months", "Turnover / month"]
    st.dataframe(tab.style.format("{:.1%}", subset=["Yearly return", "Yearly risk", "Worst drop", "Winning months", "Turnover / month"], na_rep="-")
                 .format("{:.2f}", subset=["Sharpe (after costs)", "Sharpe (before costs)"], na_rep="-")
                 .background_gradient(subset=["Sharpe (after costs)"], cmap="RdYlGn"), width="stretch")
    cmp_txt = f" The average stock has a Sharpe of {UNIV['sharpe']:.2f}" + (f" and SPY {SPY['sharpe']:.2f}" if SPY else "") + "."
    explain("One line per strategy: yearly return and risk, Sharpe (return per unit of risk) before and after costs, worst drop, share of winning months and monthly turnover.",
            f"{best} has the highest net Sharpe ({R['sharpe']:.2f}); costs cut it from {R['gross_sharpe']:.2f} at {R['turnover']:.0%} monthly turnover, and it wins {R['hit_rate']:.0%} of months.{cmp_txt}")

# ============================================================================= 6. IS IT REAL
elif PI == 5:
    st.header("6. Is the signal real or just luck?")
    st.markdown("A good backtest can be luck. Three checks: the **IC** (does the ranking correlate with reality?), "
                "a **placebo test** (can random portfolios do as well?), and **feature importance** (what is the model using?).")

    st.subheader("6.1 Information Coefficient (IC)")
    yr = pd.DataFrame({m: IC[m].groupby(IC[m].index.year).mean() for m in sel})
    f1 = px.bar(yr, barmode="group", color_discrete_map=COLORS, title="Average IC per year")
    show(f1.update_layout(xaxis_title="", yaxis_title="IC"), 350)
    ybest = yr[best]
    explain("Each month, the rank correlation between the model's predictions and the returns that actually happened, averaged by year.",
            f"{best} has a positive IC in {int((ybest > 0).sum())} of {len(yr)} years. The best year is {ybest.idxmax()} ({ybest.max():.3f}) and the weakest is {ybest.idxmin()} ({ybest.min():.3f}).")
    st.dataframe(SUM[["mean_IC", "ICIR", "IC_t"]].rename(columns={"mean_IC": "Mean IC", "ICIR": "IC consistency (ICIR)", "IC_t": "t-statistic"})
                 .style.format("{:.3f}"), width="stretch")
    explain("The IC per model: mean IC is the average ranking skill, ICIR is the mean divided by its variation, and the t-statistic measures the distance from zero (above about 2 is usually taken as not luck).",
            f"{best} has a mean IC of {R['mean_IC']:.3f}, an ICIR of {R['ICIR']:.2f} and t = {R['IC_t']:.1f}, "
            + ("so the signal is statistically distinguishable from zero." if R["IC_t"] > 2 else "so luck cannot be ruled out."))

    st.subheader("6.2 Placebo test")
    null = placebo(preds[preds["model"] == sel[0]], Q)
    f3 = go.Figure(go.Histogram(x=null, nbinsx=30, marker_color="#475569", name="300 random portfolios"))
    for m in sel:
        g = SUM.loc[m, "gross_sharpe"]
        f3.add_vline(x=g, line_width=3, line_color=COLORS.get(m), annotation_text=f"{m} p={(null >= g).mean():.3f}")
    show(f3.update_layout(title="Sharpe of 300 random portfolios vs our models", xaxis_title="Sharpe (before costs)", yaxis_title="Count"), 380)
    pb = (null >= SUM.loc[best, "gross_sharpe"]).mean()
    pbs = ", ".join(f"{m} p = {(null >= SUM.loc[m, 'gross_sharpe']).mean():.3f}" for m in sel)
    explain("300 portfolios that pick stocks at random (same dates and size) give the grey histogram of Sharpe ratios; the p value is the share of random portfolios that did at least as well as a model.",
            f"Random portfolios centre on a Sharpe of {np.median(null):.2f}. {pbs}. "
            + (f"Very few random portfolios match {best}." if pb < 0.05 else f"Random portfolios often match {best}, so luck is a real possibility."))

    st.subheader("6.3 What does the model use?")
    if D["imp"] is None:
        st.info("feature_importance.csv not found in ./export")
    else:
        imp = D["imp"].copy()
        imp.index = [i.replace("_cs", "") for i in imp.index]
        f = px.bar(imp.sort_values(imp.columns[0]), orientation="h", barmode="group", color_discrete_map=COLORS,
                   title="Feature importance (average over all folds)")
        show(f.update_layout(xaxis_title="Importance", yaxis_title=""), 480)
        parts = []
        for col_ in imp.columns:
            t3 = imp[col_].nlargest(3)
            parts.append(f"{col_}: {', '.join(t3.index)} ({t3.sum():.0%} of importance)")
        explain("How much each feature contributed to the tree models' decisions (Ridge has no such measure), read from the Spark models trained in step 4.",
                "Top three features per model: " + "; ".join(parts) + ".")

# ============================================================================= 7. REGIMES
elif PI == 6:
    st.header("7. Does it depend on the market regime?")
    st.markdown("A strategy can work in calm markets and fail in crises. We let **K-means clustering (k=3)** group the days using "
                "the VIX, the yield-curve slope, average stock volatility and average 1-month return. It is **fitted on training dates only**. "
                "Clusters are named by volatility: lowest = *Calm*, highest = *Stress*.")
    spark_box(
        """Regimes use Spark in two places:

1. **Market table** (heavy): in step 2, `groupBy("date").agg(avg(vol_21), avg(ret_21))` collapses all stock-days into one row per day (average market volatility and return).
2. **`Pipeline`** (light): `VectorAssembler` (pack VIX, slope, volatility, return), then `StandardScaler` (same scale), then `KMeans(k=3)`.
   For each test year the pipeline is `.fit()` on dates **before** the year only, then `.transform()` assigns each test date to the nearest cluster centre.
   Clusters are named by their average volatility: lowest = Calm, middle = Normal, highest = Stress.""",
        """- **The aggregation is the big part.** Averaging across every stock for every day reads the whole stock-day table, which is where Spark's parallelism matters.
- **The clustering itself is small.** The market table has about one row per trading day, so K-means here is cheap. Spark is still used because the pipeline object
  (assemble, scale, cluster) is fitted on the past and re-applied to new dates with the same code as the other models, and it keeps the whole project in one engine.""",
        """pipe = Pipeline(stages=[
    VectorAssembler(inputCols=["vix", "slope", "mkt_vol", "mkt_ret_21"], outputCol="raw"),
    StandardScaler(inputCol="raw", outputCol="z", withMean=True, withStd=True),
    KMeans(k=3, seed=42, featuresCol="z", predictionCol="cluster")]).fit(to_spark(train_dates))   # past only
labels = pipe.transform(to_spark(test_dates)).select("rid", "cluster")""")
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
        loss_txt = f"The strategy loses money in the {bm.idxmin()} regime." if bm.min() < 0 else "The strategy earns money in every regime."
        explain("Average monthly profit of the long-short strategy during each type of market.",
                f"For {best}, the best regime is {bm.idxmax()} ({bm.max():.2%} per month) and the worst is {bm.idxmin()} ({bm.min():.2%}). {loss_txt}")

        f2 = px.scatter(reg, x="date", y="regime", color="regime", category_orders={"regime": ORDER},
                        color_discrete_map=REGIME_COLORS, title="Which regime was each day in?")
        show(f2.update_layout(showlegend=False, yaxis_title="", xaxis_title=""), 300)
        share = reg["regime"].value_counts(normalize=True).reindex(ORDER).fillna(0)
        explain("The regime assigned to every test date.",
                "Share of test dates by regime: " + ", ".join(f"{k} {share[k]:.0%}" for k in ORDER) + ".")

        cnt = res[sel[0]]["count"].reindex(ORDER).rename("Months")
        tbl = pd.concat([mean.add_suffix(" (avg monthly return)"), cnt], axis=1)
        st.dataframe(tbl.style.format("{:.2%}", subset=tbl.columns[:-1], na_rep="-").format("{:.0f}", subset=["Months"], na_rep="-"),
                     width="stretch")
        cn = cnt.fillna(0).astype(int)
        explain("The numbers behind the bar chart, plus how many rebalance months fall in each regime.",
                "Months per regime: " + ", ".join(f"{k} {cn[k]}" for k in ORDER) + f". The smallest group has {cn.min()} months, so its average is the least reliable.")

# ============================================================================= 8. LATEST SCORES
elif PI == 7:
    st.header("8. Latest stock scores (the live signal)")
    spark_box(
        """After the research is finished, the notebook trains **one final GBT on all labelled data** with the same MLlib code, then
`.transform()`s the **latest date** (the rows that have no target yet) to score every stock. The result is a table with one row per stock, saved as
`signals_latest.csv`. This page only reads that file; no Spark runs in the dashboard.""",
        """- **Identical preprocessing.** The final model reuses the same `make_models()` definition and the same feature vector as in training, so the live scores are computed
  exactly like the backtested ones.
- **Same scale as training.** The final fit uses all labelled rows (about 100,000), the largest training set of the project, which is the case MLlib is built for.
- **Small output.** Only the scored latest date is collected with `.toPandas()`.""",
        """final_gbt = make_models()["GBT"].fit(data.filter(F.col("train_ok")))        # all labelled data
scored = final_gbt.transform(latest_data).select("date", "ticker", "pred").toPandas()   # latest date""")
    sg = D["signals"]
    if sg is None:
        st.info("signals_latest.csv not found in ./export")
    else:
        st.markdown(f"Scores are for data through **{meta.get('data_through', '?')}**. **Rank 1 = highest predicted excess return.**")
        n = st.slider("How many stocks at each end", 5, 25, 10)
        top, bot = sg.nsmallest(n, "rank"), sg.nlargest(n, "rank")
        c1, c2 = st.columns(2)
        with c1:
            show(px.bar(top, x="score", y="ticker", orientation="h", title=f"Top {n}: long candidates",
                        color_discrete_sequence=["#34d399"]).update_yaxes(autorange="reversed"), 380)
        with c2:
            show(px.bar(bot, x="score", y="ticker", orientation="h", title=f"Bottom {n}: short candidates",
                        color_discrete_sequence=["#f87171"]), 380)
        explain("The stocks the model likes most (left, long candidates) and least (right, short candidates) right now. The score is the predicted excess return versus the average stock over the next 21 days.",
                f"The top scores are {', '.join(top['ticker'].head(3))} (highest {top['score'].max():.3f}); the lowest scores are {', '.join(bot['ticker'].head(3))} (lowest {bot['score'].min():.3f}).")
        txt = st.text_input("Search a ticker")
        view = sg[sg["ticker"].str.contains(txt.upper())] if txt else sg
        st.dataframe(view, width="stretch", hide_index=True)
        explain("The full list of stocks with their score, rank and key features.",
                f"{len(sg)} stocks are scored, from {sg['score'].min():.3f} to {sg['score'].max():.3f}. Rank 1 is {sg.loc[sg['rank'].idxmin(), 'ticker']}.")
        st.download_button("Download signals (CSV)", sg.to_csv(index=False), "signals_latest.csv")

# ============================================================================= 9. CONCLUSIONS
else:
    st.header("9. Conclusions and limits")
    null = placebo(preds[preds["model"] == sel[0]], Q)
    pb = (null >= R["gross_sharpe"]).mean()
    lin = SUM.loc["Ridge"] if "Ridge" in SUM.index else None
    st.subheader("Answers to the research questions (for the current settings)")
    st.markdown(f"""
1. **Is there signal?** {best} has a mean IC of **{R['mean_IC']:.3f}** with t-stat **{R['IC_t']:.1f}**. {"This is statistically distinguishable from zero." if R['IC_t'] > 2 else "Luck cannot be ruled out."}
2. **Does it survive costs?** Sharpe goes from **{R['gross_sharpe']:.2f}** (before costs) to **{R['sharpe']:.2f}** (after {cost} bps), with **{R['turnover']:.0%}** monthly turnover.
3. **Do non-linear models help?** {f"Ridge net Sharpe is **{lin['sharpe']:.2f}** versus **{R['sharpe']:.2f}** for {best}." if lin is not None and best != "Ridge" else "Compare Ridge with the tree models in step 5."}
4. **Is it robust?** Placebo p-value for {best}: **{pb:.3f}**. See step 7 for the regime breakdown and step 6.3 for the features used.
5. **When does it fail?** Check the regime chart in step 7: bars below zero show the market conditions where the strategy loses money.
""")
    passes = R['IC_t'] > 2 and pb < 0.05
    explain("Plain-language answers generated from this run's numbers.",
            ("The signal passes both statistical checks (t-statistic above 2 and placebo p below 0.05)." if passes
             else "The signal does not pass both statistical checks (t-statistic above 2 and placebo p below 0.05).")
            + f" The net Sharpe of {best} is {R['sharpe']:.2f} against {UNIV['sharpe']:.2f} for the average stock.")
    c1, c2 = st.columns(2)
    c1.markdown("#### Leakage checklist (what keeps the test honest)\n- Trailing windows and `lag()` only\n- Macro data delayed 1 day\n- Trade at close of *t+1*\n"
                "- Z-scores use same-day data only\n- Walk-forward splits with a 45-day embargo\n- Regimes fitted on training dates only\n- Costs charged on every rebalance")
    c2.markdown("#### Limitations (stated honestly)\n- **Survivorship bias:** only today's S&P 500 members\n- Flat costs, no market impact, free shorting\n"
                "- One universe and period (large US stocks)\n- Overlapping labels handled by embargo, not purged CV")
    st.markdown("**Stack:** PySpark (window functions, MLlib Ridge / Random Forest / GBT / K-means), Parquet, FRED, yfinance, Streamlit, Plotly")
    st.warning(meta.get("disclaimer", "Research project. Not investment advice."))
