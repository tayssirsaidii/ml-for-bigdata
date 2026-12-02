# ============================================================
# 7.1 EXPORT THE EDA RESULTS FOR THE DASHBOARD
# Paste this as a NEW CELL right after the export cell (the one that writes signals_latest.csv, meta.json ...).
# Spark does the heavy aggregation on all rows; only tiny summaries are collected with .toPandas().
# Then copy the new eda_* files from EXPORT_DIR into the app's ./export folder.
# ============================================================
import json
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation

eda_df = spark.read.parquet(FULL_PATH)            # full daily dataset BEFORE train/test sampling
n_rows = eda_df.count()

# ---- 1) overview: how many rows survive each Spark stage
dmin, dmax = eda_df.agg(F.min("date"), F.max("date")).first()
overview = {
    "price_rows": int(px.count()),                # cleaned prices (after dropna / filter / dropDuplicates)
    "feature_rows": int(n_rows),                  # one row per stock-day with all features
    "model_rows": int(feat.count()),              # sampled rows (every 10th / 21st day + latest date)
    "labelled_rows": int(data.count()),           # rows that have a known 21-day target
    "n_tickers": int(n_tickers),
    "n_features": len(FEATURE_COLS),
    "date_min": str(dmin), "date_max": str(dmax),
    "spark_version": spark.version,
}
json.dump(overview, open(f"{EXPORT_DIR}/eda_overview.json", "w"), indent=2)

# ---- 2) missing values per model column (sum of isNull over all rows)
check_cols = FEATURE_COLS + ["fwd_excess"]
m = eda_df.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in check_cols]).first().asDict()
missing = pd.DataFrame({"feature": list(m.keys()), "missing": [int(v or 0) for v in m.values()]})
missing["pct"] = missing["missing"] / n_rows * 100
missing.to_csv(f"{EXPORT_DIR}/eda_missing.csv", index=False)

# ---- 3) target distribution: histogram computed IN Spark (50 bins of width 0.02 between -50% and +50%)
W = 0.02
hist = (eda_df.where(F.col("fwd_excess").isNotNull())
        .withColumn("b", F.least(F.lit(49), F.floor((F.col("fwd_excess") + 0.5) / W)))
        .groupBy("b").count().orderBy("b").toPandas())
hist["bin_left"] = -0.5 + hist["b"] * W
hist["bin_right"] = hist["bin_left"] + W
hist[["bin_left", "bin_right", "count"]].to_csv(f"{EXPORT_DIR}/eda_target_hist.csv", index=False)

t = eda_df.agg(F.count("fwd_excess").alias("count"), F.mean("fwd_excess").alias("mean"),
               F.stddev("fwd_excess").alias("std"), F.min("fwd_excess").alias("min"),
               F.max("fwd_excess").alias("max"), F.skewness("fwd_excess").alias("skew"),
               F.kurtosis("fwd_excess").alias("kurtosis")).toPandas()
t.to_csv(f"{EXPORT_DIR}/eda_target_stats.csv", index=False)

# ---- 4) coverage: observations per stock and per year
eda_df.groupBy("ticker").count().orderBy(F.desc("count")).toPandas() \
      .to_csv(f"{EXPORT_DIR}/eda_obs_per_stock.csv", index=False)
eda_df.groupBy(F.year("date").alias("year")).count().orderBy("year").toPandas() \
      .to_csv(f"{EXPORT_DIR}/eda_obs_per_year.csv", index=False)

# ---- 5) correlation matrix of the model features, computed with Spark MLlib on a 10% sample
samp = eda_df.select(*FEATURE_COLS).dropna().sample(False, 0.10, seed=42)
vec = VectorAssembler(inputCols=FEATURE_COLS, outputCol="v").transform(samp).select("v")
mat = Correlation.corr(vec, "v", "pearson").head()[0].toArray()
pd.DataFrame(mat, index=FEATURE_COLS, columns=FEATURE_COLS).to_csv(f"{EXPORT_DIR}/eda_corr.csv")

# ---- 6) summary statistics of the RAW (un-normalised) features
aggs = []
for c in FEATS:
    aggs += [F.mean(c).alias(c + "__mean"), F.stddev(c).alias(c + "__std"),
             F.min(c).alias(c + "__min"), F.max(c).alias(c + "__max")]
r = eda_df.agg(*aggs).first().asDict()
pd.DataFrame([{"feature": c, "mean": r[c + "__mean"], "std": r[c + "__std"],
               "min": r[c + "__min"], "max": r[c + "__max"]} for c in FEATS]) \
  .to_csv(f"{EXPORT_DIR}/eda_feature_stats.csv", index=False)

print(sorted(f for f in os.listdir(EXPORT_DIR) if f.startswith("eda_")))
