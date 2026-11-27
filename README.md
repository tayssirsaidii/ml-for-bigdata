# Stock Return Prediction at Scale: dashboard

Interactive front-end for the PySpark notebook `StockReturn_PySpark_Final.ipynb`.

## 1. Use your real results
Run the notebook (section 7 creates `export_files.zip`), unzip it into `./export/` so you have:
`predictions.parquet, signals_latest.csv, regimes.csv, current_regime.csv, feature_importance.csv, spy_returns.csv, meta.json`.
Without `./export`, the app runs on clearly-labelled synthetic demo data.

## 2. Run locally
    pip install -r requirements.txt
    streamlit run app.py

## 3. Deploy (free)
Push this folder (app.py, requirements.txt, export/) to GitHub, then on share.streamlit.io choose the repo and `app.py`.
