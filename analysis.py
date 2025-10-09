from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from statsmodels.api import OLS, add_constant

DATA_PATH = Path("u:/assignment-Tilak/Intern test 2 - correlation regression - Copy.xls")
OUTPUT_DIR = Path("u:/assignment-Tilak/outputs")
CORR_DIR = OUTPUT_DIR / "correlation_matrices"

FEATURE_COLUMNS: List[str] = [
    "sales_growth",
    "ebitda_margin_change",
    "ebitda_growth",
    "pat_growth",
    "pat_margin_change",
]

FEATURE_LABELS: Dict[str, str] = {
    "sales_growth": "Sales Growth",
    "ebitda_margin_change": "EBITDA Margin Change",
    "ebitda_growth": "EBITDA Growth",
    "pat_growth": "PAT Growth",
    "pat_margin_change": "PAT Margin Change",
}

NAME_TO_TICKER: Dict[str, str] = {
    "Tata Consultancy Services Limited": "TCS",
    "Infosys Limited": "INFY",
    "HCL Technologies Limited": "HCLTECH",
    "Wipro Limited": "WIPRO",
    "Tech Mahindra Limited": "TECHM",
}

sns.set_theme(style="whitegrid")


def load_price_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_excel(path, sheet_name=0)
    company_meta = pd.DataFrame(
        {
            "identifier": raw.columns[1:],
            "name": raw.iloc[0, 1:].tolist(),
            "isin": raw.iloc[1, 1:].tolist(),
            "exchange_ticker": raw.iloc[2, 1:].tolist(),
            "market_value": raw.iloc[3, 1:].tolist(),
        }
    )
    company_meta["ticker"] = company_meta["name"].map(NAME_TO_TICKER)
    if company_meta["ticker"].isna().any():
        missing = company_meta.loc[company_meta["ticker"].isna(), "name"].tolist()
        raise ValueError(f"Unable to map tickers for: {missing}")
    price_data = raw.iloc[4:].rename(columns={"Symbol": "Date"})
    price_data["Date"] = pd.to_datetime(price_data["Date"], errors="coerce")
    price_data = price_data.dropna(subset=["Date"]).set_index("Date").sort_index()
    price_data = price_data.apply(pd.to_numeric, errors="coerce")
    price_data = price_data.loc[:, company_meta["identifier"].tolist()]
    return price_data, company_meta


def load_fundamental_data(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=1)
    value_cols = [c for c in raw.columns if isinstance(c, int)]
    melted = raw.melt(
        id_vars=["Ticker", "ISIN", "Company name", "Field"],
        value_vars=value_cols,
        var_name="Year",
        value_name="Value",
    )
    melted.dropna(subset=["Value"], inplace=True)
    melted["Field"] = melted["Field"].str.strip().str.lower()
    melted = melted[melted["Field"].isin(["sales", "ebitda", "pat"])]
    melted["Year"] = melted["Year"].astype(int)
    pivot = (
        melted.pivot_table(
            index=["Ticker", "ISIN", "Company name", "Year"],
            columns="Field",
            values="Value",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    return pivot


def engineer_fundamental_features(fundamentals: pd.DataFrame) -> pd.DataFrame:
    records: List[pd.DataFrame] = []
    for ticker, group in fundamentals.groupby("Ticker"):
        ordered = group.sort_values("Year").copy()
        ordered.replace({0: np.nan}, inplace=True)
        ordered["sales_growth"] = ordered["sales"].pct_change()
        ordered["ebitda_growth"] = ordered["ebitda"].pct_change()
        ordered["pat_growth"] = ordered["pat"].pct_change()
        ordered["ebitda_margin"] = ordered["ebitda"] / ordered["sales"]
        ordered["pat_margin"] = ordered["pat"] / ordered["sales"]
        ordered["ebitda_margin_change"] = ordered["ebitda_margin"].diff()
        ordered["pat_margin_change"] = ordered["pat_margin"].diff()
        engineered = ordered[
            [
                "Ticker",
                "ISIN",
                "Company name",
                "Year",
                "sales_growth",
                "ebitda_margin_change",
                "ebitda_growth",
                "pat_growth",
                "pat_margin_change",
            ]
        ].copy()
        engineered.replace([np.inf, -np.inf], np.nan, inplace=True)
        engineered.dropna(subset=FEATURE_COLUMNS, how="any", inplace=True)
        records.append(engineered)
    if not records:
        raise ValueError("No fundamental features available after engineering.")
    result = pd.concat(records, ignore_index=True)
    result.rename(columns={"Year": "year", "Ticker": "ticker"}, inplace=True)
    return result


def prepare_price_features(price_data: pd.DataFrame, company_meta: pd.DataFrame) -> pd.DataFrame:
    annual = price_data.resample("Y").mean().dropna(how="all")
    annual.index = annual.index.year
    annual.index.name = "year"
    rename_map = dict(zip(company_meta["identifier"], company_meta["ticker"]))
    annual = annual.rename(columns=rename_map)
    long_prices = annual.reset_index().melt(
        id_vars="year", value_name="stock_price", var_name="ticker"
    )
    long_prices.dropna(subset=["stock_price"], inplace=True)
    return long_prices


def ensure_output_dirs() -> None:
    CORR_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_company_analysis(df: pd.DataFrame) -> dict:
    df_numeric = df[["stock_price", *FEATURE_COLUMNS]].dropna().copy()
    df_numeric = df_numeric.loc[:, df_numeric.apply(lambda col: col.nunique() > 1)]
    if "stock_price" not in df_numeric.columns:
        return {}
    available_features = [c for c in FEATURE_COLUMNS if c in df_numeric.columns]
    if not available_features:
        return {}
    if df_numeric.shape[0] <= len(available_features):
        return {}
    corr_series = df_numeric.corr(numeric_only=True).loc[
        "stock_price", available_features
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_numeric[available_features])
    X_scaled = pd.DataFrame(
        X_scaled, columns=available_features, index=df_numeric.index
    )
    X_scaled = X_scaled.loc[:, X_scaled.apply(lambda col: not math.isclose(col.std(ddof=0), 0.0))]
    if X_scaled.empty:
        return {}
    X_const = add_constant(X_scaled)
    model = OLS(df_numeric.loc[X_const.index, "stock_price"], X_const).fit()
    params = model.params
    pvalues = model.pvalues
    bse = model.bse
    top_variables = (
        pvalues.drop(labels=["const"], errors="ignore")
        .sort_values()
        .head(3)
        .index.tolist()
    )
    return {
        "corr": corr_series,
        "model": model,
        "available_features": available_features,
        "params": params,
        "pvalues": pvalues,
        "bse": bse,
        "top_variables": top_variables,
        "n_obs": len(df_numeric),
    }


def save_correlation_outputs(corr_series: pd.Series, ticker: str) -> None:
    corr_df = corr_series.rename("correlation").to_frame()
    corr_df.index.name = "feature"
    corr_df.to_csv(CORR_DIR / f"{ticker}_correlation.csv")
    plot_df = corr_series.rename(index=FEATURE_LABELS).sort_values()
    plt.figure(figsize=(8, 4))
    sns.barplot(x=plot_df.index, y=plot_df.values, palette="viridis")
    plt.ylim(-1, 1)
    plt.ylabel("Pearson Correlation")
    plt.xlabel("")
    plt.title(f"{ticker} Stock Price vs Fundamentals")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"corr_{ticker}.png", dpi=200)
    plt.close()


def main() -> None:
    ensure_output_dirs()
    price_data, company_meta = load_price_data(DATA_PATH)
    fundamentals = load_fundamental_data(DATA_PATH)
    engineered_fundamentals = engineer_fundamental_features(fundamentals)
    price_features = prepare_price_features(price_data, company_meta)
    merged = price_features.merge(
        engineered_fundamentals,
        on=["ticker", "year"],
        how="inner",
        suffixes=("_price", "_fund"),
    )
    corr_matrix: Dict[str, pd.Series] = {}
    regression_summary_rows: List[Dict[str, object]] = []
    regression_detailed_rows: List[Dict[str, object]] = []
    r_squared_rows: List[Dict[str, object]] = []
    for ticker, group in merged.groupby("ticker"):
        analysis = run_company_analysis(group)
        if not analysis:
            continue
        corr_matrix[ticker] = analysis["corr"]
        save_correlation_outputs(analysis["corr"], ticker)
        model = analysis["model"]
        top_labels = [FEATURE_LABELS.get(var, var) for var in analysis["top_variables"]]
        regression_summary_rows.append(
            {
                "ticker": ticker,
                "company_name": NAME_TO_TICKER.keys()
                if ticker not in company_meta["ticker"].values
                else company_meta.loc[company_meta["ticker"] == ticker, "name"].iloc[0],
                "n_observations": analysis["n_obs"],
                "r_squared": model.rsquared,
                "adjusted_r_squared": model.rsquared_adj,
                "aic": model.aic,
                "bic": model.bic,
                "top_variables": "; ".join(top_labels),
            }
        )
        for feature in analysis["params"].index:
            regression_detailed_rows.append(
                {
                    "ticker": ticker,
                    "term": "Intercept" if feature == "const" else FEATURE_LABELS.get(feature, feature),
                    "coefficient": analysis["params"][feature],
                    "std_error": analysis["bse"][feature],
                    "p_value": analysis["pvalues"][feature],
                }
            )
        r_squared_rows.append({"ticker": ticker, "r_squared": model.rsquared})
    if corr_matrix:
        corr_df = pd.DataFrame(corr_matrix).T.reindex(columns=FEATURE_COLUMNS)
        corr_df.to_csv(OUTPUT_DIR / "correlation_matrix.csv")
    if regression_summary_rows:
        pd.DataFrame(regression_summary_rows).sort_values("ticker").to_csv(
            OUTPUT_DIR / "regression_summary.csv", index=False
        )
    if regression_detailed_rows:
        pd.DataFrame(regression_detailed_rows).to_csv(
            OUTPUT_DIR / "regression_detailed.csv", index=False
        )
    if r_squared_rows:
        r_squared_df = pd.DataFrame(r_squared_rows).sort_values("ticker")
        plt.figure(figsize=(6, 4))
        plt.plot(
            r_squared_df["ticker"], r_squared_df["r_squared"], marker="o", linestyle="-"
        )
        plt.ylim(0, 1)
        plt.ylabel("R²")
        plt.xlabel("Ticker")
        plt.title("OLS R² by Company")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "r_squared_per_company.png", dpi=200)
        plt.close()


if __name__ == "__main__":
    main()