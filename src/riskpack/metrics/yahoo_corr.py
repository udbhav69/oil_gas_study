from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf


COMMODITY_TICKERS = {
    "Crude Oil": "CL=F",
    "Brent Crude": "BZ=F",
    "Natural Gas": "NG=F",
    "Copper": "HG=F",
    "Silver": "SI=F",
    "Gold": "GC=F",
}


def _fallback_prices(period_days: int = 2000) -> pd.DataFrame:
    dates = pd.bdate_range(end=datetime.utcnow().date(), periods=period_days)
    rng = np.random.default_rng(123)

    crude = 78 + np.cumsum(rng.normal(0.01, 0.65, len(dates)))
    brent = crude * 1.03 + rng.normal(0, 0.6, len(dates))
    natgas = 3.2 + np.cumsum(rng.normal(0.0, 0.08, len(dates)))
    copper = 4.1 + np.cumsum(rng.normal(0.0, 0.03, len(dates)))
    silver = 24 + np.cumsum(rng.normal(0.0, 0.25, len(dates)))
    gold = 1900 + np.cumsum(rng.normal(0.2, 10.0, len(dates)))

    return pd.DataFrame(
        {
            "Crude Oil": crude,
            "Brent Crude": brent,
            "Natural Gas": natgas,
            "Copper": copper,
            "Silver": silver,
            "Gold": gold,
        },
        index=dates,
    )


def _regime_label(corr_60: float, corr_252: float) -> str:
    if corr_60 >= 0.7 and corr_252 >= 0.5:
        return "Strong Positive"
    if corr_60 >= 0.3 and corr_252 >= 0.2:
        return "Moderate Positive"
    if corr_60 <= -0.5 and corr_252 <= -0.3:
        return "Strong Negative"
    if corr_60 <= -0.2:
        return "Moderate Negative"
    return "Low/Neutral"


def compute_yahoo_commodity_correlations(
    period: str = "10y",
    interval: str = "1d",
    windows: tuple[int, int, int] = (60, 120, 252),
    base_col: str = "Crude Oil",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tickers = list(COMMODITY_TICKERS.values())

    prices: pd.DataFrame
    try:
        raw = yf.download(tickers=tickers, period=period, interval=interval, auto_adjust=False, progress=False)
        if raw.empty:
            raise ValueError("Empty Yahoo download")

        close = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
        close = close.sort_index().dropna(how="all")

        reverse_map = {v: k for k, v in COMMODITY_TICKERS.items()}
        close = close.rename(columns=reverse_map)
        prices = close

        if base_col not in prices.columns:
            raise ValueError("Missing base crude series from Yahoo data")
    except Exception:
        prices = _fallback_prices()

    returns = prices.pct_change().dropna(how="all")

    long_rows: list[dict[str, object]] = []
    for window in windows:
        for commodity in returns.columns:
            if commodity == base_col:
                continue
            series = returns[base_col].rolling(window).corr(returns[commodity])
            for dt, val in series.dropna().items():
                long_rows.append(
                    {
                        "date": pd.to_datetime(dt),
                        "window": int(window),
                        "commodity": commodity,
                        "rolling_corr": float(val),
                    }
                )

    corr_long = pd.DataFrame(long_rows)
    if corr_long.empty:
        regime = pd.DataFrame(columns=["commodity", "corr_60", "corr_120", "corr_252", "delta_60_252", "regime"]) 
        corr_matrix = pd.DataFrame()
        return prices, returns, corr_long, regime, corr_matrix

    latest_dt = corr_long["date"].max()
    latest_slice = corr_long[corr_long["date"] == latest_dt].copy()
    regime = latest_slice.pivot_table(index="commodity", columns="window", values="rolling_corr", aggfunc="mean").reset_index()
    regime = regime.rename(columns={60: "corr_60", 120: "corr_120", 252: "corr_252"})

    for col in ["corr_60", "corr_120", "corr_252"]:
        if col not in regime.columns:
            regime[col] = np.nan
        regime[col] = pd.to_numeric(regime[col], errors="coerce")

    regime["delta_60_252"] = regime["corr_60"] - regime["corr_252"]
    regime["regime"] = regime.apply(
        lambda row: _regime_label(
            float(row["corr_60"]) if pd.notna(row["corr_60"]) else 0.0,
            float(row["corr_252"]) if pd.notna(row["corr_252"]) else 0.0,
        ),
        axis=1,
    )

    corr_long["rolling_corr"] = pd.to_numeric(corr_long["rolling_corr"], errors="coerce")
    corr_long = corr_long.sort_values(["date", "window", "commodity"])

    regime[["corr_60", "corr_120", "corr_252", "delta_60_252"]] = regime[
        ["corr_60", "corr_120", "corr_252", "delta_60_252"]
    ].round(6)
    regime = regime.sort_values("corr_60", ascending=False).reset_index(drop=True)
    matrix_window = max(windows)
    corr_matrix = returns.tail(matrix_window).corr().round(6)

    return prices, returns, corr_long, regime, corr_matrix
