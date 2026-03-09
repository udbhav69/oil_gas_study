#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Yahoo commodity history and compute rolling correlations vs crude oil.")
    parser.add_argument("--period", default="10y", help="Yahoo history period (default: 10y)")
    parser.add_argument("--interval", default="1d", help="Yahoo history interval (default: 1d)")
    parser.add_argument("--output-dir", default="output/data", help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tickers = list(COMMODITY_TICKERS.values())
    data = yf.download(tickers=tickers, period=args.period, interval=args.interval, auto_adjust=False, progress=False)

    if data.empty:
        raise RuntimeError("No data returned from Yahoo Finance.")

    close = data["Close"].copy() if isinstance(data.columns, pd.MultiIndex) else data.copy()
    close = close.sort_index().dropna(how="all")

    # Rename columns from ticker to commodity name for readable outputs.
    reverse_map = {v: k for k, v in COMMODITY_TICKERS.items()}
    close = close.rename(columns=reverse_map)

    returns = close.pct_change().dropna(how="all")

    base_col = "Crude Oil"
    if base_col not in returns.columns:
        raise RuntimeError("Crude Oil series is missing; cannot compute correlation.")

    windows = [60, 120, 252]
    long_rows: list[dict[str, object]] = []
    for window in windows:
        for col in returns.columns:
            if col == base_col:
                continue
            series = returns[base_col].rolling(window).corr(returns[col]).dropna()
            for dt, val in series.items():
                long_rows.append(
                    {
                        "date": pd.to_datetime(dt),
                        "window": int(window),
                        "commodity": col,
                        "rolling_corr": float(val),
                    }
                )
    corr_long = pd.DataFrame(long_rows).sort_values(["date", "window", "commodity"])

    latest_date = corr_long["date"].max()
    latest_slice = corr_long[corr_long["date"] == latest_date]
    regime = latest_slice.pivot_table(index="commodity", columns="window", values="rolling_corr", aggfunc="mean").reset_index()
    regime = regime.rename(columns={60: "corr_60", 120: "corr_120", 252: "corr_252"})
    for col in ["corr_60", "corr_120", "corr_252"]:
        if col not in regime.columns:
            regime[col] = pd.NA
    regime["delta_60_252"] = pd.to_numeric(regime["corr_60"], errors="coerce") - pd.to_numeric(regime["corr_252"], errors="coerce")

    def _regime_label(row: pd.Series) -> str:
        c60 = float(row["corr_60"]) if pd.notna(row["corr_60"]) else 0.0
        c252 = float(row["corr_252"]) if pd.notna(row["corr_252"]) else 0.0
        if c60 >= 0.7 and c252 >= 0.5:
            return "Strong Positive"
        if c60 >= 0.3 and c252 >= 0.2:
            return "Moderate Positive"
        if c60 <= -0.5 and c252 <= -0.3:
            return "Strong Negative"
        if c60 <= -0.2:
            return "Moderate Negative"
        return "Low/Neutral"

    regime["regime"] = regime.apply(_regime_label, axis=1)
    regime = regime.sort_values("corr_60", ascending=False)

    corr_matrix = returns.tail(252).corr()

    close.to_csv(output_dir / "yahoo_commodities_prices.csv")
    returns.to_csv(output_dir / "yahoo_commodities_returns.csv")
    corr_long.to_csv(output_dir / "yahoo_rolling_corr_long.csv", index=False)
    regime.to_csv(output_dir / "yahoo_corr_regime_table.csv", index=False)
    corr_matrix.to_csv(output_dir / "yahoo_corr_matrix_252d.csv")

    print(f"Saved prices: {output_dir / 'yahoo_commodities_prices.csv'}")
    print(f"Saved returns: {output_dir / 'yahoo_commodities_returns.csv'}")
    print(f"Saved rolling correlation long series: {output_dir / 'yahoo_rolling_corr_long.csv'}")
    print(f"Saved latest regime table: {output_dir / 'yahoo_corr_regime_table.csv'}")
    print(f"Saved 252d correlation matrix: {output_dir / 'yahoo_corr_matrix_252d.csv'}")


if __name__ == "__main__":
    main()
