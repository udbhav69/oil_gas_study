from __future__ import annotations

import numpy as np
import pandas as pd


def _fit_linear(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    # y = alpha + beta * x
    x_design = np.column_stack([np.ones(len(x)), x])
    beta_hat, *_ = np.linalg.lstsq(x_design, y, rcond=None)
    alpha = float(beta_hat[0])
    beta = float(beta_hat[1])
    y_hat = alpha + beta * x
    resid = y - y_hat
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (sse / sst) if sst > 0 else 0.0
    return alpha, beta, r2


def build_oil_money_signals(
    fx: pd.DataFrame,
    fred_market: pd.DataFrame,
    window: int = 50,
    min_r2: float = 0.2,
    sigma_trigger: float = 2.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fx_df = fx.copy()
    fx_df["date"] = pd.to_datetime(fx_df["date"])
    fx_pivot = fx_df.pivot_table(index="date", columns="country", values="usd_to_ccy", aggfunc="mean").sort_index()

    market = fred_market.copy()
    market["date"] = pd.to_datetime(market["date"])
    wti = market[market["series"] == "WTI_SPOT"][["date", "value"]].rename(columns={"value": "wti"}).sort_values("date")
    wti = wti.set_index("date")

    common_dates = fx_pivot.index.intersection(wti.index)
    if common_dates.empty:
        empty_panel = pd.DataFrame(
            columns=["date", "country", "oil_beta", "r2", "residual_z", "signal", "valid_model"]
        )
        empty_latest = pd.DataFrame(columns=["country", "oil_beta", "r2", "residual_z", "signal", "valid_model"])
        return empty_panel, empty_latest

    fx_pivot = fx_pivot.loc[common_dates]
    wti = wti.loc[common_dates]
    log_wti = np.log(pd.to_numeric(wti["wti"], errors="coerce").replace(0, np.nan)).ffill().bfill()

    rows: list[dict[str, object]] = []
    for country in sorted(fx_pivot.columns):
        if country == "US":
            continue

        series = pd.to_numeric(fx_pivot[country], errors="coerce").replace(0, np.nan)
        y = np.log(series).ffill().bfill()
        if y.isna().all():
            continue

        data = pd.DataFrame({"y": y, "x": log_wti}, index=common_dates).dropna()
        if len(data) < window:
            continue

        dates = data.index.to_list()
        y_vals = data["y"].to_numpy(dtype=float)
        x_vals = data["x"].to_numpy(dtype=float)

        for i in range(window - 1, len(data)):
            y_win = y_vals[i - window + 1 : i + 1]
            x_win = x_vals[i - window + 1 : i + 1]
            alpha, beta, r2 = _fit_linear(y_win, x_win)

            fitted_window = alpha + beta * x_win
            residual_window = y_win - fitted_window
            resid_std = float(np.std(residual_window, ddof=0))

            y_t = y_vals[i]
            x_t = x_vals[i]
            residual_t = y_t - (alpha + beta * x_t)
            residual_z = float(residual_t / resid_std) if resid_std > 1e-9 else 0.0

            valid_model = bool(r2 >= min_r2)
            if valid_model and residual_z >= sigma_trigger:
                signal = "MOMENTUM_UP"
            elif valid_model and residual_z <= -sigma_trigger:
                signal = "MOMENTUM_DOWN"
            else:
                signal = "HOLD"

            rows.append(
                {
                    "date": dates[i],
                    "country": country,
                    "oil_beta": beta,
                    "r2": r2,
                    "residual_z": residual_z,
                    "signal": signal,
                    "valid_model": valid_model,
                }
            )

    panel = pd.DataFrame(rows)
    if panel.empty:
        empty_latest = pd.DataFrame(columns=["country", "oil_beta", "r2", "residual_z", "signal", "valid_model"])
        return panel, empty_latest

    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["country", "date"])

    latest = panel.groupby("country", as_index=False).tail(1)
    latest = latest[["country", "oil_beta", "r2", "residual_z", "signal", "valid_model"]]
    latest = latest.sort_values("r2", ascending=False).reset_index(drop=True)

    numeric_cols = ["oil_beta", "r2", "residual_z"]
    panel[numeric_cols] = panel[numeric_cols].round(5)
    latest[numeric_cols] = latest[numeric_cols].round(5)

    return panel, latest
