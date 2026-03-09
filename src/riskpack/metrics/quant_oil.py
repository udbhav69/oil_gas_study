from __future__ import annotations

import numpy as np
import pandas as pd


def build_quant_oil_signals(futures: pd.DataFrame, fred_market: pd.DataFrame) -> pd.DataFrame:
    f = futures.copy()
    f["date"] = pd.to_datetime(f["date"])

    crude = f[f["asset"] == "crude_oil"].copy()
    if crude.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "front_price",
                "carry_ratio",
                "imp_vol",
                "real_vol",
                "mom_signal",
                "carry_signal",
                "vrp_signal",
                "raw_score",
                "z_score",
                "position_size",
                "final_instruction",
                "regime",
            ]
        )

    pivot = crude.pivot_table(index="date", columns="tenor", values="settle", aggfunc="mean").sort_index()
    pivot = pivot.rename(columns={1: "front_price", 6: "far_price"})
    if "front_price" not in pivot.columns:
        return pd.DataFrame()
    if "far_price" not in pivot.columns:
        pivot["far_price"] = pivot["front_price"].rolling(20, min_periods=1).mean()

    market = fred_market.copy()
    market["date"] = pd.to_datetime(market["date"])
    ovx = market[market["series"] == "OVX"][["date", "value"]].rename(columns={"value": "imp_vol"}).sort_values("date")

    df = pivot.reset_index()[["date", "front_price", "far_price"]].sort_values("date")
    if not ovx.empty:
        df = pd.merge_asof(df, ovx, on="date", direction="backward", tolerance=pd.Timedelta(days=5))
    else:
        df["imp_vol"] = np.nan

    df["ma_20"] = df["front_price"].rolling(20, min_periods=5).mean()
    df["mom_signal"] = np.sign(df["front_price"] - df["ma_20"]).replace(0, 1)

    df["carry_ratio"] = df["front_price"] / df["far_price"].replace(0, np.nan)
    df["carry_ma"] = df["carry_ratio"].rolling(20, min_periods=5).mean()
    df["carry_signal"] = np.sign(df["carry_ratio"] - df["carry_ma"]).replace(0, 1)

    df["ret"] = df["front_price"].pct_change()
    df["real_vol"] = df["ret"].rolling(20, min_periods=5).std(ddof=0) * np.sqrt(252) * 100

    # Fallback implied vol proxy when OVX is unavailable.
    df["imp_vol"] = pd.to_numeric(df["imp_vol"], errors="coerce")
    df["imp_vol"] = df["imp_vol"].fillna(df["real_vol"] + 4.0)

    df["vrp_raw"] = df["imp_vol"] - df["real_vol"]
    df["vrp_signal"] = np.where(df["vrp_raw"] > 0, 1, -1)

    df["raw_score"] = (0.4 * df["mom_signal"]) + (0.4 * df["carry_signal"]) + (0.2 * df["vrp_signal"])

    rolling_mean = df["raw_score"].rolling(60, min_periods=20).mean()
    rolling_std = df["raw_score"].rolling(60, min_periods=20).std(ddof=0).replace(0, np.nan)
    df["z_score"] = ((df["raw_score"] - rolling_mean) / rolling_std).fillna(0.0)

    z = df["z_score"]
    df["position_size"] = z * np.exp(0.5 * (1 - z.pow(2)))
    df["final_instruction"] = df["position_size"].clip(-1, 1)

    def _regime(x: float) -> str:
        if x >= 0.2:
            return "BULLISH"
        if x <= -0.2:
            return "BEARISH"
        return "NEUTRAL"

    df["regime"] = df["final_instruction"].apply(_regime)

    keep = [
        "date",
        "front_price",
        "carry_ratio",
        "imp_vol",
        "real_vol",
        "mom_signal",
        "carry_signal",
        "vrp_signal",
        "raw_score",
        "z_score",
        "position_size",
        "final_instruction",
        "regime",
    ]
    out = df[keep].copy()
    numeric_cols = [c for c in keep if c not in {"date", "regime"}]
    out[numeric_cols] = out[numeric_cols].apply(pd.to_numeric, errors="coerce").round(5)
    return out
