from __future__ import annotations

import numpy as np
import pandas as pd


def _score_price(front_price: float) -> float:
    # Mirrors the threshold style documented in the reference repo.
    if front_price <= 68:
        return 1.0
    if front_price < 70:
        return 0.5
    return 0.0


def _score_inventory(inventory_z: float, weekly_change: float) -> tuple[float, float]:
    level_score = 1.0 if inventory_z <= -1.0 else (0.5 if inventory_z < 0 else 0.0)
    delta_score = 1.0 if weekly_change <= -5 else (0.5 if weekly_change < 0 else 0.0)
    return level_score, delta_score


def _score_curve_shape(spread_1_6: float) -> float:
    if spread_1_6 <= -1.0:
        return 1.0
    if spread_1_6 < 0.0:
        return 0.5
    return 0.0


def _score_momentum(ret_20d: float) -> float:
    if ret_20d >= 5.0:
        return 1.0
    if ret_20d > 0.0:
        return 0.5
    return 0.0


def build_curve_trader_signals(
    futures: pd.DataFrame,
    eia_inventory: pd.DataFrame,
    fred_market: pd.DataFrame,
) -> pd.DataFrame:
    f = futures.copy()
    f["date"] = pd.to_datetime(f["date"])
    c = f[f["asset"] == "crude_oil"].copy()

    if c.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "front_month",
                "spread_1_6",
                "inventory_z_5y",
                "inventory_delta",
                "wti_ret_20d_pct",
                "price_score",
                "inventory_level_score",
                "inventory_delta_score",
                "curve_shape_score",
                "momentum_score",
                "total_score",
                "signal",
                "strategy",
            ]
        )

    pivot = c.pivot_table(index="date", columns="tenor", values="settle", aggfunc="mean").sort_index()
    pivot = pivot.rename(columns={1: "front_month", 6: "month_6"})
    pivot["front_month"] = pd.to_numeric(pivot.get("front_month"), errors="coerce")
    pivot["month_6"] = pd.to_numeric(pivot.get("month_6"), errors="coerce")
    pivot["spread_1_6"] = pivot["month_6"] - pivot["front_month"]

    inv = eia_inventory.copy()
    inv["date"] = pd.to_datetime(inv["date"])
    inv_daily = inv[["date", "inventory_z_5y", "weekly_change_mbbl"]].dropna()

    series = fred_market.copy()
    series["date"] = pd.to_datetime(series["date"])
    wti = series[series["series"].eq("WTI_SPOT")][["date", "value"]].sort_values("date")
    wti = wti.rename(columns={"value": "wti_spot"})
    wti["wti_ret_20d_pct"] = wti["wti_spot"].pct_change(20) * 100.0

    signals = pivot.reset_index()[["date", "front_month", "spread_1_6"]].dropna(subset=["front_month", "spread_1_6"])
    signals = pd.merge_asof(
        signals.sort_values("date"),
        inv_daily.sort_values("date"),
        on="date",
        direction="backward",
        tolerance=pd.Timedelta(days=14),
    )
    signals = pd.merge_asof(
        signals.sort_values("date"),
        wti[["date", "wti_ret_20d_pct"]].sort_values("date"),
        on="date",
        direction="backward",
        tolerance=pd.Timedelta(days=7),
    )

    signals["inventory_z_5y"] = pd.to_numeric(signals["inventory_z_5y"], errors="coerce").fillna(0.0)
    signals["weekly_change_mbbl"] = pd.to_numeric(signals["weekly_change_mbbl"], errors="coerce").fillna(0.0)
    signals["wti_ret_20d_pct"] = pd.to_numeric(signals["wti_ret_20d_pct"], errors="coerce").fillna(0.0)

    signals["price_score"] = signals["front_month"].apply(_score_price)

    inv_scores = signals.apply(
        lambda row: _score_inventory(float(row["inventory_z_5y"]), float(row["weekly_change_mbbl"])),
        axis=1,
        result_type="expand",
    )
    inv_scores.columns = ["inventory_level_score", "inventory_delta_score"]
    signals = pd.concat([signals, inv_scores], axis=1)

    signals["curve_shape_score"] = signals["spread_1_6"].apply(_score_curve_shape)
    signals["momentum_score"] = signals["wti_ret_20d_pct"].apply(_score_momentum)

    # Weighted blend tuned for prompt curve regime expression.
    signals["total_score"] = (
        0.22 * signals["price_score"]
        + 0.20 * signals["inventory_level_score"]
        + 0.18 * signals["inventory_delta_score"]
        + 0.25 * signals["curve_shape_score"]
        + 0.15 * signals["momentum_score"]
    )

    def _label(score: float) -> tuple[str, str]:
        if score >= 0.70:
            return "BULLISH", "Long front-month crude, short deferred (bull steepener bias)"
        if score <= 0.30:
            return "BEARISH", "Short front-month crude, long deferred (bear flattening/contango bias)"
        return "NEUTRAL", "Hold balanced exposure; wait for inventory or curve-shape confirmation"

    labels = signals["total_score"].apply(_label)
    signals["signal"] = labels.apply(lambda x: x[0])
    signals["strategy"] = labels.apply(lambda x: x[1])

    signals = signals.rename(columns={"weekly_change_mbbl": "inventory_delta"})
    numeric_cols = [
        "front_month",
        "spread_1_6",
        "inventory_z_5y",
        "inventory_delta",
        "wti_ret_20d_pct",
        "price_score",
        "inventory_level_score",
        "inventory_delta_score",
        "curve_shape_score",
        "momentum_score",
        "total_score",
    ]
    for col in numeric_cols:
        signals[col] = pd.to_numeric(signals[col], errors="coerce")

    signals[numeric_cols] = signals[numeric_cols].round(4)
    return signals
