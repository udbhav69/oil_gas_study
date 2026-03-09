from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from riskpack.config import Config
from riskpack.metrics.curve_trader import build_curve_trader_signals
from riskpack.metrics.oil_money import build_oil_money_signals
from riskpack.metrics.quant_oil import build_quant_oil_signals
from riskpack.metrics.walk_forward import run_walk_forward_ema
from riskpack.metrics.yahoo_corr import compute_yahoo_commodity_correlations


@dataclass
class MetricResults:
    cleaned_dataset: pd.DataFrame
    daily_metrics: pd.DataFrame
    geo_breakdown: pd.DataFrame
    oil_cross_section: pd.DataFrame
    macro_panel: pd.DataFrame
    power_cost_panel: pd.DataFrame
    kalshi_wti_snapshot: pd.DataFrame
    curve_snapshot: pd.DataFrame
    curve_trader_signals: pd.DataFrame
    quant_oil_signals: pd.DataFrame
    oil_money_panel: pd.DataFrame
    oil_money_latest: pd.DataFrame
    walk_forward_grid: pd.DataFrame
    walk_forward_unseen: pd.DataFrame
    walk_forward_summary: pd.DataFrame
    yahoo_commodity_prices: pd.DataFrame
    yahoo_commodity_returns: pd.DataFrame
    yahoo_corr_long: pd.DataFrame
    yahoo_corr_regime: pd.DataFrame
    yahoo_corr_matrix: pd.DataFrame
    curve_risk_score: float


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return float(value)
    except Exception:
        return default


def _zscore_last(series: pd.Series, min_periods: int = 20) -> float:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if len(valid) < min_periods:
        return 0.0
    std = valid.std(ddof=0)
    if std == 0:
        return 0.0
    return float((valid.iloc[-1] - valid.mean()) / std)


def _asof_latest(frame: pd.DataFrame, value_col: str) -> float:
    ordered = frame.sort_values("date")
    return _safe_float(ordered[value_col].iloc[-1])


def _calc_gas_metrics(gas_storage: pd.DataFrame, gas_flows: pd.DataFrame) -> dict[str, float]:
    s = gas_storage.sort_values("date")
    f = gas_flows.sort_values("date")

    storage_gap_pp = _safe_float(s["storage_pct"].iloc[-1] - s["five_year_avg_pct"].iloc[-1])

    combined_flow = f["lng_sendout_twh"] + f["pipeline_import_twh"]
    baseline = f["seasonal_baseline_twh"].replace(0, np.nan)
    flow_anomaly_pct = _safe_float(((combined_flow.iloc[-1] - baseline.iloc[-1]) / baseline.iloc[-1]) * 100.0)

    tightness_score = np.clip((-storage_gap_pp * 1.3) + (-flow_anomaly_pct * 0.2), -15, 15)

    return {
        "storage_gap_pp": storage_gap_pp,
        "flow_anomaly_pct": flow_anomaly_pct,
        "gas_tightness_score": float(tightness_score),
    }


def _calc_power_metrics(power: pd.DataFrame) -> dict[str, float]:
    p = power.copy()
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values(["date", "zone"])
    p["residual_load"] = p["load_gw"] - p["wind_gw"] - p["solar_gw"]

    residual_daily = p.groupby("date", as_index=False).agg({"residual_load": "mean"})
    residual_stress_z = _zscore_last(residual_daily["residual_load"])

    latest_date = p["date"].max()
    latest_slice = p[p["date"] == latest_date]
    power_dispersion = _safe_float(latest_slice["da_price_eur_mwh"].std(ddof=0))

    da_level_daily = p.groupby("date", as_index=False).agg({"da_price_eur_mwh": "mean"})
    da_price_z = _zscore_last(da_level_daily["da_price_eur_mwh"])

    return {
        "residual_load_stress_z": residual_stress_z,
        "power_dispersion_eur_mwh": power_dispersion,
        "da_price_level_z": da_price_z,
    }


def _calc_carbon_metrics(carbon: pd.DataFrame) -> dict[str, float]:
    c = carbon.sort_values("date")
    auction_pressure_z = _zscore_last(c["auction_volume_kt"])

    if len(c) >= 21 and c["clearing_price_eur_t"].iloc[-21] != 0:
        momentum_20d = ((c["clearing_price_eur_t"].iloc[-1] / c["clearing_price_eur_t"].iloc[-21]) - 1.0) * 100.0
    else:
        momentum_20d = 0.0

    policy_signal = _safe_float(c["policy_signal_score"].iloc[-1])
    carbon_pressure = np.clip((momentum_20d * 0.08) + (auction_pressure_z * 2.5) + policy_signal, -15, 15)

    return {
        "carbon_auction_pressure_z": float(auction_pressure_z),
        "carbon_momentum_20d_pct": float(momentum_20d),
        "carbon_policy_signal": float(policy_signal),
        "carbon_pressure_score": float(carbon_pressure),
    }


def _calc_oil_metrics(oil_products: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    o = oil_products.copy()
    o["date"] = pd.to_datetime(o["date"])
    o = o.sort_values(["commodity", "date"])
    o["ret_5d"] = o.groupby("commodity")["price_usd"].pct_change(5) * 100.0

    latest_date = o["date"].max()
    latest = o[o["date"] == latest_date].copy()
    latest["ret_5d"] = latest["ret_5d"].fillna(0.0)

    latest["zscore"] = (latest["ret_5d"] - latest["ret_5d"].mean()) / (latest["ret_5d"].std(ddof=0) or 1.0)

    crude_row = latest[latest["commodity"].isin(["Brent", "WTI"])]
    crude_avg = crude_row["price_usd"].mean() if not crude_row.empty else latest["price_usd"].mean()

    latest["crack_spread_usd"] = latest["price_usd"] - crude_avg
    oil_chain_strength = _safe_float(latest["zscore"].mean())

    cross = latest[["commodity", "price_usd", "ret_5d", "zscore", "crack_spread_usd"]].sort_values("ret_5d", ascending=False)

    return {
        "oil_chain_strength_z": oil_chain_strength,
    }, cross


def _calc_fx_macro_metrics(fx: pd.DataFrame, macro: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    fx_df = fx.copy()
    fx_df["date"] = pd.to_datetime(fx_df["date"])
    fx_df = fx_df.sort_values(["country", "date"])
    fx_df["fx_ret_5d"] = fx_df.groupby("country")["usd_to_ccy"].pct_change(5) * 100.0

    latest_date = fx_df["date"].max()
    fx_latest = fx_df[fx_df["date"] == latest_date][["country", "currency", "usd_to_ccy", "fx_ret_5d"]].copy()
    fx_latest["fx_ret_5d"] = fx_latest["fx_ret_5d"].fillna(0.0)

    macro_df = macro.copy()
    merged = macro_df.merge(fx_latest, on="country", how="left")
    merged["deficit_abs_pct_gdp"] = merged["deficit_pct_gdp"].abs()

    def _norm(col: str) -> pd.Series:
        series = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
        denom = series.std(ddof=0)
        if denom == 0:
            return pd.Series(np.zeros(len(series)), index=series.index)
        return (series - series.mean()) / denom

    merged["fx_stress_z"] = _norm("fx_ret_5d")
    merged["money_supply_z"] = _norm("money_supply_lcu")
    merged["deficit_stress_z"] = _norm("deficit_abs_pct_gdp")
    merged["macro_fx_score"] = (0.4 * merged["fx_stress_z"]) + (0.3 * merged["deficit_stress_z"]) + (0.3 * merged["money_supply_z"])

    fx_macro_stress = _safe_float(merged["macro_fx_score"].mean())
    return {"fx_macro_stress_z": fx_macro_stress}, merged.sort_values("macro_fx_score", ascending=False)


def _calc_weather_metrics(weather: pd.DataFrame) -> dict[str, float]:
    w = weather.copy()
    if w.empty:
        return {"weather_stress_z": 0.0}
    w["date"] = pd.to_datetime(w["date"])
    w = w.sort_values("date")
    col = "weather_stress_index" if "weather_stress_index" in w.columns else "hdd_index"
    return {"weather_stress_z": _zscore_last(w[col])}


def _calc_power_cost_metrics(power: pd.DataFrame, carbon: pd.DataFrame, yahoo_markets: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    p = power.copy()
    p["date"] = pd.to_datetime(p["date"])
    power_daily = p.groupby("date", as_index=False).agg(power_da_eur_mwh=("da_price_eur_mwh", "mean")).sort_values("date")

    c = carbon.copy()
    c["date"] = pd.to_datetime(c["date"])
    c = c[["date", "clearing_price_eur_t"]].dropna().sort_values("date")

    y = yahoo_markets.copy()
    y["date"] = pd.to_datetime(y["date"])
    if "ttf_front_eur_mwh" not in y.columns:
        y["ttf_front_eur_mwh"] = np.nan
    y = y[["date", "ttf_front_eur_mwh"]].dropna().sort_values("date")

    panel = pd.merge_asof(power_daily, c, on="date", direction="backward", tolerance=pd.Timedelta(days=10))
    panel = pd.merge_asof(panel.sort_values("date"), y.sort_values("date"), on="date", direction="backward", tolerance=pd.Timedelta(days=10))
    panel["clearing_price_eur_t"] = pd.to_numeric(panel["clearing_price_eur_t"], errors="coerce").ffill().bfill()
    panel["ttf_front_eur_mwh"] = pd.to_numeric(panel["ttf_front_eur_mwh"], errors="coerce").ffill().bfill()
    panel = panel.dropna(subset=["power_da_eur_mwh", "clearing_price_eur_t", "ttf_front_eur_mwh"]).copy()

    if panel.empty:
        empty = pd.DataFrame(
            columns=[
                "date",
                "power_da_eur_mwh",
                "clearing_price_eur_t",
                "ttf_front_eur_mwh",
                "implied_ccgt_cost_eur_mwh",
                "clean_spark_margin_eur_mwh",
            ]
        )
        return {
            "implied_ccgt_cost_eur_mwh": 0.0,
            "clean_spark_margin_eur_mwh": 0.0,
            "implied_ccgt_cost_z": 0.0,
            "clean_spark_margin_z": 0.0,
        }, empty

    efficiency = 0.50
    emission_factor_tco2_per_mwh_th = 0.202
    variable_om = 3.0

    panel["implied_ccgt_cost_eur_mwh"] = (
        (panel["ttf_front_eur_mwh"] / efficiency)
        + ((panel["clearing_price_eur_t"] * emission_factor_tco2_per_mwh_th) / efficiency)
        + variable_om
    )
    panel["clean_spark_margin_eur_mwh"] = panel["power_da_eur_mwh"] - panel["implied_ccgt_cost_eur_mwh"]

    latest = panel.sort_values("date").iloc[-1]
    return {
        "implied_ccgt_cost_eur_mwh": _safe_float(latest["implied_ccgt_cost_eur_mwh"]),
        "clean_spark_margin_eur_mwh": _safe_float(latest["clean_spark_margin_eur_mwh"]),
        "implied_ccgt_cost_z": _zscore_last(panel["implied_ccgt_cost_eur_mwh"]),
        "clean_spark_margin_z": _zscore_last(panel["clean_spark_margin_eur_mwh"]),
    }, panel


def _calc_kalshi_wti_metrics(kalshi_wti: pd.DataFrame) -> tuple[dict[str, float | str], pd.DataFrame]:
    k = kalshi_wti.copy()
    if k.empty:
        empty = pd.DataFrame(
            columns=[
                "date",
                "series_ticker",
                "event_ticker",
                "ticker",
                "title",
                "yes_bid",
                "yes_ask",
                "mid_odds",
                "dod_mid_change_pp",
                "spread_cents",
                "dod_spread_change_cents",
                "volume_24h",
            ]
        )
        return {
            "kalshi_top_market": "",
            "kalshi_mid_odds": 0.0,
            "kalshi_mid_change_pp": 0.0,
            "kalshi_spread_cents": 0.0,
            "kalshi_spread_change_cents": 0.0,
            "kalshi_last_change_pp": 0.0,
        }, empty

    sort_cols = [c for c in ["volume_24h", "liquidity"] if c in k.columns]
    ranked = k.copy()
    if sort_cols:
        ranked = ranked.sort_values(sort_cols, ascending=False)

    display_pool = ranked.copy()
    if "mid_odds" in display_pool.columns:
        atm = display_pool[(display_pool["mid_odds"] >= 15) & (display_pool["mid_odds"] <= 85)]
        if not atm.empty:
            display_pool = atm

    top = display_pool.iloc[0]
    metrics = {
        "kalshi_top_market": str(top.get("title", "")),
        "kalshi_mid_odds": _safe_float(top.get("mid_odds", 0.0)),
        "kalshi_mid_change_pp": _safe_float(top.get("dod_mid_change_pp", 0.0)),
        "kalshi_spread_cents": _safe_float(top.get("spread_cents", 0.0)),
        "kalshi_spread_change_cents": _safe_float(top.get("dod_spread_change_cents", 0.0)),
        "kalshi_last_change_pp": _safe_float(top.get("dod_last_change_pp", 0.0)),
    }
    return metrics, ranked


def _calc_geo_breakdown(power: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    p = power.copy()
    p["date"] = pd.to_datetime(p["date"])
    p["residual_load"] = p["load_gw"] - p["wind_gw"] - p["solar_gw"]

    latest_date = p["date"].max()
    latest = p[p["date"] == latest_date].copy()

    cluster_map: dict[str, str] = {}
    for cluster, zones in cfg.europe["zone_clusters"].items():
        for zone in zones:
            cluster_map[zone] = cluster
    latest["cluster"] = latest["zone"].map(cluster_map).fillna("OTHER")

    geo = (
        latest.groupby(["cluster", "zone"], as_index=False)
        .agg(
            da_price_eur_mwh=("da_price_eur_mwh", "mean"),
            residual_load=("residual_load", "mean"),
            load_gw=("load_gw", "mean"),
        )
        .sort_values(["cluster", "da_price_eur_mwh"], ascending=[True, False])
    )
    return geo


def _calc_curve_snapshot(futures: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    f = futures.copy()
    f["date"] = pd.to_datetime(f["date"])
    latest = f[f["date"] == f["date"].max()].copy()

    if latest.empty:
        return pd.DataFrame(columns=["asset", "tenor", "settle", "slope_1_6", "curvature"]), 50.0

    snapshots = []
    asset_scores = []

    for asset, subset in latest.groupby("asset"):
        subset = subset.sort_values("tenor")
        t1 = _safe_float(subset[subset["tenor"] == 1]["settle"].head(1).squeeze(), default=np.nan)
        t6 = _safe_float(subset[subset["tenor"] == 6]["settle"].head(1).squeeze(), default=np.nan)
        t3 = _safe_float(subset[subset["tenor"] == 3]["settle"].head(1).squeeze(), default=np.nan)

        slope = _safe_float(t6 - t1)
        curvature = _safe_float((t3 - t1) - 0.5 * slope)

        score = np.clip(50 + (-slope * 4), 0, 100)
        asset_scores.append(score)

        for _, row in subset.iterrows():
            snapshots.append(
                {
                    "asset": asset,
                    "tenor": int(row["tenor"]),
                    "settle": float(row["settle"]),
                    "slope_1_6": float(slope),
                    "curvature": float(curvature),
                }
            )

    curve_score = float(np.mean(asset_scores) if asset_scores else 50.0)
    return pd.DataFrame(snapshots), curve_score


def _build_cleaned_dataset(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    blocks: list[pd.DataFrame] = []
    for name, frame in data.items():
        tmp = frame.copy()
        tmp["dataset"] = name
        blocks.append(tmp)
    return pd.concat(blocks, ignore_index=True, sort=False)


def compute_all_metrics(data: dict[str, pd.DataFrame], cfg: Config) -> MetricResults:
    gas = _calc_gas_metrics(data["gas_storage"], data["gas_flows"])
    power = _calc_power_metrics(data["power"])
    carbon = _calc_carbon_metrics(data["carbon"])
    weather = _calc_weather_metrics(data["weather"])
    power_cost, power_cost_panel = _calc_power_cost_metrics(data["power"], data["carbon"], data["yahoo_markets"])
    _kalshi_wti, kalshi_wti_snapshot = _calc_kalshi_wti_metrics(data["kalshi_wti"])
    oil, oil_cross = _calc_oil_metrics(data["oil_products"])
    fx_macro, macro_panel = _calc_fx_macro_metrics(data["fx"], data["macro"])

    curve_snapshot, curve_risk_score = _calc_curve_snapshot(data["futures"])
    curve_trader_signals = build_curve_trader_signals(
        futures=data["futures"],
        eia_inventory=data["eia_inventory"],
        fred_market=data["fred_market"],
    )
    quant_oil_signals = build_quant_oil_signals(
        futures=data["futures"],
        fred_market=data["fred_market"],
    )
    oil_money_panel, oil_money_latest = build_oil_money_signals(
        fx=data["fx"],
        fred_market=data["fred_market"],
    )
    walk_forward_grid, walk_forward_unseen, walk_forward_summary = run_walk_forward_ema(
        futures=data["futures"],
    )
    yahoo_prices, yahoo_returns, yahoo_corr_long, yahoo_corr_regime, yahoo_corr_matrix = compute_yahoo_commodity_correlations(
        period="10y",
        interval="1d",
        windows=(60, 120, 252),
    )

    weights = cfg.metrics["composite_weights"]
    composite = (
        weights.get("gas_tightness", 0.28) * gas["gas_tightness_score"]
        + weights.get("carbon_pressure", 0.24) * carbon["carbon_pressure_score"]
        + weights.get("power_stress", 0.24) * (power["da_price_level_z"] * 4 + power["residual_load_stress_z"] * 3)
        + weights.get("weather_shock", 0.10) * (weather["weather_stress_z"] * 3)
        + weights.get("oil_pass_through", 0.10) * (oil["oil_chain_strength_z"] * 4)
        + weights.get("fx_macro", 0.10) * (fx_macro["fx_macro_stress_z"] * 5)
        + weights.get("spark_margin", 0.14) * ((power_cost["implied_ccgt_cost_z"] * 3) - (power_cost["clean_spark_margin_z"] * 3))
    )
    composite = float(np.clip(50 + composite, 0, 100))

    monitor_rows = [
        {
            "metric_id": "M1",
            "metric": "EU Storage Gap vs 5Y",
            "pillar": "Supply",
            "value": gas["storage_gap_pp"],
            "unit": "pp",
            "risk_sign": "Negative values indicate tighter gas balance",
        },
        {
            "metric_id": "M2",
            "metric": "LNG+Pipeline Flow Anomaly",
            "pillar": "Supply",
            "value": gas["flow_anomaly_pct"],
            "unit": "% vs seasonal baseline",
            "risk_sign": "Negative anomaly increases gas tightness risk",
        },
        {
            "metric_id": "M3",
            "metric": "Residual Load Stress",
            "pillar": "Demand",
            "value": power["residual_load_stress_z"],
            "unit": "z-score",
            "risk_sign": "Higher z-score supports power prices",
        },
        {
            "metric_id": "M4",
            "metric": "Power Zone Dispersion",
            "pillar": "Demand",
            "value": power["power_dispersion_eur_mwh"],
            "unit": "EUR/MWh",
            "risk_sign": "Higher dispersion implies localized stress and curve volatility",
        },
        {
            "metric_id": "M5",
            "metric": "EUA Auction Supply Pressure",
            "pillar": "Financial",
            "value": carbon["carbon_auction_pressure_z"],
            "unit": "z-score",
            "risk_sign": "Higher positive values imply looser carbon supply",
        },
        {
            "metric_id": "M6",
            "metric": "EUA 20D Momentum",
            "pillar": "Financial",
            "value": carbon["carbon_momentum_20d_pct"],
            "unit": "%",
            "risk_sign": "Higher momentum can lift clean power costs",
        },
        {
            "metric_id": "M7",
            "metric": "Oil Product Cross-Section Strength",
            "pillar": "Financial",
            "value": oil["oil_chain_strength_z"],
            "unit": "z-score",
            "risk_sign": "Positive values show broad oil-chain firmness",
        },
        {
            "metric_id": "M8",
            "metric": "FX + Macro Stress",
            "pillar": "Financial",
            "value": fx_macro["fx_macro_stress_z"],
            "unit": "z-score",
            "risk_sign": "Higher stress can amplify imported commodity risk",
        },
    ]

    metrics = pd.DataFrame(monitor_rows)
    metrics["value"] = metrics["value"].astype(float).round(3)

    geo_breakdown = _calc_geo_breakdown(data["power"], cfg)
    cleaned = _build_cleaned_dataset(data)

    return MetricResults(
        cleaned_dataset=cleaned,
        daily_metrics=metrics,
        geo_breakdown=geo_breakdown,
        oil_cross_section=oil_cross,
        macro_panel=macro_panel,
        power_cost_panel=power_cost_panel,
        kalshi_wti_snapshot=kalshi_wti_snapshot,
        curve_snapshot=curve_snapshot,
        curve_trader_signals=curve_trader_signals,
        quant_oil_signals=quant_oil_signals,
        oil_money_panel=oil_money_panel,
        oil_money_latest=oil_money_latest,
        walk_forward_grid=walk_forward_grid,
        walk_forward_unseen=walk_forward_unseen,
        walk_forward_summary=walk_forward_summary,
        yahoo_commodity_prices=yahoo_prices,
        yahoo_commodity_returns=yahoo_returns,
        yahoo_corr_long=yahoo_corr_long,
        yahoo_corr_regime=yahoo_corr_regime,
        yahoo_corr_matrix=yahoo_corr_matrix,
        curve_risk_score=composite if np.isfinite(curve_risk_score) else composite,
    )
