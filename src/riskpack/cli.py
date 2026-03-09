from __future__ import annotations

import argparse

from riskpack.pipeline import run_daily


def main() -> None:
    parser = argparse.ArgumentParser(description="Run European Cross-Commodity Risk Pack")
    parser.add_argument("--config", default="config/default_config.json", help="Path to config file")
    parser.add_argument("--as-of", default=None, help="As-of date in YYYY-MM-DD")
    args = parser.parse_args()

    artifacts = run_daily(config_path=args.config, as_of=args.as_of)

    print(f"As of: {artifacts.as_of}")
    print(f"Cleaned dataset: {artifacts.cleaned_dataset_csv}")
    print(f"Daily metrics: {artifacts.daily_metrics_csv}")
    print(f"Geo breakdown: {artifacts.geo_breakdown_csv}")
    print(f"Oil cross-section: {artifacts.oil_cross_csv}")
    print(f"Macro panel: {artifacts.macro_panel_csv}")
    print(f"Power cost panel: {artifacts.power_cost_panel_csv}")
    print(f"Kalshi WTI snapshot: {artifacts.kalshi_wti_csv}")
    print(f"Curve snapshot: {artifacts.curve_snapshot_csv}")
    print(f"Curve trader signals: {artifacts.curve_trader_signals_csv}")
    print(f"Quant oil signals: {artifacts.quant_oil_signals_csv}")
    print(f"Oil-money panel: {artifacts.oil_money_panel_csv}")
    print(f"Oil-money latest: {artifacts.oil_money_latest_csv}")
    print(f"Walk-forward grid: {artifacts.walk_forward_grid_csv}")
    print(f"Walk-forward unseen: {artifacts.walk_forward_unseen_csv}")
    print(f"Walk-forward summary: {artifacts.walk_forward_summary_csv}")
    print(f"Yahoo commodity prices: {artifacts.yahoo_prices_csv}")
    print(f"Yahoo commodity returns: {artifacts.yahoo_returns_csv}")
    print(f"Yahoo rolling corr long: {artifacts.yahoo_corr_long_csv}")
    print(f"Yahoo corr regime table: {artifacts.yahoo_corr_regime_csv}")
    print(f"Yahoo corr matrix (252d): {artifacts.yahoo_corr_matrix_csv}")
    print(f"Source status: {artifacts.source_status_csv}")
    print(f"Brief markdown: {artifacts.brief_markdown}")
    print(f"PDF report: {artifacts.report_pdf}")
    print(f"LLM log: {artifacts.llm_log}")
    for key, path in artifacts.chart_paths.items():
        print(f"Chart[{key}]: {path}")


if __name__ == "__main__":
    main()
