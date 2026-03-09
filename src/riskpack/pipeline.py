from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from riskpack.ai.narrative import generate_narrative
from riskpack.config import credentials, load_config, load_env_file
from riskpack.ingestion.sources import FetchContext, PublicDataFetcher
from riskpack.metrics.engine import compute_all_metrics
from riskpack.reporting.brief import build_markdown_brief
from riskpack.reporting.charts import generate_charts
from riskpack.reporting.pdf_report import render_pdf_report
from riskpack.utils.io import ensure_output_tree, write_csv
from riskpack.utils.time_utils import date_range, parse_as_of


@dataclass
class RunArtifacts:
    as_of: str
    output_root: Path
    cleaned_dataset_csv: Path
    daily_metrics_csv: Path
    geo_breakdown_csv: Path
    oil_cross_csv: Path
    macro_panel_csv: Path
    power_cost_panel_csv: Path
    kalshi_wti_csv: Path
    curve_snapshot_csv: Path
    curve_trader_signals_csv: Path
    quant_oil_signals_csv: Path
    oil_money_panel_csv: Path
    oil_money_latest_csv: Path
    walk_forward_grid_csv: Path
    walk_forward_unseen_csv: Path
    walk_forward_summary_csv: Path
    yahoo_prices_csv: Path
    yahoo_returns_csv: Path
    yahoo_corr_long_csv: Path
    yahoo_corr_regime_csv: Path
    yahoo_corr_matrix_csv: Path
    source_status_csv: Path
    chart_paths: dict[str, Path]
    brief_markdown: Path
    report_pdf: Path
    llm_log: Path


def run_daily(config_path: str | Path, as_of: str | None = None) -> RunArtifacts:
    cfg = load_config(config_path)

    env_path = Path(config_path).resolve().parent.parent / ".env"
    load_env_file(env_path)
    creds = credentials()

    as_of_date = parse_as_of(as_of)
    start_date, _ = date_range(as_of_date, int(cfg.run.get("history_days", 365)))

    outputs = ensure_output_tree(Path(cfg.run.get("output_dir", "output")))

    fetcher = PublicDataFetcher()
    data = fetcher.load_all(
        FetchContext(
            as_of=as_of_date,
            start_date=start_date,
            config=cfg,
            credentials=creds,
        )
    )

    metrics = compute_all_metrics(data, cfg)

    cleaned_path = outputs["data"] / "cleaned_dataset.csv"
    daily_path = outputs["data"] / "daily_metrics.csv"
    geo_path = outputs["data"] / "geo_breakdown.csv"
    oil_cross_path = outputs["data"] / "oil_cross_section.csv"
    macro_path = outputs["data"] / "macro_panel.csv"
    power_cost_panel_path = outputs["data"] / "power_cost_panel.csv"
    kalshi_wti_path = outputs["data"] / "kalshi_wti_snapshot.csv"
    curve_path = outputs["data"] / "curve_snapshot.csv"
    curve_trader_path = outputs["data"] / "curve_trader_signals.csv"
    quant_oil_path = outputs["data"] / "quant_oil_signals.csv"
    oil_money_panel_path = outputs["data"] / "oil_money_panel.csv"
    oil_money_latest_path = outputs["data"] / "oil_money_latest.csv"
    walk_forward_grid_path = outputs["data"] / "walk_forward_grid.csv"
    walk_forward_unseen_path = outputs["data"] / "walk_forward_unseen.csv"
    walk_forward_summary_path = outputs["data"] / "walk_forward_summary.csv"
    yahoo_prices_path = outputs["data"] / "yahoo_commodities_prices.csv"
    yahoo_returns_path = outputs["data"] / "yahoo_commodities_returns.csv"
    yahoo_corr_long_path = outputs["data"] / "yahoo_rolling_corr_long.csv"
    yahoo_corr_regime_path = outputs["data"] / "yahoo_corr_regime_table.csv"
    yahoo_corr_matrix_path = outputs["data"] / "yahoo_corr_matrix_252d.csv"
    source_status_path = outputs["data"] / "source_status.csv"

    write_csv(cleaned_path, metrics.cleaned_dataset)
    write_csv(daily_path, metrics.daily_metrics)
    write_csv(geo_path, metrics.geo_breakdown)
    write_csv(oil_cross_path, metrics.oil_cross_section)
    write_csv(macro_path, metrics.macro_panel)
    write_csv(power_cost_panel_path, metrics.power_cost_panel)
    write_csv(kalshi_wti_path, metrics.kalshi_wti_snapshot)
    write_csv(curve_path, metrics.curve_snapshot)
    write_csv(curve_trader_path, metrics.curve_trader_signals)
    write_csv(quant_oil_path, metrics.quant_oil_signals)
    write_csv(oil_money_panel_path, metrics.oil_money_panel)
    write_csv(oil_money_latest_path, metrics.oil_money_latest)
    write_csv(walk_forward_grid_path, metrics.walk_forward_grid)
    write_csv(walk_forward_unseen_path, metrics.walk_forward_unseen)
    write_csv(walk_forward_summary_path, metrics.walk_forward_summary)
    write_csv(yahoo_prices_path, metrics.yahoo_commodity_prices.reset_index().rename(columns={"index": "date"}))
    write_csv(yahoo_returns_path, metrics.yahoo_commodity_returns.reset_index().rename(columns={"index": "date"}))
    write_csv(yahoo_corr_long_path, metrics.yahoo_corr_long)
    write_csv(yahoo_corr_regime_path, metrics.yahoo_corr_regime)
    write_csv(yahoo_corr_matrix_path, metrics.yahoo_corr_matrix.reset_index().rename(columns={"index": "commodity"}))
    source_status = (
        metrics.cleaned_dataset[["dataset", "data_source_mode"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["dataset", "data_source_mode"])
    )
    write_csv(source_status_path, source_status)

    as_of_str = as_of_date.isoformat()
    chart_paths = generate_charts(data, metrics, outputs["charts"], as_of_str)

    llm_log = outputs["logs"] / "llm_prompts.jsonl"
    narrative = generate_narrative(
        as_of=as_of_str,
        metrics=metrics.daily_metrics,
        curve_score=metrics.curve_risk_score,
        llm_config=cfg.llm,
        credentials=creds,
        log_path=llm_log,
    )

    brief_markdown = build_markdown_brief(
        as_of=as_of_str,
        owner_name=cfg.project.get("owner_name", "Analyst"),
        owner_email=cfg.project.get("owner_email", "analyst@example.com"),
        narrative=narrative.content,
        metrics=metrics.daily_metrics,
        curve_score=metrics.curve_risk_score,
        curve_trader_signals=metrics.curve_trader_signals,
        quant_oil_signals=metrics.quant_oil_signals,
        oil_money_latest=metrics.oil_money_latest,
        walk_forward_summary=metrics.walk_forward_summary,
        kalshi_wti_snapshot=metrics.kalshi_wti_snapshot,
        yahoo_corr_regime=metrics.yahoo_corr_regime,
        yahoo_corr_matrix=metrics.yahoo_corr_matrix,
        source_status=source_status,
        chart_paths=chart_paths,
        out_path=outputs["briefs"] / "daily_brief.md",
    )

    report_pdf = render_pdf_report(
        out_path=outputs["pdf"] / "europe_cross_commodity_risk_pack.pdf",
        as_of=as_of_str,
        owner_name=cfg.project.get("owner_name", "Analyst"),
        owner_email=cfg.project.get("owner_email", "analyst@example.com"),
        narrative=narrative.content,
        metrics=metrics.daily_metrics,
        curve_trader_signals=metrics.curve_trader_signals,
        quant_oil_signals=metrics.quant_oil_signals,
        oil_money_latest=metrics.oil_money_latest,
        walk_forward_summary=metrics.walk_forward_summary,
        power_cost_panel=metrics.power_cost_panel,
        kalshi_wti_snapshot=metrics.kalshi_wti_snapshot,
        yahoo_corr_regime=metrics.yahoo_corr_regime,
        yahoo_corr_matrix=metrics.yahoo_corr_matrix,
        source_status=source_status,
        chart_paths=chart_paths,
    )

    return RunArtifacts(
        as_of=as_of_str,
        output_root=outputs["root"],
        cleaned_dataset_csv=cleaned_path,
        daily_metrics_csv=daily_path,
        geo_breakdown_csv=geo_path,
        oil_cross_csv=oil_cross_path,
        macro_panel_csv=macro_path,
        power_cost_panel_csv=power_cost_panel_path,
        kalshi_wti_csv=kalshi_wti_path,
        curve_snapshot_csv=curve_path,
        curve_trader_signals_csv=curve_trader_path,
        quant_oil_signals_csv=quant_oil_path,
        oil_money_panel_csv=oil_money_panel_path,
        oil_money_latest_csv=oil_money_latest_path,
        walk_forward_grid_csv=walk_forward_grid_path,
        walk_forward_unseen_csv=walk_forward_unseen_path,
        walk_forward_summary_csv=walk_forward_summary_path,
        yahoo_prices_csv=yahoo_prices_path,
        yahoo_returns_csv=yahoo_returns_path,
        yahoo_corr_long_csv=yahoo_corr_long_path,
        yahoo_corr_regime_csv=yahoo_corr_regime_path,
        yahoo_corr_matrix_csv=yahoo_corr_matrix_path,
        source_status_csv=source_status_path,
        chart_paths=chart_paths,
        brief_markdown=brief_markdown,
        report_pdf=report_pdf,
        llm_log=llm_log,
    )
