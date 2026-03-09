from __future__ import annotations

from pathlib import Path

import pandas as pd


def _format_metric_table(metrics: pd.DataFrame) -> str:
    rows = ["| ID | Metric | Pillar | Value | Unit | Risk Signal |", "|---|---|---:|---:|---|---|"]
    for _, row in metrics.iterrows():
        rows.append(
            f"| {row['metric_id']} | {row['metric']} | {row['pillar']} | {row['value']:.3f} | {row['unit']} | {row['risk_sign']} |"
        )
    return "\n".join(rows)


def build_markdown_brief(
    as_of: str,
    owner_name: str,
    owner_email: str,
    narrative: dict[str, str],
    metrics: pd.DataFrame,
    curve_score: float,
    curve_trader_signals: pd.DataFrame,
    kalshi_wti_snapshot: pd.DataFrame,
    quant_oil_signals: pd.DataFrame,
    oil_money_latest: pd.DataFrame,
    walk_forward_summary: pd.DataFrame,
    yahoo_corr_regime: pd.DataFrame,
    yahoo_corr_matrix: pd.DataFrame,
    source_status: pd.DataFrame | None,
    chart_paths: dict[str, Path],
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# European Cross-Commodity Risk Pack")
    lines.append("")
    lines.append(f"**Analyst:** {owner_name}")
    lines.append(f"**Email:** {owner_email}")
    lines.append(f"**As of:** {as_of}")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(f"- **Headline:** {narrative.get('headline', '')}")
    lines.append(f"- **Gas view:** {narrative.get('gas_view', '')}")
    lines.append(f"- **Carbon view:** {narrative.get('carbon_view', '')}")
    lines.append(f"- **Power curve implication:** {narrative.get('power_curve_view', '')}")
    lines.append(f"- **Composite curve risk score:** {curve_score:.1f}/100")
    lines.append("")
    lines.append("## Data Coverage")
    if source_status is not None and not source_status.empty:
        status = source_status.copy()
        total = int(status["dataset"].nunique())
        live = int(status.loc[status["data_source_mode"].eq("live"), "dataset"].nunique())
        sample = int(status.loc[status["data_source_mode"].eq("sample"), "dataset"].nunique())
        sample_sets = sorted(status.loc[status["data_source_mode"].eq("sample"), "dataset"].dropna().astype(str).tolist())
        coverage = (live / total * 100.0) if total else 0.0
        lines.append(f"- **Live datasets:** {live}/{total} ({coverage:.0f}%)")
        lines.append(f"- **Sample fallback datasets:** {sample}")
        lines.append(f"- **Fallback list:** {', '.join(sample_sets) if sample_sets else 'none'}")
    else:
        lines.append("- Source coverage is unavailable for this run.")
    lines.append("")
    lines.append("## Daily Monitor Metrics")
    lines.append(_format_metric_table(metrics))
    lines.append("")
    watch_items = [item.strip() for item in narrative.get("watchlist", "").split("; ") if item.strip()]
    if not watch_items:
        watch_items = ["Monitor daily shifts in gas storage and EUA auction clearing"]
    lines.append("*Footnote 1 (Watchlist):* " + "; ".join(watch_items) + ".")
    lines.append("")
    lines.append("## Curve Trader (Replicated from Reference Framework)")
    if not curve_trader_signals.empty:
        latest = curve_trader_signals.sort_values("date").iloc[-1]
        lines.append(f"- **Signal:** {latest['signal']}")
        lines.append(f"- **Total score:** {float(latest['total_score']):.3f}")
        lines.append(f"- **Front-month price:** {float(latest['front_month']):.2f}")
        lines.append(f"- **M1-M6 spread:** {float(latest['spread_1_6']):.2f}")
        lines.append(f"- **Inventory z-score (5Y):** {float(latest['inventory_z_5y']):.2f}")
        lines.append(f"- **Suggested strategy:** {latest['strategy']}")
    else:
        lines.append("- Curve-trader signal unavailable for this run.")
    lines.append("")
    lines.append("## Kalshi WTI Friday Monitor")
    if not kalshi_wti_snapshot.empty:
        kdf = kalshi_wti_snapshot.sort_values(["volume_24h", "liquidity"], ascending=False)
        atm = kdf[(kdf["mid_odds"] >= 15) & (kdf["mid_odds"] <= 85)]
        k = atm.iloc[0] if not atm.empty else kdf.iloc[0]
        lines.append(f"- **Series:** {k.get('series_ticker', '')}")
        lines.append(f"- **Contract:** {k.get('title', '')}")
        lines.append(f"- **Mid odds:** {float(k.get('mid_odds', 0.0)):.2f}c")
        lines.append(f"- **Daily change (mid odds):** {float(k.get('dod_mid_change_pp', 0.0)):+.2f}c")
        lines.append(f"- **Bid-ask spread:** {float(k.get('spread_cents', 0.0)):.2f}c")
        lines.append(f"- **Daily change (spread):** {float(k.get('dod_spread_change_cents', 0.0)):+.2f}c")
    else:
        lines.append("- Kalshi WTI snapshot unavailable for this run.")
    lines.append("")
    lines.append("## Quant-Oil Multi-Factor (Momentum + Carry + VRP)")
    if not quant_oil_signals.empty:
        q_latest = quant_oil_signals.sort_values("date").iloc[-1]
        lines.append(f"- **Regime:** {q_latest['regime']}")
        lines.append(f"- **Final instruction:** {float(q_latest['final_instruction']):.3f}")
        lines.append(f"- **Raw score:** {float(q_latest['raw_score']):.3f}")
        lines.append(f"- **Carry ratio:** {float(q_latest['carry_ratio']):.3f}")
        lines.append(f"- **Implied vs realized vol:** {float(q_latest['imp_vol']):.2f} vs {float(q_latest['real_vol']):.2f}")
    else:
        lines.append("- Quant-oil signal unavailable for this run.")
    lines.append("")
    lines.append("## Oil-Money Cross-Section (Rolling FX~Oil Regression)")
    if not oil_money_latest.empty:
        top = oil_money_latest.sort_values("r2", ascending=False).head(3)
        for _, row in top.iterrows():
            lines.append(
                f"- **{row['country']}** beta={float(row['oil_beta']):.3f}, r2={float(row['r2']):.3f}, residual_z={float(row['residual_z']):.2f}, signal={row['signal']}"
            )
    else:
        lines.append("- Oil-money cross-section unavailable for this run.")
    lines.append("")
    lines.append("## Walk-Forward Validation (Paper-Inspired)")
    if not walk_forward_summary.empty:
        w = walk_forward_summary.iloc[0]
        lines.append(f"- **Selected EMA pair (fast/slow):** {int(w['selected_fast'])}/{int(w['selected_slow'])}")
        lines.append(f"- **Selected WFO windows (train/test days):** {int(w['train_window'])}/{int(w['test_window'])}")
        lines.append(f"- **Unseen Sharpe:** {float(w['unseen_sharpe']):.3f}")
        lines.append(f"- **Unseen total return:** {float(w['unseen_total_return']):.3f}")
        lines.append(f"- **Unseen max drawdown:** {float(w['unseen_max_drawdown']):.3f}")
    else:
        lines.append("- Walk-forward summary unavailable for this run.")
    lines.append("")
    lines.append("## Crude Correlation Regime Table (60/120/252d)")
    if not yahoo_corr_regime.empty:
        lines.append("| Commodity | Corr 60d | Corr 120d | Corr 252d | Delta 60-252 | Regime |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for _, row in yahoo_corr_regime.iterrows():
            lines.append(
                f"| {row['commodity']} | {float(row['corr_60']):.3f} | {float(row['corr_120']):.3f} | {float(row['corr_252']):.3f} | {float(row['delta_60_252']):.3f} | {row['regime']} |"
            )
    else:
        lines.append("- Correlation regime table unavailable for this run.")
    lines.append("")
    lines.append("## Commodity Correlation Matrix (252d Returns)")
    if not yahoo_corr_matrix.empty:
        cols = yahoo_corr_matrix.columns.tolist()
        lines.append("| Commodity | " + " | ".join(cols) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for idx, row in yahoo_corr_matrix.iterrows():
            values = [f"{float(row[c]):.3f}" for c in cols]
            lines.append(f"| {idx} | " + " | ".join(values) + " |")
    else:
        lines.append("- Correlation matrix unavailable for this run.")
    lines.append("")
    lines.append("## Chart Pack")
    for key in [
        "gas_storage",
        "carbon",
        "power_geo",
        "spark",
        "oil_cross",
        "curve",
        "curve_trader",
        "quant_oil",
        "oil_money",
        "walk_forward_heatmap",
        "walk_forward_equity",
        "corr_heatmap",
        "corr_rolling",
        "corr_matrix",
        "macro",
    ]:
        path = chart_paths.get(key)
        if path:
            lines.append(f"- {key}: `{path}`")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
