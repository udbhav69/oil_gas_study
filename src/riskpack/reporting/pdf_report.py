from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _header_footer(canvas, doc, title: str, as_of: str) -> None:
    canvas.saveState()
    width, height = A4

    canvas.setFillColor(colors.HexColor("#334155"))
    canvas.rect(0, height - 1.4 * cm, width, 1.4 * cm, fill=1, stroke=0)

    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(1.6 * cm, height - 0.92 * cm, title)
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(width - 1.6 * cm, height - 0.92 * cm, f"As of {as_of}")

    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.line(1.4 * cm, 1.5 * cm, width - 1.4 * cm, 1.5 * cm)

    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(1.6 * cm, 1.0 * cm, "For informational purposes only. Public-data monitor.")
    canvas.drawRightString(width - 1.6 * cm, 1.0 * cm, f"Page {canvas.getPageNumber()}")

    canvas.restoreState()


def _make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#475569"),
            spaceAfter=9,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=7,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName="Times-Roman",
            fontSize=8.8,
            leading=11.6,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=2.5,
        ),
        "body_small": ParagraphStyle(
            "body_small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.8,
            leading=10,
            textColor=colors.HexColor("#334155"),
            spaceAfter=2,
        ),
    }


def _metrics_table(metrics: pd.DataFrame) -> Table:
    rows = [["ID", "Metric", "Pillar", "Value", "Unit"]]
    for _, row in metrics.iterrows():
        rows.append(
            [
                str(row["metric_id"]),
                str(row["metric"]),
                str(row["pillar"]),
                f"{float(row['value']):.3f}",
                str(row["unit"]),
            ]
        )

    table = Table(rows, colWidths=[1.0 * cm, 6.7 * cm, 2.4 * cm, 2.3 * cm, 3.5 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("ALIGN", (3, 1), (3, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    return table


def _source_coverage_summary(source_status: pd.DataFrame | None) -> str:
    if source_status is None or source_status.empty:
        return "Coverage unavailable."

    status = source_status.copy()
    total = int(status["dataset"].nunique())
    live = int(status.loc[status["data_source_mode"].eq("live"), "dataset"].nunique())
    sample = int(status.loc[status["data_source_mode"].eq("sample"), "dataset"].nunique())
    share = (live / total * 100.0) if total else 0.0

    sample_sets = sorted(status.loc[status["data_source_mode"].eq("sample"), "dataset"].dropna().astype(str).tolist())
    sample_text = ", ".join(sample_sets) if sample_sets else "none"

    return (
        f"Live coverage: {live}/{total} datasets ({share:.0f}%). "
        f"Sample fallback: {sample}. "
        f"Sample datasets: {sample_text}."
    )


def _regime_table(yahoo_corr_regime: pd.DataFrame, max_rows: int = 6) -> Table:
    regime_rows = [["Commodity", "60d", "120d", "252d", "Delta", "Regime"]]
    subset = yahoo_corr_regime.copy().head(max_rows)
    for _, row in subset.iterrows():
        regime_rows.append(
            [
                str(row["commodity"]),
                f"{float(row['corr_60']):.3f}",
                f"{float(row['corr_120']):.3f}",
                f"{float(row['corr_252']):.3f}",
                f"{float(row['delta_60_252']):.3f}",
                str(row["regime"]),
            ]
        )

    table = Table(regime_rows, colWidths=[3.5 * cm, 1.5 * cm, 1.5 * cm, 1.5 * cm, 1.9 * cm, 4.5 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.1),
                ("ALIGN", (1, 1), (4, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
                ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ]
        )
    )
    return table


def _matrix_table(yahoo_corr_matrix: pd.DataFrame, core_count: int = 5) -> Table:
    matrix = yahoo_corr_matrix.copy()
    if matrix.empty:
        return Table([["Matrix unavailable"]], colWidths=[14.0 * cm])

    core = []
    if "Crude Oil" in matrix.index:
        core.append("Crude Oil")
    if "Brent Crude" in matrix.index and "Brent Crude" not in core:
        core.append("Brent Crude")

    base = "Crude Oil" if "Crude Oil" in matrix.columns else matrix.columns[0]
    ranked = (
        matrix[base]
        .drop(labels=[x for x in [base] if x in matrix.index], errors="ignore")
        .abs()
        .sort_values(ascending=False)
        .index.tolist()
    )
    for label in ranked:
        if label not in core:
            core.append(label)
        if len(core) >= core_count:
            break

    core = [x for x in core if x in matrix.index and x in matrix.columns]
    matrix = matrix.loc[core, core]

    labels = list(matrix.columns)
    rows = [["Commodity"] + labels]
    for idx, row in matrix.iterrows():
        rows.append([str(idx)] + [f"{float(row[col]):.3f}" for col in labels])

    col_widths = [3.3 * cm] + [2.6 * cm] * len(labels)
    table = Table(rows, colWidths=col_widths)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.1),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return table


def _append_chart(story: list, chart_paths: dict[str, Path], key: str, width_cm: float, height_cm: float) -> None:
    path = chart_paths.get(key)
    if path and path.exists():
        story.append(Image(str(path), width=width_cm * cm, height=height_cm * cm))
        story.append(Spacer(1, 0.12 * cm))


def render_pdf_report(
    out_path: Path,
    as_of: str,
    owner_name: str,
    owner_email: str,
    narrative: dict[str, str],
    metrics: pd.DataFrame,
    curve_trader_signals: pd.DataFrame,
    kalshi_wti_snapshot: pd.DataFrame,
    quant_oil_signals: pd.DataFrame,
    oil_money_latest: pd.DataFrame,
    walk_forward_summary: pd.DataFrame,
    power_cost_panel: pd.DataFrame,
    yahoo_corr_regime: pd.DataFrame,
    yahoo_corr_matrix: pd.DataFrame,
    source_status: pd.DataFrame | None,
    chart_paths: dict[str, Path],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _make_styles()

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="European Cross-Commodity Risk Pack",
    )

    metric_map = {str(row["metric_id"]): float(row["value"]) for _, row in metrics.iterrows()}
    story: list = []
    story.append(Paragraph("European Cross-Commodity Risk Pack", styles["title"]))
    story.append(Paragraph(f"Analyst: {owner_name} | Email: {owner_email} | Report Date: {as_of}", styles["subtitle"]))

    story.append(Paragraph("Executive Summary", styles["h2"]))
    story.append(Paragraph(f"<b>Headline:</b> {narrative.get('headline', '')}", styles["body"]))
    story.append(Paragraph(f"<b>Gas tightness:</b> {narrative.get('gas_view', '')}", styles["body"]))
    story.append(Paragraph(f"<b>Carbon signal:</b> {narrative.get('carbon_view', '')}", styles["body"]))
    story.append(Paragraph(f"<b>Power curve implication:</b> {narrative.get('power_curve_view', '')}", styles["body"]))
    story.append(
        Paragraph(
            (
                f"<b>Metric highlights:</b> M1 storage gap {metric_map.get('M1', 0.0):.2f}pp, "
                f"M3 residual-load stress {metric_map.get('M3', 0.0):.2f}z, "
                f"M5 auction-pressure {metric_map.get('M5', 0.0):.2f}z, "
                f"M6 EUA momentum {metric_map.get('M6', 0.0):.2f}%."
            ),
            styles["body"],
        )
    )
    story.append(Paragraph("Data Reliability", styles["h2"]))
    story.append(Paragraph(_source_coverage_summary(source_status), styles["body_small"]))

    story.append(Paragraph("Daily Monitor Metrics", styles["h2"]))
    story.append(_metrics_table(metrics))
    story.append(PageBreak())

    story.append(Paragraph("Crude Correlation Regime (60/120/252d)", styles["h2"]))
    if not yahoo_corr_regime.empty:
        story.append(_regime_table(yahoo_corr_regime))
    else:
        story.append(Paragraph("Correlation regime table unavailable for this run.", styles["body"]))
    story.append(Spacer(1, 0.10 * cm))

    story.append(Paragraph("Commodity Correlation Matrix (252d Returns, Core Set)", styles["h2"]))
    if not yahoo_corr_matrix.empty:
        story.append(_matrix_table(yahoo_corr_matrix))
    else:
        story.append(Paragraph("Correlation matrix unavailable for this run.", styles["body"]))

    story.append(Spacer(1, 0.16 * cm))
    story.append(Paragraph("Selected Charts: Gas and Carbon Fundamentals", styles["h2"]))
    _append_chart(story, chart_paths, "gas_storage", width_cm=15.9, height_cm=4.2)
    _append_chart(story, chart_paths, "carbon", width_cm=15.9, height_cm=4.2)
    story.append(PageBreak())

    story.append(Paragraph("Curve and Cross-Section Overlays", styles["h2"]))
    story.append(
        Paragraph(
            "These overlays are supplemental signals and not standalone trade instructions.",
            styles["body_small"],
        )
    )
    if not curve_trader_signals.empty:
        latest = curve_trader_signals.sort_values("date").iloc[-1]
        story.append(
            Paragraph(
                (
                    f"<b>Curve trader:</b> {latest['signal']} (score {float(latest['total_score']):.3f}, "
                    f"M1-M6 spread {float(latest['spread_1_6']):.2f})."
                ),
                styles["body"],
            )
        )
    if not kalshi_wti_snapshot.empty:
        kdf = kalshi_wti_snapshot.sort_values(["volume_24h", "liquidity"], ascending=False)
        atm = kdf[(kdf["mid_odds"] >= 15) & (kdf["mid_odds"] <= 85)]
        k = atm.iloc[0] if not atm.empty else kdf.iloc[0]
        story.append(
            Paragraph(
                (
                    f"<b>Kalshi WTI:</b> {str(k.get('series_ticker', ''))} mid {float(k.get('mid_odds', 0.0)):.2f}c "
                    f"(d/d {float(k.get('dod_mid_change_pp', 0.0)):+.2f}c), spread {float(k.get('spread_cents', 0.0)):.2f}c "
                    f"(d/d {float(k.get('dod_spread_change_cents', 0.0)):+.2f}c)."
                ),
                styles["body"],
            )
        )
    if not quant_oil_signals.empty:
        q = quant_oil_signals.sort_values("date").iloc[-1]
        story.append(
            Paragraph(
                (
                    f"<b>Quant-oil:</b> {q['regime']} (instruction {float(q['final_instruction']):.3f}, "
                    f"raw score {float(q['raw_score']):.3f})."
                ),
                styles["body"],
            )
        )
    if not oil_money_latest.empty:
        top = oil_money_latest.sort_values("r2", ascending=False).head(1).iloc[0]
        story.append(
            Paragraph(
                (
                    f"<b>Oil-money:</b> top country {top['country']} "
                    f"(beta {float(top['oil_beta']):.3f}, r2 {float(top['r2']):.3f}, signal {top['signal']})."
                ),
                styles["body"],
            )
        )
    if not walk_forward_summary.empty:
        wf = walk_forward_summary.iloc[0]
        story.append(
            Paragraph(
                (
                    f"<b>Walk-forward:</b> EMA {int(wf['selected_fast'])}/{int(wf['selected_slow'])}, "
                    f"train/test {int(wf['train_window'])}/{int(wf['test_window'])}d, unseen Sharpe {float(wf['unseen_sharpe']):.3f}."
                ),
                styles["body"],
            )
        )
    if not power_cost_panel.empty:
        latest_pc = power_cost_panel.sort_values("date").iloc[-1]
        story.append(
            Paragraph(
                (
                    f"<b>Power-cost bridge:</b> implied CCGT {float(latest_pc['implied_ccgt_cost_eur_mwh']):.2f} EUR/MWh, "
                    f"clean spark {float(latest_pc['clean_spark_margin_eur_mwh']):.2f} EUR/MWh."
                ),
                styles["body"],
            )
        )
    story.append(Spacer(1, 0.10 * cm))
    story.append(Paragraph("Selected Charts: Curve and Power-Cost Bridge", styles["h2"]))
    _append_chart(story, chart_paths, "curve_trader", width_cm=15.9, height_cm=4.2)
    _append_chart(story, chart_paths, "spark", width_cm=15.9, height_cm=4.2)

    watchlist = narrative.get("watchlist", "")
    watch_items = [item.strip() for item in watchlist.split("; ") if item.strip()]
    if not watch_items:
        watch_items = ["Monitor daily shifts in gas storage and EUA auction clearing"]
    story.append(Spacer(1, 0.05 * cm))
    story.append(Paragraph(f"<super>1</super> Watchlist: {'; '.join(watch_items)}.", styles["body_small"]))
    story.append(
        Paragraph(
            "Method note: if source reliability is mixed, treat directional cues as scenario indicators rather than executable price targets.",
            styles["body_small"],
        )
    )

    report_title = "European Cross-Commodity Risk Pack"
    doc.build(
        story,
        onFirstPage=lambda canv, d: _header_footer(canv, d, report_title, as_of),
        onLaterPages=lambda canv, d: _header_footer(canv, d, report_title, as_of),
    )
    return out_path
