from __future__ import annotations

import os
from pathlib import Path

_CACHE_ROOT = Path("tmp") / "cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskpack.metrics.engine import MetricResults


PALETTE = {
    "ink": "#1f2933",
    "slate": "#52606d",
    "steel": "#9aa5b1",
    "teal": "#2f855a",
    "blue": "#2b6cb0",
    "amber": "#b7791f",
    "rose": "#c53030",
    "bg": "#f8fafc",
}


def _configure_matplotlib() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": "white",
            "axes.edgecolor": PALETTE["steel"],
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
        }
    )


def generate_charts(data: dict[str, pd.DataFrame], metrics: MetricResults, charts_dir: Path, as_of: str) -> dict[str, Path]:
    _configure_matplotlib()
    charts_dir.mkdir(parents=True, exist_ok=True)

    chart_paths = {
        "gas_storage": _chart_gas_storage(data["gas_storage"], charts_dir, as_of),
        "carbon": _chart_carbon(data["carbon"], charts_dir, as_of),
        "power_geo": _chart_power_geo(metrics.geo_breakdown, charts_dir, as_of),
        "spark": _chart_spark(metrics.power_cost_panel, charts_dir, as_of),
        "oil_cross": _chart_oil_cross(metrics.oil_cross_section, charts_dir, as_of),
        "curve": _chart_curve(metrics.curve_snapshot, charts_dir, as_of),
        "macro": _chart_macro(metrics.macro_panel, charts_dir, as_of),
        "curve_trader": _chart_curve_trader(metrics.curve_trader_signals, charts_dir, as_of),
        "quant_oil": _chart_quant_oil(metrics.quant_oil_signals, charts_dir, as_of),
        "oil_money": _chart_oil_money(metrics.oil_money_latest, charts_dir, as_of),
        "walk_forward_heatmap": _chart_walk_forward_heatmap(metrics.walk_forward_grid, charts_dir, as_of),
        "walk_forward_equity": _chart_walk_forward_equity(metrics.walk_forward_unseen, charts_dir, as_of),
        "corr_heatmap": _chart_corr_heatmap(metrics.yahoo_corr_regime, charts_dir, as_of),
        "corr_rolling": _chart_corr_rolling(metrics.yahoo_corr_long, charts_dir, as_of),
        "corr_matrix": _chart_corr_matrix(metrics.yahoo_corr_matrix, charts_dir, as_of),
    }
    return chart_paths


def _chart_gas_storage(frame: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    f = frame.copy()
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values("date").tail(180)

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.plot(f["date"], f["storage_pct"], color=PALETTE["blue"], linewidth=2.2, label="EU Storage Fill")
    ax.plot(f["date"], f["five_year_avg_pct"], color=PALETTE["steel"], linewidth=1.6, linestyle="--", label="5Y Baseline")
    ax.fill_between(f["date"], f["storage_pct"], f["five_year_avg_pct"], color=PALETTE["blue"], alpha=0.08)
    ax.set_title(f"Gas Storage Tightness (as of {as_of})")
    ax.set_ylabel("Percent full")
    ax.legend(frameon=False, loc="best")
    fig.autofmt_xdate()

    out_path = out_dir / "chart_gas_storage_vs_5y.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_carbon(frame: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    f = frame.copy()
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values("date").tail(180)

    fig, ax1 = plt.subplots(figsize=(8.4, 3.4))
    ax2 = ax1.twinx()

    ax1.bar(f["date"], f["auction_volume_kt"], color=PALETTE["steel"], alpha=0.45, label="Auction volume (kt)")
    ax2.plot(f["date"], f["clearing_price_eur_t"], color=PALETTE["rose"], linewidth=2.0, label="EUA clearing price")

    ax1.set_title(f"Carbon Supply vs Price Signal (as of {as_of})")
    ax1.set_ylabel("Auction volume (kt)")
    ax2.set_ylabel("EUR/t")

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, frameon=False, loc="upper left")
    fig.autofmt_xdate()

    out_path = out_dir / "chart_carbon_auction_vs_price.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_power_geo(geo_frame: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    g = geo_frame.copy()
    g = g.sort_values(["cluster", "da_price_eur_mwh"], ascending=[True, False])

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    colors = {
        "NWE": PALETTE["blue"],
        "MED": PALETTE["amber"],
        "CEE_NORD": PALETTE["teal"],
        "OTHER": PALETTE["steel"],
    }

    ax.bar(g["zone"], g["da_price_eur_mwh"], color=[colors.get(c, PALETTE["steel"]) for c in g["cluster"]], alpha=0.9)
    ax.set_title(f"European Power Zone Breakdown (as of {as_of})")
    ax.set_ylabel("Day-ahead price (EUR/MWh)")
    ax.set_xlabel("Zone")
    ax.tick_params(axis="x", rotation=0)

    out_path = out_dir / "chart_power_geographic_breakdown.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_oil_cross(cross: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    c = cross.copy().sort_values("ret_5d", ascending=True)

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    bars = ax.barh(c["commodity"], c["ret_5d"], color=PALETTE["slate"], alpha=0.9)
    for bar, val in zip(bars, c["ret_5d"], strict=False):
        ax.text(val + (0.05 if val >= 0 else -0.05), bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", ha="left" if val >= 0 else "right", fontsize=8)
    ax.axvline(0, color=PALETTE["steel"], linewidth=1)
    ax.set_title(f"Oil Products Cross-Section (5D return, as of {as_of})")
    ax.set_xlabel("Percent")

    out_path = out_dir / "chart_oil_cross_section.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_curve(curve: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    c = curve.copy()

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    for asset, subset in c.groupby("asset"):
        ax.plot(subset["tenor"], subset["settle"], marker="o", linewidth=2.0, label=asset)

    ax.set_title(f"Crude and LNG Curve Snapshot (as of {as_of})")
    ax.set_xlabel("Futures tenor")
    ax.set_ylabel("Settle")
    ax.legend(frameon=False, loc="best")

    out_path = out_dir / "chart_futures_curve.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_macro(macro: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    m = macro.copy().sort_values("deficit_abs_pct_gdp", ascending=False)

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.bar(m["country"], m["deficit_abs_pct_gdp"], color=PALETTE["ink"], alpha=0.85)
    ax.set_title(f"Macro Fiscal Stress (absolute deficit % GDP, as of {as_of})")
    ax.set_ylabel("Percent of GDP")
    ax.set_xlabel("Country")

    out_path = out_dir / "chart_macro_deficit_stress.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_spark(panel: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    p = panel.copy()
    out_path = out_dir / "chart_ccgt_vs_power.png"
    if p.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No implied CCGT/spark panel available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values("date").tail(180)

    fig, ax1 = plt.subplots(figsize=(8.4, 3.4))
    ax2 = ax1.twinx()
    ax1.plot(p["date"], p["power_da_eur_mwh"], color=PALETTE["blue"], linewidth=1.8, label="DA power")
    ax1.plot(p["date"], p["implied_ccgt_cost_eur_mwh"], color=PALETTE["rose"], linewidth=1.8, label="Implied CCGT cost")
    ax2.bar(p["date"], p["clean_spark_margin_eur_mwh"], color=PALETTE["teal"], alpha=0.25, label="Clean spark margin")

    ax1.set_title(f"Power vs Implied CCGT Cost (as of {as_of})")
    ax1.set_ylabel("EUR/MWh")
    ax2.set_ylabel("Spark margin")
    ax2.axhline(0, color=PALETTE["steel"], linewidth=1)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_curve_trader(signals: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    s = signals.copy()
    s["date"] = pd.to_datetime(s["date"])
    s = s.sort_values("date").tail(180)

    fig, ax1 = plt.subplots(figsize=(8.4, 3.4))
    ax2 = ax1.twinx()

    ax1.plot(s["date"], s["total_score"], color=PALETTE["teal"], linewidth=2.0, label="Curve trader score")
    ax1.axhline(0.70, color=PALETTE["blue"], linestyle="--", linewidth=1, alpha=0.8)
    ax1.axhline(0.30, color=PALETTE["rose"], linestyle="--", linewidth=1, alpha=0.8)

    ax2.plot(s["date"], s["spread_1_6"], color=PALETTE["slate"], linewidth=1.5, alpha=0.85, label="CL M1-M6 spread")

    ax1.set_title(f"Crude Curve Trader Signal (as of {as_of})")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.0)
    ax2.set_ylabel("Spread")

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, frameon=False, loc="best")
    fig.autofmt_xdate()

    out_path = out_dir / "chart_curve_trader_signal.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_quant_oil(signals: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    s = signals.copy()
    if s.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No quant oil signals available", ha="center", va="center")
        ax.set_axis_off()
        out_path = out_dir / "chart_quant_oil_signal.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    s["date"] = pd.to_datetime(s["date"])
    s = s.sort_values("date").tail(220)

    fig, ax1 = plt.subplots(figsize=(8.4, 3.4))
    ax2 = ax1.twinx()

    ax1.plot(s["date"], s["final_instruction"], color=PALETTE["blue"], linewidth=2.0, label="Final position")
    ax1.plot(s["date"], s["raw_score"], color=PALETTE["teal"], linewidth=1.4, alpha=0.8, label="Raw score")
    ax1.axhline(0.2, linestyle="--", linewidth=1, color=PALETTE["steel"])
    ax1.axhline(-0.2, linestyle="--", linewidth=1, color=PALETTE["steel"])

    ax2.plot(s["date"], s["front_price"], color=PALETTE["slate"], linewidth=1.2, alpha=0.7, label="WTI front")

    ax1.set_title(f"Quant-Oil Multi-Factor Signal (as of {as_of})")
    ax1.set_ylabel("Signal / Position")
    ax2.set_ylabel("WTI Price")

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, frameon=False, loc="best")
    fig.autofmt_xdate()

    out_path = out_dir / "chart_quant_oil_signal.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_oil_money(latest: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    l = latest.copy()
    if l.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No oil-money cross-section available", ha="center", va="center")
        ax.set_axis_off()
        out_path = out_dir / "chart_oil_money_cross_section.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    l = l.sort_values("oil_beta", ascending=True)
    signal_colors = {"MOMENTUM_UP": PALETTE["teal"], "MOMENTUM_DOWN": PALETTE["rose"], "HOLD": PALETTE["steel"]}

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.barh(l["country"], l["oil_beta"], color=[signal_colors.get(x, PALETTE["steel"]) for x in l["signal"]], alpha=0.9)
    ax.axvline(0, color=PALETTE["ink"], linewidth=1)
    ax.set_title(f"Oil-Money FX Sensitivity (latest, as of {as_of})")
    ax.set_xlabel("Rolling oil beta (FX vs WTI)")
    ax.set_ylabel("Country")

    out_path = out_dir / "chart_oil_money_cross_section.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_walk_forward_heatmap(grid: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    g = grid.copy()
    out_path = out_dir / "chart_walk_forward_heatmap.png"
    if g.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No walk-forward optimization grid available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    pivot = g.pivot_table(index="train_window", columns="test_window", values="robust_sharpe", aggfunc="mean")
    pivot = pivot.sort_index().sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(int(x)) for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(int(x)) for x in pivot.index])
    ax.set_xlabel("Test window (days)")
    ax.set_ylabel("Train window (days)")
    ax.set_title(f"Walk-Forward Robust Sharpe Heatmap (as of {as_of})")

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.ax.set_ylabel("Robust Sharpe")

    out_path = out_dir / "chart_walk_forward_heatmap.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_walk_forward_equity(unseen: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    u = unseen.copy()
    out_path = out_dir / "chart_walk_forward_unseen_equity.png"
    if u.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No unseen-period walk-forward equity available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    u["date"] = pd.to_datetime(u["date"])
    u = u.sort_values("date")

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.plot(u["date"], u["equity"], color=PALETTE["blue"], linewidth=2.0)
    ax.set_title(f"Walk-Forward Unseen Equity Curve (as of {as_of})")
    ax.set_ylabel("Equity (start=1)")
    ax.set_xlabel("Date")
    fig.autofmt_xdate()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_corr_heatmap(regime: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    out_path = out_dir / "chart_crude_corr_regime_heatmap.png"
    r = regime.copy()
    if r.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No correlation regime data available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    cols = ["corr_60", "corr_120", "corr_252"]
    matrix = r[cols].to_numpy(dtype=float)
    labels = [c.replace("corr_", "") + "d" for c in cols]

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels(r["commodity"].tolist())
    ax.set_title(f"Rolling Correlation Regimes vs Crude Oil (as of {as_of})")
    ax.set_xlabel("Window")
    ax.set_ylabel("Commodity")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isnan(value):
                continue
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color="black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.ax.set_ylabel("Correlation")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_corr_rolling(corr_long: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    out_path = out_dir / "chart_crude_corr_rolling.png"
    c = corr_long.copy()
    if c.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No rolling correlation series available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    c["date"] = pd.to_datetime(c["date"])
    c = c[c["window"] == 60].copy()
    if c.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No 60d rolling correlation series available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    latest = c.sort_values("date").groupby("commodity", as_index=False).tail(1)
    top = latest.reindex(latest["rolling_corr"].abs().sort_values(ascending=False).index).head(3)["commodity"].tolist()
    plot_df = c[c["commodity"].isin(top)].sort_values("date")

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    for commodity in top:
        subset = plot_df[plot_df["commodity"] == commodity]
        ax.plot(subset["date"], subset["rolling_corr"], linewidth=1.6, label=commodity)
    ax.axhline(0, color=PALETTE["steel"], linewidth=1)
    ax.set_ylim(-1, 1)
    ax.set_title(f"60D Rolling Correlation vs Crude Oil (as of {as_of})")
    ax.set_ylabel("Correlation")
    ax.set_xlabel("Date")
    ax.legend(frameon=False, loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _chart_corr_matrix(matrix: pd.DataFrame, out_dir: Path, as_of: str) -> Path:
    out_path = out_dir / "chart_commodity_corr_matrix_252d.png"
    m = matrix.copy()
    if m.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.text(0.5, 0.5, "No correlation matrix data available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    labels = m.index.tolist()
    values = m.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    im = ax.imshow(values, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title(f"Commodity Correlation Matrix (252D returns, as of {as_of})")

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isnan(values[i, j]):
                continue
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.ax.set_ylabel("Correlation")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
