# European Cross-Commodity Risk Pack (Free-Data Edition)

Automated daily monitor that converts public gas, carbon, power, oil-chain, FX, and macro data into a decision-useful desk brief.

## Scope
- Core focus: European Gas + Carbon -> Power Day-Ahead and curve implications.
- Extensions: oil chain cross-section, geographic risk clustering, G7+CN/IN/MY macro and FX overlay.
- Output: clean dataset, chart pack, Markdown brief, and investment-grade PDF report.

## Repository layout
- `config/default_config.json`: run settings, countries, zones, weights.
- `scripts/run_daily.py`: single command entrypoint.
- `src/riskpack/ingestion/`: public-data connectors + sample fallback.
- `src/riskpack/metrics/`: repeatable monitor metrics, curve logic, and crude curve-trader signals.
- `src/riskpack/metrics/walk_forward.py`: paper-inspired walk-forward optimization with double out-of-sample structure.
- `src/riskpack/reporting/`: chart generation, markdown brief, PDF renderer.
- `src/riskpack/ai/`: prompt builder, model call, and audit logs.
- `external/Crude_Futures_Sim_Trading/`: reference framework cloned from GitHub.
- `external/quant-oil-strategy/`: reference framework cloned from GitHub.
- `output/`: generated charts, briefs, PDFs, logs.

## Data integrations (free/public)
- AGSI / ALSI (GIE) for gas storage and LNG activity (registration tokens).
- ENTSOG for transmission and flow context.
- ENTSO-E for day-ahead power and load/wind/solar (free token).
- EEX EU ETS auction files and policy event markers.
- World Bank API for money supply and fiscal deficit.
- FRED API (or fallback synthetic) for market benchmarks and momentum.
- EIA API for U.S. crude inventory (excluding SPR) used in curve-trader scoring.
- Nasdaq Data Link CHRIS (optional free key) for continuous futures tenors.
- Oil-money reference: rolling FX-oil regression and model-break momentum logic.
- arXiv 2602.10785-inspired module: walk-forward train/test window grid + robust Sharpe selection.

## Quick start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/run_daily.py --config config/default_config.json --as-of 2026-03-09
```

## Deliverables generated
- `output/data/cleaned_dataset.csv`
- `output/data/daily_metrics.csv`
- `output/data/curve_trader_signals.csv`
- `output/data/quant_oil_signals.csv`
- `output/data/oil_money_latest.csv`
- `output/data/walk_forward_grid.csv`
- `output/data/walk_forward_summary.csv`
- `output/charts/*.png`
- `output/briefs/daily_brief.md`
- `output/pdf/europe_cross_commodity_risk_pack.pdf`
- `output/logs/llm_prompts.jsonl`

## Notes
- If credentials are missing, the pipeline runs in sample-data mode so workflow and report formatting can still be validated.
- LLM narrative generation is optional and logged with prompt/response for auditability.
