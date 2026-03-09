from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from riskpack.utils.logging_utils import append_jsonl


@dataclass
class NarrativeResult:
    content: dict[str, str]
    source: str
    guardrail_ok: bool


def _template_narrative(metrics: pd.DataFrame, curve_score: float) -> dict[str, str]:
    metric_map = {row["metric_id"]: float(row["value"]) for _, row in metrics.iterrows()}

    headline = (
        f"Composite cross-commodity curve risk prints {curve_score:.1f}/100, "
        f"with storage gap {metric_map.get('M1', 0):.2f}pp and carbon momentum {metric_map.get('M6', 0):.2f}%."
    )

    gas_view = (
        f"EU gas balance shows storage gap at {metric_map.get('M1', 0):.2f}pp and flow anomaly "
        f"at {metric_map.get('M2', 0):.2f}% versus seasonal baseline."
    )

    carbon_view = (
        f"EUA auction pressure is {metric_map.get('M5', 0):.2f} z with 20D price momentum "
        f"at {metric_map.get('M6', 0):.2f}% indicating current carbon supply-price balance."
    )

    power_curve_view = (
        f"Power stress reads residual-load z-score {metric_map.get('M3', 0):.2f} and zonal dispersion "
        f"{metric_map.get('M4', 0):.2f} EUR/MWh, implying elevated basis and front-curve sensitivity."
    )

    watchlist = (
        "Track storage and LNG flow inflections for prompt risk; "
        "watch EUA auction volumes against price momentum; "
        "monitor zone dispersion for cross-border stress transmission"
    )

    return {
        "headline": headline,
        "gas_view": gas_view,
        "carbon_view": carbon_view,
        "power_curve_view": power_curve_view,
        "watchlist": watchlist,
    }


def _extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"[-+]?\d*\.?\d+", text))


def _allowed_number_tokens(metrics: pd.DataFrame, curve_score: float) -> set[str]:
    allowed = {f"{curve_score:.1f}", f"{curve_score:.0f}"}
    for value in metrics["value"].tolist():
        try:
            numeric = float(value)
        except Exception:
            continue
        allowed.add(f"{numeric:.1f}")
        allowed.add(f"{numeric:.2f}")
        allowed.add(f"{numeric:.3f}")
        allowed.add(f"{numeric:.0f}")
    return allowed


def _guardrail_pass(text: str, allowed_numbers: set[str]) -> bool:
    found = _extract_numbers(text)
    # tolerate a few uncontrolled numbers (e.g., known fixed descriptors like 20D)
    unknown = [x for x in found if x not in allowed_numbers and x not in {"20", "5", "100"}]
    return len(unknown) <= 2


def generate_narrative(
    as_of: str,
    metrics: pd.DataFrame,
    curve_score: float,
    llm_config: dict[str, Any],
    credentials: dict[str, str],
    log_path: Path,
) -> NarrativeResult:
    base_payload = {
        "as_of": as_of,
        "curve_score": round(curve_score, 2),
        "metrics": metrics[["metric_id", "metric", "pillar", "value", "unit"]].to_dict(orient="records"),
    }

    fallback = _template_narrative(metrics, curve_score)
    api_key = credentials.get("OPENAI_API_KEY", "")
    model = credentials.get("OPENAI_MODEL", "gpt-4.1-mini")

    if not llm_config.get("enabled", True) or not api_key:
        append_jsonl(
            log_path,
            {
                "event": "narrative_generation",
                "source": "template",
                "prompt": "",
                "response": json.dumps(fallback, ensure_ascii=True),
                "reason": "LLM disabled or OPENAI_API_KEY missing",
                "payload": base_payload,
            },
        )
        return NarrativeResult(content=fallback, source="template", guardrail_ok=True)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)

        prompt = (
            "You are a cross-commodity power analyst. Use ONLY provided metrics and numbers. "
            "No extra numbers. Return strict JSON with keys: headline, gas_view, carbon_view, "
            "power_curve_view, watchlist. watchlist must be semicolon-separated string with 3 items.\n"
            f"Input:\n{json.dumps(base_payload, ensure_ascii=True)}"
        )

        response = client.responses.create(
            model=model,
            temperature=float(llm_config.get("temperature", 0.1)),
            input=prompt,
        )
        text = response.output_text.strip()

        parsed = json.loads(text)
        composed_text = " ".join(str(parsed.get(k, "")) for k in ["headline", "gas_view", "carbon_view", "power_curve_view", "watchlist"])

        allowed_numbers = _allowed_number_tokens(metrics, curve_score)
        guardrail_ok = _guardrail_pass(composed_text, allowed_numbers)

        if not guardrail_ok:
            parsed = fallback

        append_jsonl(
            log_path,
            {
                "event": "narrative_generation",
                "source": "openai",
                "model": model,
                "prompt": prompt,
                "response": text,
                "guardrail_ok": guardrail_ok,
            },
        )
        return NarrativeResult(content=parsed, source="openai", guardrail_ok=guardrail_ok)

    except Exception as exc:
        append_jsonl(
            log_path,
            {
                "event": "narrative_generation",
                "source": "template",
                "prompt": json.dumps(base_payload, ensure_ascii=True),
                "response": json.dumps(fallback, ensure_ascii=True),
                "reason": f"llm_error: {exc}",
            },
        )
        return NarrativeResult(content=fallback, source="template", guardrail_ok=True)
