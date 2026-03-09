from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RuntimeOptions:
    as_of: str
    history_days: int
    output_dir: Path
    sample_mode: bool


class Config:
    def __init__(self, raw: dict[str, Any], config_path: Path) -> None:
        self.raw = raw
        self.config_path = config_path

    @property
    def project(self) -> dict[str, Any]:
        return self.raw["project"]

    @property
    def run(self) -> dict[str, Any]:
        return self.raw["run"]

    @property
    def countries(self) -> dict[str, Any]:
        return self.raw["countries"]

    @property
    def europe(self) -> dict[str, Any]:
        return self.raw["europe"]

    @property
    def oil_chain(self) -> dict[str, Any]:
        return self.raw["oil_chain"]

    @property
    def metrics(self) -> dict[str, Any]:
        return self.raw["metrics"]

    @property
    def llm(self) -> dict[str, Any]:
        return self.raw["llm"]


_ENV_KEYS = [
    "AGSI_API_KEY",
    "ENTSOE_API_TOKEN",
    "EIA_API_KEY",
    "FRED_API_KEY",
    "WORLD_BANK_API_BASE",
    "NASDAQ_DATA_LINK_API_KEY",
    "KALSHI_WTI_SERIES",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
]


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip()


def load_config(config_path: str | Path) -> Config:
    path = Path(config_path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Config(raw=raw, config_path=path)


def credentials() -> dict[str, str]:
    values: dict[str, str] = {}
    for key in _ENV_KEYS:
        values[key] = os.getenv(key, "").strip()
    if not values.get("WORLD_BANK_API_BASE"):
        values["WORLD_BANK_API_BASE"] = "https://api.worldbank.org/v2"
    if not values.get("OPENAI_MODEL"):
        values["OPENAI_MODEL"] = "gpt-4.1-mini"
    return values
