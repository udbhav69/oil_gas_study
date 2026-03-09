from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_output_tree(base_output_dir: Path) -> dict[str, Path]:
    return {
        "root": ensure_dir(base_output_dir),
        "data": ensure_dir(base_output_dir / "data"),
        "charts": ensure_dir(base_output_dir / "charts"),
        "briefs": ensure_dir(base_output_dir / "briefs"),
        "pdf": ensure_dir(base_output_dir / "pdf"),
        "logs": ensure_dir(base_output_dir / "logs"),
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
