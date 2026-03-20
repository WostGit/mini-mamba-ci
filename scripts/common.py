from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "artifacts"))


@dataclass
class MetricRecord:
    track: str
    timestamp: float
    metrics: dict[str, Any]


def save_metrics(track: str, metrics: dict[str, Any]) -> Path:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = MetricRecord(track=track, timestamp=time.time(), metrics=metrics)
    out_path = ARTIFACT_DIR / f"{track}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(payload), f, indent=2, sort_keys=True)
    return out_path
