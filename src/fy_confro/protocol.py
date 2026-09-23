"""Small validated configuration for the paper experiments."""
from dataclasses import dataclass
from pathlib import Path
import json

PROTOCOL_PATH = Path(__file__).resolve().parents[2] / "configs" / "solver.json"


@dataclass(frozen=True)
class ExperimentProtocol:
    raw: dict


def load_protocol(path=PROTOCOL_PATH):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(payload) != {"solver"}:
        raise ValueError("unexpected solver configuration")
    for name in ("convex_parameters", "global_pricing_parameters"):
        if name not in payload["solver"]:
            raise ValueError(f"missing solver configuration {name}")
    return ExperimentProtocol(payload)
