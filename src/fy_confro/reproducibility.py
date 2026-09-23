"""Order-independent random streams and JSON-safe seed manifests."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
from typing import Iterable

import numpy as np


DEFAULT_STREAMS = (
    "dgp",
    "split",
    "predictor",
    "solver",
    "baseline",
    "bootstrap",
)


def git_revision(root: Path) -> str | None:
    """Return the source revision when running from a Git checkout."""
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _name_entropy(name: str) -> tuple[int, ...]:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    words = np.frombuffer(digest, dtype="<u4")
    return tuple(int(word) for word in words)


@dataclass(frozen=True)
class SeedRegistry:
    """Derive named SeedSequences without dependence on call order."""

    master_seed: int = 20260903
    streams: tuple[str, ...] = DEFAULT_STREAMS

    def __post_init__(self) -> None:
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int):
            raise ValueError("master_seed must be an integer")
        if self.master_seed < 0:
            raise ValueError("master_seed must be non-negative")
        normalized = tuple(self.streams)
        if not normalized or any(not name or not isinstance(name, str) for name in normalized):
            raise ValueError("stream names must be non-empty strings")
        if len(set(normalized)) != len(normalized):
            raise ValueError("stream names must be unique")
        object.__setattr__(self, "streams", normalized)

    @classmethod
    def with_streams(cls, master_seed: int, streams: Iterable[str]) -> "SeedRegistry":
        return cls(master_seed=master_seed, streams=tuple(streams))

    def sequence(self, name: str) -> np.random.SeedSequence:
        if name not in self.streams:
            raise KeyError(f"unknown random stream: {name!r}")
        return np.random.SeedSequence([self.master_seed, *_name_entropy(name)])

    def uint64_seed(self, name: str) -> int:
        words = self.sequence(name).generate_state(2, dtype=np.uint32)
        return int(words[0]) | (int(words[1]) << 32)

    def generator(self, name: str) -> np.random.Generator:
        return np.random.default_rng(self.sequence(name))

    def manifest(self) -> dict[str, object]:
        return {
            "master_seed": self.master_seed,
            "derivation": "numpy.SeedSequence(master_seed + sha256(stream_name))",
            "streams": {
                name: {"uint64_seed": self.uint64_seed(name)} for name in self.streams
            },
        }

