"""JSONL sample store: every sample is written to disk and can be replayed offline."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from pinrl.core.types import Sample


def append(path: Path, samples: Iterable[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")


def read(path: Path) -> list[Sample]:
    with path.open(encoding="utf-8") as f:
        return [Sample.from_dict(json.loads(line)) for line in f if line.strip()]


class JsonlSource:
    """Replays a sample file in order (offline training, re-running with a different loss)."""

    def __init__(self, path: Path):
        self._samples = read(path)
        self._pos = 0

    def __len__(self) -> int:
        return len(self._samples)

    def collect(self, engine: object, n: int) -> list[Sample]:
        batch = self._samples[self._pos : self._pos + n]
        self._pos += len(batch)
        return batch
