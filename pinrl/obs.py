"""Run directory, metric log and drop counters (engineering-plan §2.6)."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from pathlib import Path

logger = logging.getLogger("pinrl")


class RunLog:
    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.counters: Counter[str] = Counter()
        self._lock = threading.Lock()

    def count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.counters[key] += n

    def write(self, name: str, record: dict) -> None:
        """Append one JSON record to <run_dir>/<name>.jsonl (thread-safe; used for raw RM outputs)."""
        with self._lock, (self.dir / f"{name}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log(self, step: int, **metrics: float) -> None:
        record = {
            "step": step,
            "time": time.time(),
            **metrics,
            **{f"count/{k}": v for k, v in self.counters.items()},
        }
        self.write("metrics", record)
        shown = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        logger.info("step %d: %s", step, shown)
