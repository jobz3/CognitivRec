"""Append-only study logs: one JSON object per line, one file per event type.

No names, e-mail addresses or IP addresses are stored. Participants are identified only by a
random code, which they can quote to have their data deleted.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pandas as pd

EVENT_TYPES = ("consent", "onboarding", "shown", "response")


class StudyLog:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def __call__(self, kind: str, record: dict[str, Any]) -> None:
        if kind not in EVENT_TYPES:
            raise ValueError(f"Unknown event type: {kind}")
        line = json.dumps(record, sort_keys=True, default=float)
        with self._lock, (self.directory / f"{kind}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def read(self, kind: str) -> pd.DataFrame:
        path = self.directory / f"{kind}.jsonl"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_json(path, lines=True)

    def delete_participant(self, participant: str) -> int:
        """Remove every record of one participant. Returns the number of lines removed."""
        removed = 0
        with self._lock:
            for kind in EVENT_TYPES:
                path = self.directory / f"{kind}.jsonl"
                if not path.exists():
                    continue
                lines = path.read_text(encoding="utf-8").splitlines()
                keep = [
                    line for line in lines if json.loads(line).get("participant") != participant
                ]
                removed += len(lines) - len(keep)
                path.write_text("".join(f"{line}\n" for line in keep), encoding="utf-8")
        return removed
