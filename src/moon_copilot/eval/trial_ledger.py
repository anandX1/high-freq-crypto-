from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


def append_trial_record(ledger_path: Path, record: dict) -> int:
    """Append a monotonically numbered trial record to trial_ledger.jsonl and return updated count."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing_count = 0
    max_trial_id = 0
    if ledger_path.exists():
        with ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                existing_count += 1
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict) and isinstance(parsed.get("trial_id"), int):
                        max_trial_id = max(max_trial_id, parsed["trial_id"])
                except json.JSONDecodeError:
                    pass

    next_id = max(existing_count, max_trial_id) + 1
    clean_record = _sanitize_json_value(record)
    payload = {
        **clean_record,
        "trial_id": next_id,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=str, allow_nan=False) + "\n")
    return next_id
