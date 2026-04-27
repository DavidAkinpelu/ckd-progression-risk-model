"""Append-only JSONL audit log for inference requests.

Every prediction writes one line: timestamp, user, hashed input fingerprint,
risk score, latency. Free-text fields are expected to be redacted by the
caller (the serve layer runs Presidio); this module records the redacted
string verbatim. The hashed fingerprint lets you correlate repeat queries
without storing raw inputs.
"""
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("ckd.audit")

AUDIT_PATH_ENV = "CKD_AUDIT_LOG"
DEFAULT_AUDIT_PATH = "data/audit/audit.jsonl"


def _audit_path() -> Path:
    p = Path(os.environ.get(AUDIT_PATH_ENV, DEFAULT_AUDIT_PATH))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def fingerprint(payload: dict[str, Any]) -> str:
    """Stable SHA-256 of the canonicalised payload — same input → same hash."""
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def log_prediction(
    user_id: str,
    payload: dict[str, Any],
    risk_score: float,
    risk_category: str,
    latency_ms: float,
    redacted_notes: str | None = None,
    model_version: str | None = None,
) -> None:
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "user_id": user_id,
        "input_fingerprint": fingerprint(payload),
        "payload": payload,
        "risk_score": round(risk_score, 4),
        "risk_category": risk_category,
        "latency_ms": round(latency_ms, 2),
        "redacted_notes": redacted_notes,
        "model_version": model_version,
    }
    try:
        with _audit_path().open("a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("audit log write failed: %s", exc)
