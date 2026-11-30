"""Visual signatures + quality metrics. OWNER: WS-B (Codex dedup agent).

Contract: ``analyze(decoded: DecodedImage) -> ContentAnalysis``. Pure function, thread-safe,
no DB access. Callers (scanner pipeline) must tolerate NotImplementedError until implemented.
"""
from __future__ import annotations

from .types import ContentAnalysis, DecodedImage


def analyze(decoded: DecodedImage) -> ContentAnalysis:
    raise NotImplementedError
