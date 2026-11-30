"""Duplicate-detection profiles (prefs.dedup_profile).

A profile only moves decision thresholds; every profile still requires verified full-image pixel
evidence before an automatic confirmation, and nothing is ever excluded from an export without an
explicit user review. All values are heuristic (uncalibrated).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DedupProfile:
    name: str
    # relations.pixel_evidence() variation score (0 harmless .. 1 meaningful change):
    harmless_max: float      # below: codec/resampling noise only -> verified duplicate
    meaningful_min: float    # at/above: real visual change -> meaningful variant (never redundant)
    #                          in between: ambiguous -> group needs manual review
    min_identity: float      # weakest verified identity edge allowed for an automatic confirmation
    tolerance: float         # scales "negligible quality difference" tolerances for equivalence

    @property
    def key(self) -> str:
        """Cache key for pixel verdicts: changes whenever the verdict thresholds change."""
        return f"{self.name}:{self.harmless_max}:{self.meaningful_min}"


PROFILES = {
    "conservative": DedupProfile("conservative", 0.25, 0.45, 0.97, 0.5),
    "balanced": DedupProfile("balanced", 0.35, 0.60, 0.95, 1.0),
    "aggressive": DedupProfile("aggressive", 0.50, 0.80, 0.92, 1.5),
}
DEFAULT_PROFILE = "balanced"


def get_profile(name: str | None) -> DedupProfile:
    return PROFILES.get((name or DEFAULT_PROFILE).strip().lower(), PROFILES[DEFAULT_PROFILE])


def variation_verdict(variation: float, profile: DedupProfile) -> str:
    if variation >= profile.meaningful_min:
        return "meaningful"
    if variation > profile.harmless_max:
        return "ambiguous"
    return "harmless"
