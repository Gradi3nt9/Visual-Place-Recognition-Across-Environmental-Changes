"""Offline adaptive scoring of saved geometric evidence; no inference or RANSAC.

Experimental choices here are provisional until coordinated with the hybrid team.
Input candidates must be in SALAD order. No ground truth is used by these functions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class CandidateEvidence:
    reference_id: str
    salad_score: float
    inliers: int
    inlier_ratio: float

    def __post_init__(self):
        if not self.reference_id or not math.isfinite(self.salad_score):
            raise ValueError("Candidate needs an ID and a finite SALAD score")
        if isinstance(self.inliers, bool) or not isinstance(self.inliers, int) or self.inliers < 0:
            raise ValueError("inliers must be a nonnegative integer")
        if not math.isfinite(self.inlier_ratio) or not 0 <= self.inlier_ratio <= 1:
            raise ValueError("inlier_ratio must be finite and between 0 and 1")
        if self.inliers == 0 and self.inlier_ratio != 0:
            raise ValueError("Zero inliers must have zero inlier ratio")


@dataclass(frozen=True)
class AdaptiveConfig:
    # Required fields avoid treating untuned values as a selected experiment.
    mode: str
    confidence: str
    threshold: float
    scale: float
    max_weight: float
    k: int
    geometry: str = "inliers"

    def __post_init__(self):
        if self.mode not in ("threshold", "sigmoid"):
            raise ValueError("mode must be threshold or sigmoid")
        if self.confidence not in ("inliers", "inlier_ratio") or self.geometry not in ("inliers", "inlier_ratio"):
            raise ValueError("confidence/geometry must be inliers or inlier_ratio")
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if self.confidence == "inlier_ratio" and self.threshold > 1:
            raise ValueError("Ratio threshold must be <= 1")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be finite and positive")
        if not math.isfinite(self.max_weight) or not 0 <= self.max_weight <= 1:
            raise ValueError("max_weight must be between 0 and 1")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise ValueError("k must be a positive integer")


def confidence_weight(confidence: float, config: AdaptiveConfig) -> float:
    """One weight per QUERY, using the best candidate's geometric confidence."""
    if not math.isfinite(confidence) or confidence < 0:
        raise ValueError("confidence must be finite and nonnegative")
    if confidence == 0:
        return 0.0
    if config.mode == "threshold":
        return config.max_weight if confidence >= config.threshold else 0.0
    x = (confidence - config.threshold) / config.scale
    # Stable sigmoid even for extreme inlier counts or very small scales.
    sigmoid = 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))
    return config.max_weight * sigmoid


def _minmax(values: list[float]) -> list[float]:
    low, high = min(values), max(values)
    return [(v - low) / (high - low) for v in values] if high > low else [0.0] * len(values)


def rerank_candidates(candidates: Sequence[CandidateEvidence], config: AdaptiveConfig) -> list[tuple[str, float]]:
    """Rerank exactly the supplied top-K prefix; callers handle any remaining tail.

    Scores use per-query min-max normalization of both signals. A shared query
    weight avoids changing a candidate's SALAD coefficient independently of its
    peers. Equal geometric evidence falls back to normalized SALAD ranking.
    """
    if len(candidates) != config.k:
        raise ValueError("Supply exactly k candidates; do not silently truncate evidence")
    if len({c.reference_id for c in candidates}) != len(candidates):
        raise ValueError("Duplicate reference IDs")
    if any(a.salad_score < b.salad_score for a, b in zip(candidates, candidates[1:])):
        raise ValueError("Candidates must be in descending SALAD order")
    global_scores = _minmax([c.salad_score for c in candidates])
    geometry = [float(getattr(c, config.geometry)) for c in candidates]
    weight = confidence_weight(max(float(getattr(c, config.confidence)) for c in candidates), config)
    if min(geometry) == max(geometry):
        weight = 0.0
    geometric_scores = _minmax(geometry)
    scored = [(c.reference_id, (1 - weight) * g + weight * local)
              for c, g, local in zip(candidates, global_scores, geometric_scores)]
    # Python's stable sort retains SALAD order for ties.
    return sorted(scored, key=lambda item: item[1], reverse=True)
