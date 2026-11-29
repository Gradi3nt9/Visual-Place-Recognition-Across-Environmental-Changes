"""Standard hybrid (handoff Method C) and fixed-weight fusion (ablation).  [post-midterm]

SALAD ranks the whole database. The top-K candidates are then verified with SIFT + kNN + Lowe ratio +
fundamental-matrix RANSAC, and the head of the list is re-ordered by a fused score:

    final = (1 - w) * minmax(SALAD cosine) + w * minmax(RANSAC inliers)      over the K candidates

  w = 1  -> standard hybrid (pure geometric rerank, SALAD order breaks ties)
  w = 0  -> SALAD order (identical ranking)
  K = 1  -> SALAD order (only one candidate to reorder)

Candidates ranked below K keep SALAD order and sit below the reranked head, so every query still gets
a full top_k list and Recall@N for N >= K is the same set as SALAD's. Hybrid cannot retrieve a correct
image that SALAD ranked below K; that bounds what reranking can do.

Score convention: head scores are HEAD_OFFSET + fused score (in [HEAD_OFFSET, HEAD_OFFSET + 1]), tail
scores are the raw SALAD cosine values (<= 1). This keeps the rankings file sorted best-first.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from ..datasets.base import ImageRecord
from ..utils.timing import StageTimer
from .base import RetrievalMethod, RetrievalResult
from .salad import SaladMethod
from .sift_ransac import SiftRansacMethod, verify_pair

HEAD_OFFSET = 2.0  # > any SALAD cosine (<= 1), so reranked candidates always precede the tail
NORMS = ("minmax",)
CANDIDATES_SCHEMA_VERSION = 1


def inlier_ratio_from_counts(inliers: int, num_matches: int) -> float:
    """RANSAC inlier ratio in [0, 1]. Returns 0.0 safely when num_matches <= 0."""
    if num_matches <= 0 or inliers <= 0:
        return 0.0
    return float(inliers) / float(num_matches)


def verify_salad_candidates(
    q_feats: tuple[np.ndarray, np.ndarray],
    salad_ranked: Sequence[tuple[str, float]],
    ref_features_by_id: dict[str, tuple[np.ndarray, np.ndarray]],
    sift_cfg: dict,
    max_k: int,
    matcher=None,
) -> list[dict]:
    """Run SIFT + Fundamental-Matrix RANSAC on the first max_k SALAD candidates.

    Returns one dict per verified candidate (in SALAD order) with:
      ref_id, salad_score, inliers, num_matches, inlier_ratio, verify_s.
    """
    candidates: list[dict] = []
    for rid, salad_score in salad_ranked[:max_k]:
        t0 = time.perf_counter()
        _, inliers, n_matches = verify_pair(
            q_feats,
            ref_features_by_id[rid],
            sift_cfg,
            matcher=matcher,
        )
        verify_s = time.perf_counter() - t0
        inliers_i = int(inliers)
        matches_i = int(n_matches)
        candidates.append({
            "ref_id": rid,
            "salad_score": float(salad_score),
            "inliers": inliers_i,
            "num_matches": matches_i,
            "inlier_ratio": inlier_ratio_from_counts(inliers_i, matches_i),
            "verify_s": float(verify_s),
        })
    return candidates


def save_hybrid_candidates(path: str | Path, meta: dict, queries: dict[str, dict]) -> Path:
    """Write per-query top-K hybrid candidate features for downstream rescoring/adaptive weighting."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": CANDIDATES_SCHEMA_VERSION, "meta": meta, "queries": queries}
    out.write_text(json.dumps(payload), encoding="utf-8")
    return out


def load_hybrid_candidates(path: str | Path) -> dict:
    """Load and validate a saved hybrid top-K candidates file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "meta" not in payload or "queries" not in payload:
        raise ValueError(f"{path}: expected object with 'meta' and 'queries'")
    for qid, entry in payload["queries"].items():
        cands = entry.get("candidates")
        if not isinstance(cands, list):
            raise ValueError(f"{path}: query {qid} missing 'candidates' list")
        scores = [float(c["salad_score"]) for c in cands]
        if any(not np.isfinite(s) for s in scores):
            raise ValueError(f"{path}: query {qid} has non-finite salad_score")
        if any(a < b for a, b in zip(scores, scores[1:])):
            raise ValueError(f"{path}: query {qid} candidates are not sorted by descending salad_score")
        for c in cands:
            inliers = int(c["inliers"])
            n_matches = int(c["num_matches"])
            ratio = float(c["inlier_ratio"])
            verify_s = float(c["verify_s"])
            if inliers < 0 or n_matches < 0 or inliers > n_matches and n_matches > 0:
                raise ValueError(f"{path}: query {qid} has invalid counts inliers={inliers}, num_matches={n_matches}")
            if not np.isfinite(ratio) or not 0.0 <= ratio <= 1.0 + 1e-9:
                raise ValueError(f"{path}: query {qid} has invalid inlier_ratio={ratio}")
            if not np.isfinite(verify_s) or verify_s < 0.0:
                raise ValueError(f"{path}: query {qid} has invalid verify_s={verify_s}")
    return payload


def minmax(values: Sequence[float]) -> np.ndarray:
    """Scale to [0, 1] over the candidate pool. A constant pool maps to all zeros (no NaN)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return v
    lo, hi = float(v.min()), float(v.max())
    if hi - lo <= 0.0:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def fuse_rerank(
    salad_ranked: Sequence[tuple[str, float]],
    inliers: Sequence[float],
    weight: float,
    norm: str = "minmax",
) -> list[tuple[str, float]]:
    """Re-order the first K = len(inliers) SALAD candidates by the fused score.

    salad_ranked: full SALAD ranking [(ref_id, cosine)], best first.
    inliers:      RANSAC inlier count for each of the first K candidates, in SALAD order.
    weight:       w in [0, 1]; weight on the geometric score.
    Returns a best-first list of the same length as salad_ranked.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    k = len(inliers)
    if k > len(salad_ranked):
        raise ValueError("more inlier values than SALAD candidates")
    if k == 0:
        return [(rid, float(s)) for rid, s in salad_ranked]

    head = list(salad_ranked[:k])
    g_norm = minmax([s for _, s in head])
    geo_norm = minmax(inliers)
    final = (1.0 - weight) * g_norm + weight * geo_norm

    # Ties in the fused score fall back to SALAD rank (index in `head`), so the output is deterministic.
    order = sorted(range(k), key=lambda i: (-final[i], i))
    reranked = [(head[i][0], HEAD_OFFSET + float(final[i])) for i in order]
    tail = [(rid, float(s)) for rid, s in salad_ranked[k:]]
    return reranked + tail


class HybridMethod(RetrievalMethod):
    """Live hybrid retrieval: SALAD for the global ranking, SIFT + RANSAC for the top-K rerank.

    Config keys: k (int >= 1), weight (float in [0, 1]), norm ("minmax"),
    salad: the methods.salad config section, sift: the methods.sift_ransac config section.
    The sweep script (scripts/run_hybrid_sweep.py) produces the same rankings offline from cached pairs.
    """

    name = "hybrid"

    def __init__(self, config: dict, cache_dir: Path):
        super().__init__(config, cache_dir)
        self.k = int(config["k"])
        if self.k < 1:
            raise ValueError("hybrid k must be >= 1")
        self.weight = float(config["weight"])
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError("hybrid weight must be in [0, 1]")
        self.norm = config.get("norm", "minmax")
        if self.norm not in NORMS:
            raise ValueError(f"hybrid norm must be one of {NORMS}")
        self.salad = SaladMethod(config["salad"], cache_dir)
        self.sift = SiftRansacMethod(config["sift"], cache_dir)
        self._ref_index: dict[str, int] = {}

    def index(self, references: Sequence[ImageRecord]) -> dict:
        salad_stats = self.salad.index(references)
        sift_stats = self.sift.index(references)
        self._ref_index = {r.image_id: i for i, r in enumerate(references)}
        return {"salad": salad_stats, "sift": sift_stats}

    def retrieve(self, query: ImageRecord, top_k: int) -> RetrievalResult:
        if not hasattr(self.salad, "ref_matrix") or not self.sift.ref_features:
            raise RuntimeError("Must call HybridMethod.index() before retrieve()")
        if top_k < 1:
            raise ValueError("top_k must be positive")

        timer = StageTimer()
        # extract: SALAD query descriptor + SIFT query features (both computed online, never cached)
        with timer.stage("extract"):
            descriptor = self.salad._encode([query])[0]
            q_feats = self.sift._extract(query.path)

        # search: SALAD similarity ranking
        with timer.stage("search"):
            scores = self.salad.ref_matrix @ descriptor
            order = np.argsort(-scores, kind="stable")[:top_k]
            salad_ranked = [(self.salad.ref_ids[i], float(scores[i])) for i in order]

        # verify: geometric verification on the top-K candidates only
        k = min(self.k, len(salad_ranked))
        inliers: list[int] = []
        with timer.stage("verify"):
            for ref_id, _ in salad_ranked[:k]:
                ref_feats = self.sift.ref_features[self._ref_index[ref_id]]
                _, n_inliers, _ = verify_pair(q_feats, ref_feats, self.sift.config,
                                              matcher=self.sift.matcher)
                inliers.append(n_inliers)

        # search (fusion is cheap; its time is added to the same stage)
        with timer.stage("search"):
            ranked = fuse_rerank(salad_ranked, inliers, self.weight, self.norm)

        return RetrievalResult(ranked, timer.timings)
