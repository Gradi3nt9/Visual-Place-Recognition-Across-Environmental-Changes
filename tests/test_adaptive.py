"""Synthetic scientific-behavior checks; no dataset, torch or geometry needed."""
import math
import pytest
from src.methods.adaptive import AdaptiveConfig, CandidateEvidence, confidence_weight, rerank_candidates


def config(**changes):
    values = dict(mode="threshold", confidence="inliers", threshold=10,
                  scale=2, max_weight=1, k=2)
    return AdaptiveConfig(**(values | changes))


def test_threshold_uses_geometry_only_when_confident():
    candidates = [CandidateEvidence("a", .9, 0, 0), CandidateEvidence("b", .8, 20, .5)]
    assert rerank_candidates(candidates, config())[0][0] == "b"
    assert rerank_candidates(candidates, config(threshold=21))[0][0] == "a"
    assert rerank_candidates(candidates, config(max_weight=0))[0][0] == "a"


def test_failed_or_equal_geometry_preserves_salad_and_ties():
    for count, ratio in ((0, 0), (20, .5)):
        candidates = [CandidateEvidence("a", .9, count, ratio), CandidateEvidence("b", .8, count, ratio)]
        assert rerank_candidates(candidates, config()) == [("a", 1.0), ("b", 0.0)]
    candidates = [CandidateEvidence("a", .8, 0, 0), CandidateEvidence("b", .8, 0, 0)]
    assert [r for r, _ in rerank_candidates(candidates, config())] == ["a", "b"]


def test_sigmoid_is_monotone_bounded_and_stable():
    cfg = config(mode="sigmoid", max_weight=.8)
    weights = [confidence_weight(x, cfg) for x in (0, 1, 10, 20, 1e20)]
    assert weights == sorted(weights)
    assert weights[0] == 0 and weights[2] == pytest.approx(.4)
    assert all(math.isfinite(w) and 0 <= w <= .8 for w in weights)
    assert confidence_weight(1, config(mode="sigmoid", threshold=1e20)) == 0


def test_ratio_confidence_and_input_validation():
    candidates = [CandidateEvidence("a", .9, 20, .2), CandidateEvidence("b", .8, 10, .8)]
    cfg = config(confidence="inlier_ratio", geometry="inlier_ratio", threshold=.5)
    assert rerank_candidates(candidates, cfg)[0][0] == "b"
    with pytest.raises(ValueError):
        CandidateEvidence("bad", float("nan"), 0, 0)
    with pytest.raises(ValueError):
        CandidateEvidence("bad", .5, 0, .5)
    with pytest.raises(ValueError):
        rerank_candidates(candidates[:1], cfg)
    with pytest.raises(ValueError):
        rerank_candidates(list(reversed(candidates)), cfg)
    with pytest.raises(ValueError):
        rerank_candidates([candidates[0], candidates[0]], cfg)
    with pytest.raises(ValueError):
        config(scale=0)
