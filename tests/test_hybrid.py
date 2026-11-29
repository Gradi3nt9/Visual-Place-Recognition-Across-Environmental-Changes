"""Tests for the standard hybrid and fixed-weight fusion (src/methods/hybrid.py). Synthetic, no GPU/data."""
import numpy as np
import pytest

from src.datasets.base import ImageRecord
from src.methods.hybrid import (
    HEAD_OFFSET,
    HybridMethod,
    fuse_rerank,
    inlier_ratio_from_counts,
    load_hybrid_candidates,
    minmax,
    save_hybrid_candidates,
    verify_salad_candidates,
)
from src.methods.sift_ransac import verify_pair


def _salad(n, seed=0):
    """A SALAD-style ranking: distinct cosine scores, best first."""
    rng = np.random.default_rng(seed)
    scores = np.sort(rng.uniform(0.0, 1.0, size=n))[::-1]
    return [(f"ref_{i:03d}", float(s)) for i, s in enumerate(scores)]


def _ids(ranked):
    return [rid for rid, _ in ranked]


def test_minmax_range_and_constant_pool():
    assert minmax([2.0, 4.0, 6.0]).tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert minmax([3.0, 3.0, 3.0]).tolist() == [0.0, 0.0, 0.0]  # no divide-by-zero
    assert minmax([]).size == 0


def test_w0_gives_salad_order_for_any_k():
    salad = _salad(30, seed=1)
    rng = np.random.default_rng(2)
    for k in (1, 5, 12, 30):
        inliers = rng.integers(0, 50, size=k)
        out = fuse_rerank(salad, inliers, weight=0.0)
        assert _ids(out) == _ids(salad), f"w=0 changed the order at K={k}"


def test_k1_gives_salad_order_for_any_weight():
    salad = _salad(20, seed=3)
    for w in (0.0, 0.5, 1.0):
        assert _ids(fuse_rerank(salad, [7], weight=w)) == _ids(salad)


def test_top_n_set_unchanged_for_n_at_least_k():
    # Reranking the top K cannot change which images are in the top N for any N >= K.
    salad = _salad(40, seed=4)
    rng = np.random.default_rng(5)
    for k in (3, 10, 25):
        inliers = rng.integers(0, 60, size=k)
        for w in (0.25, 1.0):
            out = _ids(fuse_rerank(salad, inliers, weight=w))
            for n in range(k, len(salad) + 1):
                assert set(out[:n]) == set(_ids(salad)[:n])


def test_w1_orders_head_by_inliers_with_salad_tiebreak():
    salad = [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6), ("e", 0.5)]
    inliers = [10, 40, 40, 5]  # ties between b and c must fall back to SALAD order
    out = fuse_rerank(salad, inliers, weight=1.0)
    assert _ids(out)[:4] == ["b", "c", "a", "d"]
    assert _ids(out)[4:] == ["e"]  # tail below K keeps SALAD order


def test_output_sorted_unique_and_full_length():
    salad = _salad(50, seed=6)
    rng = np.random.default_rng(7)
    for w in (0.0, 0.3, 0.7, 1.0):
        out = fuse_rerank(salad, rng.integers(0, 30, size=15), weight=w)
        scores = [s for _, s in out]
        ids = _ids(out)
        assert len(out) == len(salad)
        assert len(set(ids)) == len(ids)
        assert all(a >= b for a, b in zip(scores, scores[1:]))


def test_reranked_head_sits_above_tail():
    salad = _salad(10, seed=8)
    out = fuse_rerank(salad, [1, 2, 3], weight=1.0)
    head_scores = [s for _, s in out[:3]]
    assert min(head_scores) >= HEAD_OFFSET
    assert max(s for _, s in out[3:]) <= 1.0


def test_constant_pool_is_deterministic_and_finite():
    salad = [("a", 0.5), ("b", 0.5), ("c", 0.5)]  # identical cosines and inliers
    out = fuse_rerank(salad, [0, 0, 0], weight=0.5)
    assert _ids(out) == ["a", "b", "c"]
    assert all(np.isfinite(s) for _, s in out)


def test_invalid_arguments_raise():
    salad = _salad(5)
    with pytest.raises(ValueError, match="weight"):
        fuse_rerank(salad, [1], weight=1.5)
    with pytest.raises(ValueError, match="norm"):
        fuse_rerank(salad, [1], weight=0.5, norm="zscore")
    with pytest.raises(ValueError, match="more inlier values"):
        fuse_rerank(salad, [1] * 6, weight=0.5)


def _points(n, rng):
    xy = rng.uniform(0, 200, size=(n, 2)).astype(np.float32)
    descs = rng.uniform(0, 255, size=(n, 128)).astype(np.float32)
    return xy, descs


def test_hybrid_retrieve_matches_fuse_rerank_on_same_pairs(tmp_path):
    """HybridMethod.retrieve must equal fuse_rerank applied to verify_pair results for its top-K."""
    rng = np.random.default_rng(10)
    n_refs, k, w = 8, 4, 0.6
    cfg = {
        "k": k, "weight": w, "norm": "minmax",
        "salad": {"hub_repo": "unused", "hub_entry": "unused", "image_size": [322, 322],
                  "normalize_mean": [0.5] * 3, "normalize_std": [0.5] * 3, "batch_size": 8,
                  "device": "cpu", "similarity": "cosine"},
        "sift": {"knn_k": 2, "ratio_test": 0.75, "geometric_model": "fundamental",
                 "ransac_reproj_threshold": 3.0, "ransac_confidence": 0.99, "min_matches": 8,
                 "score": "inlier_count", "max_image_side": None},
    }
    method = HybridMethod(cfg, cache_dir=tmp_path)
    refs = [ImageRecord(f"ref_{i:03d}", i, f"r{i}.jpg") for i in range(n_refs)]

    # Fake SALAD state: normalized random descriptors, ranking = dot product with the query.
    ref_desc = rng.normal(size=(n_refs, 16))
    ref_desc /= np.linalg.norm(ref_desc, axis=1, keepdims=True)
    q_desc = ref_desc[3] + 0.05 * rng.normal(size=16)
    q_desc /= np.linalg.norm(q_desc)
    method.salad.ref_matrix = ref_desc.astype(np.float32)
    method.salad.ref_ids = [r.image_id for r in refs]
    method.salad._encode = lambda records: q_desc[None, :].astype(np.float32)

    # Fake SIFT state: query features and per-reference features.
    q_feats = _points(40, rng)
    ref_feats = [_points(40, rng) for _ in range(n_refs)]
    ref_feats[3] = q_feats  # make the true match verifiable
    method.sift.ref_features = ref_feats
    method.sift.config = cfg["sift"]
    method.sift._extract = lambda path: q_feats
    method._ref_index = {r.image_id: i for i, r in enumerate(refs)}

    query = ImageRecord("query_0", 0, "q.jpg")
    result = method.retrieve(query, top_k=n_refs)

    order = np.argsort(-(method.salad.ref_matrix @ q_desc.astype(np.float32)), kind="stable")
    salad_ranked = [(refs[i].image_id, float((method.salad.ref_matrix @ q_desc.astype(np.float32))[i]))
                    for i in order]
    inliers = [verify_pair(q_feats, ref_feats[method._ref_index[rid]], cfg["sift"])[1]
               for rid, _ in salad_ranked[:k]]
    expected = fuse_rerank(salad_ranked, inliers, w)
    assert _ids(result.ranked) == _ids(expected)
    assert set(result.timings) == {"extract", "search", "verify"}


def test_inlier_ratio_from_counts():
    assert inlier_ratio_from_counts(15, 30) == pytest.approx(0.5)
    assert inlier_ratio_from_counts(0, 20) == 0.0
    assert inlier_ratio_from_counts(0, 0) == 0.0
    assert inlier_ratio_from_counts(5, 0) == 0.0


def test_verify_salad_candidates_and_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    sift_cfg = {
        "knn_k": 2, "ratio_test": 0.75, "geometric_model": "fundamental",
        "ransac_reproj_threshold": 3.0, "ransac_confidence": 0.99, "min_matches": 8,
        "score": "inlier_count", "max_image_side": None,
    }
    q_feats = _points(45, rng)
    ref_by_id = {
        "ref_000": _points(3, rng),   # < min_matches -> 0 matches, 0 inliers, 0.0 ratio
        "ref_001": q_feats,           # identical features -> strong inliers & positive ratio
        "ref_002": _points(45, rng),
    }
    salad_ranked = [("ref_000", 0.91), ("ref_001", 0.85), ("ref_002", 0.72)]

    cands = verify_salad_candidates(q_feats, salad_ranked, ref_by_id, sift_cfg, max_k=2)
    assert len(cands) == 2
    assert cands[0]["ref_id"] == "ref_000"
    assert cands[0]["salad_score"] == pytest.approx(0.91)
    assert cands[0]["inliers"] == 0
    assert cands[0]["num_matches"] == 0
    assert cands[0]["inlier_ratio"] == 0.0
    assert cands[0]["verify_s"] >= 0.0

    assert cands[1]["ref_id"] == "ref_001"
    assert cands[1]["inliers"] > 0
    assert cands[1]["num_matches"] >= cands[1]["inliers"]
    assert cands[1]["inlier_ratio"] == pytest.approx(cands[1]["inliers"] / cands[1]["num_matches"])

    out_path = save_hybrid_candidates(
        tmp_path / "cands.json",
        meta={"split": "toy", "k": 2},
        queries={"q0": {"timings": {"sift_extract": 0.01}, "candidates": cands}},
    )
    loaded = load_hybrid_candidates(out_path)
    assert loaded["meta"]["split"] == "toy"
    assert loaded["queries"]["q0"]["candidates"][1]["ref_id"] == "ref_001"

    # Unsorted salad_score must fail validation
    bad_cands = [dict(cands[1], salad_score=0.5), dict(cands[0], salad_score=0.9)]
    bad_path = save_hybrid_candidates(tmp_path / "bad.json", meta={}, queries={"q0": {"candidates": bad_cands}})
    with pytest.raises(ValueError, match="sorted"):
        load_hybrid_candidates(bad_path)


def test_shared_pair_cache_with_sweep(tmp_path):
    """Cache written by run_hybrid_candidates is accepted without recomputation by run_hybrid_sweep.compute_pairs."""
    import json
    from scripts.run_hybrid_candidates import _signature as cand_sig
    from scripts.run_hybrid_sweep import _signature as sweep_sig, compute_pairs

    sift_cfg = {"knn_k": 2, "ratio_test": 0.75}
    salad_path = tmp_path / "toy__salad.json"
    sig1 = cand_sig("toy", salad_path, sift_cfg, max_k=2)
    sig2 = sweep_sig("toy", salad_path, sift_cfg, max_k=2)
    assert sig1 == sig2

    cache_path = tmp_path / "toy__pairs.json"
    salad_queries = {"q0": {"ranked": [["r0", 0.9], ["r1", 0.8], ["r2", 0.7]]}}
    cached_queries = {"q0": {"extract": 0.02, "pairs": [["r0", 12, 20, 0.002], ["r1", 4, 10, 0.002]]}}
    cache_path.write_text(json.dumps({"signature": sig1, "queries": cached_queries}), encoding="utf-8")

    # Pass sift=None: if compute_pairs tried to recompute instead of hitting cache, it would crash on sift.matcher.
    loaded_pairs = compute_pairs(None, salad_queries, None, 2, sift_cfg, cache_path, sig2)
    assert loaded_pairs == cached_queries


