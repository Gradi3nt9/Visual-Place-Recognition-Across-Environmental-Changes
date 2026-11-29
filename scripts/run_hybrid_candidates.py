"""Run SIFT + RANSAC once on SALAD's top-K candidates and export candidate features.

  python scripts/run_hybrid_candidates.py --split nordland_val
  python scripts/run_hybrid_candidates.py --split nordland_dev1
  python scripts/run_hybrid_candidates.py --split nordland_full

Reads results/rankings/<split>__salad.json, runs SIFT + Fundamental-Matrix RANSAC (verify_pair)
on the top-K candidates per query (default K = 100), and saves:
  1. results/hybrid_candidates/<split>__top{K}_candidates.json
       Self-contained candidate table with ref_id, salad_score, inliers, num_matches,
       inlier_ratio, verify_s, and per-query stage timings — consumed by adaptive weighting,
       K sweeps, and fixed-weight ablations without re-running RANSAC.
  2. cache/hybrid/<split>__pairs.json
       Shared pair cache consumed directly by scripts/run_hybrid_sweep.py.
  3. results/rankings/<split>__hybrid__K{K}_w1.json
       Standard hybrid (w = 1.0) rankings file ready for scripts/evaluate.py and
       scripts/visualize_retrievals.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm  # noqa: E402

from src.datasets.base import load_split  # noqa: E402
from src.evaluation.recall import evaluate_recall  # noqa: E402
from src.evaluation.runtime import summarize_runtime  # noqa: E402
from src.methods.hybrid import (  # noqa: E402
    fuse_rerank,
    inlier_ratio_from_counts,
    save_hybrid_candidates,
    verify_salad_candidates,
)
from src.methods.sift_ransac import SiftRansacMethod  # noqa: E402
from src.utils.config import load_config, method_config, resolve  # noqa: E402
from src.utils.rankings import load_rankings, save_rankings  # noqa: E402
from src.utils.repro import run_metadata, set_seed  # noqa: E402

PAIR_CACHE_VERSION = 1


def _signature(split_name: str, salad_path: Path, sift_cfg: dict, max_k: int) -> dict:
    """Signature matching scripts/run_hybrid_sweep.py so both scripts share cache/hybrid/<split>__pairs.json."""
    return {
        "version": PAIR_CACHE_VERSION,
        "split": split_name,
        "salad_source": salad_path.name,
        "sift": sift_cfg,
        "max_k": max_k,
    }


def _try_load_pair_cache(cache_path: Path, signature: dict, salad_queries: dict, max_k: int) -> dict | None:
    if not cache_path.exists():
        return None
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    if cached.get("signature") != signature:
        return None
    pairs = cached.get("queries", {})
    ok = all(
        qid in pairs
        and [p[0] for p in pairs[qid]["pairs"]] == [rid for rid, _ in salad_queries[qid]["ranked"][:max_k]]
        for qid in salad_queries
    )
    return pairs if ok else None


def export_split_candidates(
    split_name: str,
    salad_rankings_path: str | Path | None = None,
    k: int | None = None,
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
    force: bool = False,
) -> dict:
    """Compute (or reuse cached) top-K hybrid verification for one split and write all artifacts."""
    cfg = load_config(config_path, overrides or [])
    set_seed(cfg["seed"])
    results_dir = resolve(cfg["results_dir"])
    cache_dir = resolve(cfg["cache_dir"])
    split = load_split(split_name, resolve(cfg["data_root"]))

    salad_path = (
        Path(salad_rankings_path)
        if salad_rankings_path
        else results_dir / "rankings" / f"{split_name}__salad.json"
    )
    salad = load_rankings(salad_path)
    smeta = salad["meta"]
    if smeta.get("method") != "salad":
        raise ValueError(f"{salad_path} is not a SALAD rankings file (method={smeta.get('method')!r})")
    if smeta.get("split") != split_name:
        raise ValueError(f"{salad_path} was made on split {smeta.get('split')!r}, not {split_name!r}")
    if smeta.get("limit"):
        raise ValueError(f"{salad_path} was produced with --limit and is incomplete")
    if set(salad["queries"]) != {q.image_id for q in split.queries}:
        raise ValueError(f"{salad_path} does not cover the same queries as split {split_name}")

    max_k = int(k if k is not None else cfg["top_k"])
    if max_k < 1 or max_k > int(smeta["top_k"]) or max_k > int(cfg["top_k"]):
        raise ValueError(
            f"k={max_k} must be in [1, min(salad top_k={smeta['top_k']}, config top_k={cfg['top_k']})]"
        )

    hcfg = method_config(cfg, "hybrid")
    sift_cfg = hcfg["sift"]
    norm = hcfg["norm"]
    signature = _signature(split_name, salad_path, sift_cfg, max_k)
    pair_cache_path = cache_dir / "hybrid" / f"{split_name}__pairs.json"

    cached_pairs = None if force else _try_load_pair_cache(pair_cache_path, signature, salad["queries"], max_k)

    if cached_pairs is not None:
        print(f"reusing cached pairs: {pair_cache_path}")
        sift_stats = {"references": len(split.references), "reused_pair_cache": True}
        sift_index_s = 0.0
        pairs_by_qid = cached_pairs
    else:
        sift = SiftRansacMethod(sift_cfg, cache_dir)
        t0 = time.perf_counter()
        sift_stats = sift.index(split.references)
        sift_index_s = time.perf_counter() - t0
        ref_features_by_id = {
            r.image_id: sift.ref_features[i] for i, r in enumerate(split.references)
        }

        pairs_by_qid = {}
        for query in tqdm(split.queries, desc=f"SIFT+RANSAC top-{max_k} on {split_name}"):
            qid = query.image_id
            salad_ranked = [(rid, float(s)) for rid, s in salad["queries"][qid]["ranked"]]
            t0 = time.perf_counter()
            q_feats = sift._extract(query.path)
            extract_s = time.perf_counter() - t0

            cands = verify_salad_candidates(
                q_feats,
                salad_ranked,
                ref_features_by_id,
                sift_cfg,
                max_k=max_k,
                matcher=sift.matcher,
            )
            pairs_by_qid[qid] = {
                "extract": extract_s,
                "pairs": [
                    [c["ref_id"], c["inliers"], c["num_matches"], c["verify_s"]]
                    for c in cands
                ],
            }

        pair_cache_path.parent.mkdir(parents=True, exist_ok=True)
        pair_cache_path.write_text(
            json.dumps({"signature": signature, "queries": pairs_by_qid}),
            encoding="utf-8",
        )
        print(f"saved pair cache -> {pair_cache_path}")

    # Build self-contained candidate dictionary + standard hybrid (K=max_k, w=1.0) rankings
    candidates_queries: dict[str, dict] = {}
    hybrid_rankings_out: dict[str, dict] = {}

    for query in split.queries:
        qid = query.image_id
        entry = salad["queries"][qid]
        salad_ranked = [(rid, float(s)) for rid, s in entry["ranked"]]
        st = entry["timings"]
        p_entry = pairs_by_qid[qid]

        cands_list: list[dict] = []
        inliers_list: list[int] = []
        for (rid, salad_score), pair_row in zip(salad_ranked[:max_k], p_entry["pairs"]):
            _, inliers, n_matches, verify_s = pair_row[:4]
            inliers_i = int(inliers)
            matches_i = int(n_matches)
            inliers_list.append(inliers_i)
            cands_list.append({
                "ref_id": rid,
                "salad_score": float(salad_score),
                "inliers": inliers_i,
                "num_matches": matches_i,
                "inlier_ratio": inlier_ratio_from_counts(inliers_i, matches_i),
                "verify_s": float(verify_s),
            })

        verify_total_s = sum(c["verify_s"] for c in cands_list)
        candidates_queries[qid] = {
            "timings": {
                "salad_extract": float(st.get("extract", 0.0)),
                "salad_search": float(st.get("search", 0.0)),
                "sift_extract": float(p_entry["extract"]),
                "verify_total": float(verify_total_s),
            },
            "candidates": cands_list,
        }

        t0 = time.perf_counter()
        ranked = fuse_rerank(salad_ranked, inliers_list, weight=1.0, norm=norm)
        fuse_s = time.perf_counter() - t0
        hybrid_rankings_out[qid] = {
            "ranked": [[rid, float(s)] for rid, s in ranked],
            "timings": {
                "extract": float(st.get("extract", 0.0)) + float(p_entry["extract"]),
                "search": float(st.get("search", 0.0)) + fuse_s,
                "verify": float(verify_total_s),
            },
        }

    salad_machine = f"{smeta.get('host', '?')} ({smeta.get('cuda') or 'CPU'})"
    common_repro = run_metadata()

    cand_meta = {
        "split": split_name,
        "split_counts": split.meta.get("counts"),
        "k": max_k,
        "top_k": int(smeta["top_k"]),
        "salad_source": salad_path.name,
        "salad_timings_machine": salad_machine,
        "salad_index_seconds": float(smeta.get("index_seconds", 0.0)),
        "sift_config": sift_cfg,
        "sift_index_seconds": sift_index_s,
        "sift_index_stats": sift_stats,
        "overrides": overrides or [],
        **common_repro,
    }
    cand_path = save_hybrid_candidates(
        results_dir / "hybrid_candidates" / f"{split_name}__top{max_k}_candidates.json",
        cand_meta,
        candidates_queries,
    )

    rank_meta = {
        "method": "hybrid",
        "method_config": {
            "k": max_k,
            "weight": 1.0,
            "norm": norm,
            "sift": sift_cfg,
            "salad_source": salad_path.name,
        },
        "split": split_name,
        "split_counts": split.meta.get("counts"),
        "top_k": int(smeta["top_k"]),
        "index_seconds": float(smeta.get("index_seconds", 0.0)) + sift_index_s,
        "index_stats": {"salad": smeta.get("index_stats"), "sift": sift_stats},
        "salad_timings_machine": salad_machine,
        "overrides": overrides or [],
        "limit": None,
        **common_repro,
    }
    rank_path = save_rankings(
        results_dir / "rankings" / f"{split_name}__hybrid__K{max_k}_w1.json",
        rank_meta,
        hybrid_rankings_out,
    )

    ref_ids = {r.image_id for r in split.references}
    salad_ev = evaluate_recall(salad["queries"], split.ground_truth, cfg["recall_ks"], ref_ids)
    hyb_ev = evaluate_recall(hybrid_rankings_out, split.ground_truth, cfg["recall_ks"], ref_ids)
    hyb_rt = summarize_runtime(hybrid_rankings_out)

    print(f"saved candidates -> {cand_path}")
    print(f"saved rankings   -> {rank_path}")
    print(
        f"[{split_name}] SALAD R@1={100*salad_ev['recall'][1]:.2f}% R@5={100*salad_ev['recall'][5]:.2f}% | "
        f"Hybrid(K={max_k}, w=1) R@1={100*hyb_ev['recall'][1]:.2f}% R@5={100*hyb_ev['recall'][5]:.2f}% | "
        f"extract={1000*hyb_rt['extract']['mean']:.1f}ms verify={1000*hyb_rt['verify']['mean']:.1f}ms "
        f"search={1000*hyb_rt['search']['mean']:.1f}ms total={1000*hyb_rt['total']['mean']:.1f}ms"
    )
    return {
        "candidates_path": cand_path,
        "pair_cache_path": pair_cache_path,
        "rankings_path": rank_path,
        "salad_recall": salad_ev["recall"],
        "hybrid_recall": hyb_ev["recall"],
        "hybrid_runtime": hyb_rt,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--salad-rankings", default=None,
                    help="SALAD rankings file (default: results/rankings/<split>__salad.json)")
    ap.add_argument("--k", type=int, default=None, help="top-K candidates to verify (default: config top_k = 100)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")
    ap.add_argument("--force", action="store_true", help="recompute RANSAC pairs even if cached")
    args = ap.parse_args()

    try:
        export_split_candidates(
            split_name=args.split,
            salad_rankings_path=args.salad_rankings,
            k=args.k,
            config_path=args.config,
            overrides=args.set,
            force=args.force,
        )
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
