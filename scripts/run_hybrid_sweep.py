"""K x w sweep for the standard hybrid and fixed-weight ablations (post-midterm).

  python scripts/run_hybrid_sweep.py --split nordland_val
  python scripts/run_hybrid_sweep.py --split nordland_dev1 --salad-rankings results/rankings/nordland_dev1__salad.json

Why a separate script: running run_retrieval.py once per (K, w) would redo SALAD and RANSAC ~35 times.
Instead this script:
  1. reads the SALAD rankings file (same SALAD run the midterm numbers came from);
  2. runs SIFT + RANSAC once on each query's top max(K) SALAD candidates, caching the pair results in
     cache/hybrid/<split>__pairs.json (reruns and new w values are then free);
  3. writes one rankings file per (K, w) with fuse_rerank (same function HybridMethod uses).

Timings per query: extract = SALAD query + SIFT query features (from the SALAD file + measured SIFT),
search = SALAD search + fusion, verify = sum of the RANSAC times for the first K candidates.
Those SALAD timings were measured on a different machine (Colab T4), so the hybrid rows carry that caveat.

Outputs:
  results/rankings/<split>__hybrid__K{K}_w{w}.json
  results/tables/<split>__hybrid_sweep.{md,csv}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm  # noqa: E402

from src.datasets.base import load_split  # noqa: E402
from src.evaluation.recall import evaluate_recall  # noqa: E402
from src.methods.hybrid import fuse_rerank  # noqa: E402
from src.methods.sift_ransac import SiftRansacMethod, verify_pair  # noqa: E402
from src.utils.config import load_config, method_config, resolve  # noqa: E402
from src.utils.rankings import load_rankings, save_rankings  # noqa: E402
from src.utils.repro import run_metadata, set_seed  # noqa: E402

PAIR_CACHE_VERSION = 1


def _signature(split_name: str, salad_path: Path, sift_cfg: dict, max_k: int) -> dict:
    """What the cached pairs depend on. A mismatch forces recomputation."""
    return {"version": PAIR_CACHE_VERSION, "split": split_name, "salad_source": salad_path.name,
            "sift": sift_cfg, "max_k": max_k}


def compute_pairs(split, salad_queries, sift: SiftRansacMethod, max_k: int, sift_cfg: dict,
                  cache_path: Path, signature: dict) -> dict:
    """Return {qid: {"extract": s, "pairs": [[ref_id, inliers, num_matches, verify_s], ...]}}.

    Loads the cache when the signature and candidate lists match; otherwise runs RANSAC and saves.
    """
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("signature") == signature:
            pairs = cached["queries"]
            ok = all(
                qid in pairs and [p[0] for p in pairs[qid]["pairs"]]
                == [rid for rid, _ in salad_queries[qid]["ranked"][:max_k]]
                for qid in salad_queries
            )
            if ok:
                print(f"using cached pairs: {cache_path}")
                return pairs
            print("cached pairs do not match the SALAD candidates; recomputing")

    ref_index = {r.image_id: i for i, r in enumerate(split.references)}
    matcher = sift.matcher
    out: dict[str, dict] = {}
    for query in tqdm(split.queries, desc="SIFT+RANSAC on SALAD top-K"):
        qid = query.image_id
        candidates = salad_queries[qid]["ranked"][:max_k]
        t0 = time.perf_counter()
        q_feats = sift._extract(query.path)
        extract_s = time.perf_counter() - t0
        pairs = []
        for rid, _ in candidates:
            t0 = time.perf_counter()
            _, inliers, n_matches = verify_pair(q_feats, sift.ref_features[ref_index[rid]], sift_cfg,
                                                matcher=matcher)
            pairs.append([rid, int(inliers), int(n_matches), time.perf_counter() - t0])
        out[qid] = {"extract": extract_s, "pairs": pairs}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"signature": signature, "queries": out}), encoding="utf-8")
    print(f"cached pairs -> {cache_path}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--salad-rankings", default=None,
                    help="SALAD rankings file (default: results/rankings/<split>__salad.json)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    results_dir = resolve(cfg["results_dir"])
    cache_dir = resolve(cfg["cache_dir"])
    split = load_split(args.split, resolve(cfg["data_root"]))

    # 1. SALAD rankings: must be the same split, complete, and deep enough for the sweep.
    salad_path = Path(args.salad_rankings) if args.salad_rankings else \
        results_dir / "rankings" / f"{args.split}__salad.json"
    salad = load_rankings(salad_path)
    smeta = salad["meta"]
    if smeta.get("method") != "salad":
        sys.exit(f"{salad_path} is not a SALAD rankings file (method={smeta.get('method')!r})")
    if smeta.get("split") != args.split:
        sys.exit(f"{salad_path} was made on split {smeta.get('split')!r}, not {args.split!r}")
    if smeta.get("limit"):
        sys.exit(f"{salad_path} was produced with --limit and is incomplete")
    if set(salad["queries"]) != {q.image_id for q in split.queries}:
        sys.exit(f"{salad_path} does not cover the same queries as split {args.split}")

    sweep = cfg["hybrid_sweep"]
    ks = sorted({int(k) for k in sweep["k"]})
    ws = sorted({float(w) for w in sweep["w"]})
    max_k = ks[-1]
    if max_k > int(smeta["top_k"]) or max_k > int(cfg["top_k"]):
        sys.exit(f"max K={max_k} exceeds the SALAD file top_k={smeta['top_k']} (or config top_k={cfg['top_k']})")

    # 2. SIFT features for references (cached under cache/sift_ransac, shared with run_retrieval).
    hcfg = method_config(cfg, "hybrid")
    sift_cfg = hcfg["sift"]
    sift = SiftRansacMethod(sift_cfg, cache_dir)
    t0 = time.perf_counter()
    sift_stats = sift.index(split.references)
    sift_index_s = time.perf_counter() - t0

    # 3. Pairwise RANSAC once, cached.
    signature = _signature(args.split, salad_path, sift_cfg, max_k)
    pair_cache = cache_dir / "hybrid" / f"{args.split}__pairs.json"
    pairs = compute_pairs(split, salad["queries"], sift, max_k, sift_cfg, pair_cache, signature)

    # 4. One rankings file per (K, w), built from the cache.
    norm = hcfg["norm"]
    machine = f"{smeta.get('host', '?')} ({smeta.get('cuda') or 'CPU'})"
    rows = []
    for k in ks:
        for w in ws:
            out = {}
            for qid, entry in salad["queries"].items():
                salad_ranked = [(rid, float(s)) for rid, s in entry["ranked"]]
                p = pairs[qid]
                inliers = [pr[1] for pr in p["pairs"][:k]]
                t0 = time.perf_counter()
                ranked = fuse_rerank(salad_ranked, inliers, w, norm)
                fuse_s = time.perf_counter() - t0
                st = entry["timings"]
                out[qid] = {
                    "ranked": [[rid, float(s)] for rid, s in ranked],
                    "timings": {
                        "extract": st.get("extract", 0.0) + p["extract"],
                        "search": st.get("search", 0.0) + fuse_s,
                        "verify": sum(pr[3] for pr in p["pairs"][:k]),
                    },
                }
            meta = {
                "method": "hybrid",
                "method_config": {"k": k, "weight": w, "norm": norm, "sift": sift_cfg,
                                  "salad_source": salad_path.name},
                "split": args.split,
                "split_counts": split.meta.get("counts"),
                "top_k": int(smeta["top_k"]),
                "index_seconds": float(smeta.get("index_seconds", 0.0)) + sift_index_s,
                "index_stats": {"salad": smeta.get("index_stats"), "sift": sift_stats},
                "salad_timings_machine": machine,
                "overrides": args.set, "limit": None, "sweep": True, **run_metadata(),
            }
            name = f"{args.split}__hybrid__K{k}_w{w:g}"
            save_rankings(results_dir / "rankings" / f"{name}.json", meta, out)

            ev = evaluate_recall(out, split.ground_truth, cfg["recall_ks"],
                                 {r.image_id for r in split.references})
            n = len(out)
            row = {"K": k, "w": w}
            row.update({f"R@{r}": round(100 * ev["recall"][r], 2) for r in cfg["recall_ks"]})
            for stage in ("extract", "search", "verify"):
                row[f"{stage}_ms"] = round(1000 * sum(out[q]["timings"][stage] for q in out) / n, 1)
            row["total_ms"] = round(row["extract_ms"] + row["search_ms"] + row["verify_ms"], 1)
            rows.append(row)

    # 5. Grid printout and table files.
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    table = "\n".join(lines)
    print(table)
    print(f"\nSALAD source: {salad_path.name} (machine: {machine}). Hybrid extract/search include the SALAD "
          "timings from that machine plus local SIFT/fusion time, so runtime columns are mixed-machine.")
    tables = results_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / f"{args.split}__hybrid_sweep.md").write_text(table + "\n", encoding="utf-8")
    with open(tables / f"{args.split}__hybrid_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
