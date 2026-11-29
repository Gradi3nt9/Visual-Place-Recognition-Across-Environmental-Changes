"""Compile per-stage runtime summary across all methods and splits.

  python scripts/report_runtimes.py

Reads saved baseline rankings (random, sift_ransac, salad) under results/rankings/ and
saved top-100 hybrid candidate files under results/hybrid_candidates/, and writes:
  results/tables/runtime_summary.md
  results/tables/runtime_summary.csv

Follows docs/DECISIONS.md #4 & PROJECT_HANDOFF.md #12/#18:
  - Per-query online stages: extract, search, verify, and total (ms/query).
  - Offline database preparation (index_s) reported separately, never included in total_ms.
  - Hardware provenance explicitly logged, including mixed-machine hybrid timings
    (SALAD stages on Colab Tesla T4 GPU + SIFT/RANSAC stages on local CPU).
  - Standard hybrid (w=1), fixed-weight hybrid, and confidence-adaptive hybrid share the
    exact same extract + verify cost at a given K (score fusion adds <0.3 ms in search).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.base import load_split  # noqa: E402
from src.evaluation.runtime import summarize_runtime  # noqa: E402
from src.methods.hybrid import fuse_rerank, load_hybrid_candidates  # noqa: E402
from src.utils.config import load_config, resolve  # noqa: E402
from src.utils.rankings import load_rankings  # noqa: E402

REPORT_SPLITS = ("nordland_val", "nordland_dev1", "nordland_full")


def _machine_str(meta: dict) -> str:
    return f"{meta.get('host', '?')} ({meta.get('cuda') or 'CPU'})"


def _ranking_row(split_name: str, method_label: str, path: Path, note: str = "") -> dict:
    payload = load_rankings(path)
    meta = payload["meta"]
    rt = summarize_runtime(payload["queries"])
    counts = meta.get("split_counts") or {}
    idx_stats = meta.get("index_stats") or {}
    cached = idx_stats.get("cached")
    idx_note = f"cached={cached}" if cached is not None else ""
    full_note = "; ".join(x for x in (idx_note, note) if x)
    return {
        "split": split_name,
        "method": method_label,
        "queries": len(payload["queries"]),
        "references": counts.get("references", ""),
        "extract_ms": round(1000 * rt["extract"]["mean"], 1) if "extract" in rt else 0.0,
        "search_ms": round(1000 * rt["search"]["mean"], 1) if "search" in rt else 0.0,
        "verify_ms": round(1000 * rt["verify"]["mean"], 1) if "verify" in rt else 0.0,
        "total_ms": round(1000 * rt["total"]["mean"], 1),
        "index_s": round(float(meta.get("index_seconds", 0.0)), 1),
        "machine": _machine_str(meta),
        "notes": full_note,
    }


def _projected_full_sift_row(dev1_sift_path: Path, full_cand_path: Path) -> dict:
    """Project exhaustive SIFT+RANSAC cost on nordland_full from measured dev1 per-pair rate."""
    dev1 = load_rankings(dev1_sift_path)
    dev1_rt = summarize_runtime(dev1["queries"])
    dev1_refs = int(dev1["meta"]["split_counts"]["references"])
    ms_per_pair = (1000.0 * dev1_rt["verify"]["mean"]) / dev1_refs
    extract_ms = round(1000.0 * dev1_rt["extract"]["mean"], 1)

    full_refs = 27592
    full_queries = 2760
    proj_verify_ms = round(ms_per_pair * full_refs, 1)
    proj_search_ms = round(1000.0 * dev1_rt["search"]["mean"] * (full_refs / dev1_refs), 1)
    proj_total_ms = round(extract_ms + proj_search_ms + proj_verify_ms, 1)
    proj_hours = (proj_total_ms / 1000.0) * full_queries / 3600.0

    # Estimate uncached SIFT index time across all 27,592 refs from measured extraction rate
    cand = load_hybrid_candidates(full_cand_path)
    cmeta = cand["meta"]
    stats = cmeta.get("sift_index_stats") or {}
    extracted = int(stats.get("extracted", 0))
    if extracted > 0 and cmeta.get("sift_index_seconds", 0) > 0:
        s_per_ref = float(cmeta["sift_index_seconds"]) / extracted
        est_index_s = round(s_per_ref * full_refs, 1)
    else:
        est_index_s = round(float(dev1["meta"]["index_seconds"]) * (full_refs / dev1_refs), 1)

    return {
        "split": "nordland_full",
        "method": "sift_ransac (projected)",
        "queries": full_queries,
        "references": full_refs,
        "extract_ms": extract_ms,
        "search_ms": proj_search_ms,
        "verify_ms": proj_verify_ms,
        "total_ms": proj_total_ms,
        "index_s": est_index_s,
        "machine": _machine_str(dev1["meta"]),
        "notes": f"projected from dev1 ({ms_per_pair:.2f} ms/pair => ~{proj_hours:.1f} h total; infeasible)",
    }


def _hybrid_rows_for_split(split_name: str, cand_path: Path, ks: list[int]) -> list[dict]:
    cand = load_hybrid_candidates(cand_path)
    meta = cand["meta"]
    queries = cand["queries"]
    n = len(queries)
    n_refs = meta.get("split_counts", {}).get("references", "")
    local_machine = _machine_str(meta)
    salad_machine = meta.get("salad_timings_machine", "?")
    machine = f"{salad_machine} + {local_machine}"
    index_s = round(float(meta.get("salad_index_seconds", 0.0)) + float(meta.get("sift_index_seconds", 0.0)), 1)
    sift_cached = (meta.get("sift_index_stats") or {}).get("cached")

    rows = []
    for k in ks:
        ext_sum = srch_sum = ver_sum = 0.0
        for qdata in queries.values():
            t = qdata["timings"]
            cands = qdata["candidates"]
            salad_ranked = [(c["ref_id"], float(c["salad_score"])) for c in cands]
            inliers = [int(c["inliers"]) for c in cands[:k]]

            t0 = time.perf_counter()
            fuse_rerank(salad_ranked, inliers, weight=1.0, norm="minmax")
            fuse_s = time.perf_counter() - t0

            ext_sum += float(t["salad_extract"]) + float(t["sift_extract"])
            srch_sum += float(t["salad_search"]) + fuse_s
            ver_sum += sum(float(c["verify_s"]) for c in cands[:k])

        ext_ms = round(1000.0 * ext_sum / n, 1)
        srch_ms = round(1000.0 * srch_sum / n, 1)
        ver_ms = round(1000.0 * ver_sum / n, 1)
        tot_ms = round(ext_ms + srch_ms + ver_ms, 1)
        note_parts = []
        if sift_cached is not None:
            note_parts.append(f"sift_cached={sift_cached}")
        note_parts.append("applies to standard, fixed-w, and adaptive hybrid")
        rows.append({
            "split": split_name,
            "method": f"hybrid (K={k})",
            "queries": n,
            "references": n_refs,
            "extract_ms": ext_ms,
            "search_ms": srch_ms,
            "verify_ms": ver_ms,
            "total_ms": tot_ms,
            "index_s": index_s,
            "machine": machine,
            "notes": "; ".join(note_parts),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="runtime_summary", help="output basename under results/tables/")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = resolve(cfg["results_dir"])
    rankings_dir = results_dir / "rankings"
    cand_dir = results_dir / "hybrid_candidates"
    ks = sorted({int(k) for k in cfg["hybrid_sweep"]["k"]})

    rows: list[dict] = []
    for split_name in REPORT_SPLITS:
        # Ensure split exists
        load_split(split_name)

        rand_path = rankings_dir / f"{split_name}__random.json"
        if rand_path.exists():
            rows.append(_ranking_row(split_name, "random", rand_path))

        sift_path = rankings_dir / f"{split_name}__sift_ransac.json"
        cand_path = cand_dir / f"{split_name}__top100_candidates.json"
        if sift_path.exists():
            rows.append(_ranking_row(split_name, "sift_ransac", sift_path))
        elif split_name == "nordland_full" and (rankings_dir / "nordland_dev1__sift_ransac.json").exists() and cand_path.exists():
            rows.append(_projected_full_sift_row(rankings_dir / "nordland_dev1__sift_ransac.json", cand_path))

        salad_path = rankings_dir / f"{split_name}__salad.json"
        if salad_path.exists():
            rows.append(_ranking_row(split_name, "salad", salad_path))

        if cand_path.exists():
            rows.extend(_hybrid_rows_for_split(split_name, cand_path, ks))

    if not rows:
        sys.exit("No rankings or candidate files found to summarize.")

    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    table = "\n".join(lines)
    print(table)
    print(
        "\nAll *_ms columns are per-query wall-clock means (extract / search / verify / total). "
        "index_s is offline database preparation (excluded from total_ms). "
        "Hybrid rows combine SALAD GPU timings with local CPU SIFT/RANSAC timings."
    )

    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    md_path = tables_dir / f"{args.out}.md"
    csv_path = tables_dir / f"{args.out}.csv"
    md_path.write_text(table + "\n", encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
