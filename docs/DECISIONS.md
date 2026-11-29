# Decisions log

What has been decided, what is still open, and who owns it. Update this file in the PR that makes a
decision, so the midterm report can cite actual choices instead of the proposal's "we will".

## Decided (in the scaffold, change by PR + team agreement)

### 1. Image IDs and split format
- IDs: `nordland_ref_<frame:07d>` and `nordland_query_<frame:07d>`, using the frame number from the
  official file name. Dataset-prefixed so Oxford RobotCar IDs can never collide later.
- A split = `splits/<name>/{references.csv, queries.csv, ground_truth.json, meta.json}`, committed
  to git. Paths are relative to `data_root`, so the same split works on every machine.
- Code: `src/datasets/base.py` (`ImageRecord`, `VPRSplit`, `load_split`, `save_split`).

### 2. Ground truth: Nordland protocol
- We use the **VPR-Bench Nordland** release, the one SALAD's official evaluation uses.
- Ground truth comes from SALAD's official files (`datasets/Nordland/*.npy`, pinned to commit
  `6aede13`), downloaded by `scripts/prepare_nordland.py`:
  - 27,592 reference images, 2,760 query images (queries are every 10th frame);
  - query *i* is correct for reference frames **{10i-1, 10i, 10i+1}**, a tolerance of ±1 reference frame.
- `splits/nordland_full` reproduces the official ground truth exactly (checked programmatically).
- Subsets choose references first, then intersect each query's correct set with the kept references.
  Queries with no remaining correct reference are **dropped and counted** (`meta.json`), never mislabeled.

### 3. Rankings file (the method → evaluator contract)
- Every method writes `results/rankings/<split>__<method>[__tag].json` via `scripts/run_retrieval.py`.
- Per query: `ranked` = `[[ref_id, score], ...]`, best first, **higher score = better**, top `top_k`
  (default 100). Format and validation: `src/utils/rankings.py`.
- The evaluator (`scripts/evaluate.py`) reads only this file + the split. It never imports a method.
- Recall@K: correct if **any** correct reference is in the top K (same as SALAD's `get_validation_recalls`).

### 4. Runtime convention
- Per query, three wall-clock stages (`src/utils/timing.py`):
  - `extract`: computing the **query's** features. Query features are never cached.
  - `search`: comparing against the database / producing the ranking.
  - `verify`: geometric verification (SIFT+RANSAC now, hybrid reranking later).
- Database preparation (`index`) is timed once per run and reported separately as `index_s`,
  together with how many items came from cache. It is **not** part of runtime/query.
- When reporting, always state the hardware (logged in rankings `meta`) and compare SIFT vs SALAD
  on the same machine, or say clearly that they ran on different machines.

### 5. Smoke-test split
- `splits/nordland_smoke`: queries 1000-1099 vs reference frames 10000-10990, stride 10.
  100 queries × 100 references, exactly one correct reference per query.
- Purpose: correctness checks only. It is easier and smaller than the real protocol, so don't report it as a result.
- Random baseline on it: R@1 = 1%, as expected (1/100).

### 6. Image source and seasons (resolved items A and C, 2026-10-26)
- The VPR-Bench surfdrive download is offline. Images come from the
  [VPR-datasets-downloader](https://github.com/gmberton/VPR-datasets-downloader) mirror
  (Patch-NetVLAD Nordland test split: 27,592 database + 27,592 query frames, aligned frame-for-frame).
- Mapping to VPR-Bench: `ref/j` = mirror database frame *j*; `query/i` = mirror query frame *10i*
  (`scripts/import_nordland_mirror.py`). Supported by the counts (27,592 and 2,760 = every 10th) and
  by `results/figures/nordland_seasons.png`: each query shows the same place as its ground-truth reference.
  Still to confirm: SALAD on `nordland_full` should land near the paper's Nordland R@1.
- **Seasons verified visually: `ref/` = summer (database), `query/` = winter (queries).**
- `scripts/check_nordland.py` on the converted copy: 30,352/30,352 images present, all open, all 640×360.
- Data location: `data/nordland/` (gitignored) or `VPR_DATA_ROOT`. Teammates use the shared zip.

### 7. Midterm evaluation split: `nordland_dev1` (item B; confirmed by Person 4, 2026-10-27)
- Confirmed as the midterm evaluation set. All reported midterm numbers use this split.
- Official queries 1500–1775 (**276 winter queries**) vs reference frames 14,999–17,751
  (**2,753 summer references**), stride 1. Built with
  `prepare_nordland.py --name nordland_dev1 --query-start 1500 --num-queries 276`.
- Keeps the official protocol unchanged inside the segment: ±1 frame tolerance, 3 correct refs per query.
- Sized from SIFT timing on real Nordland images (laptop CPU, single process, 640×360):
  SIFT extraction 51 ms/image (~570 keypoints); kNN + ratio 0.75 + F-RANSAC **7.2 ms per pair**.
  dev1 = 276 × 2,753 pairs ≈ **1.5 h** exhaustive. The full protocol would be ≈ 153 h, so it's infeasible.
- No overlap with `nordland_smoke`, so use smoke for debugging and tuning and dev1 for reported numbers.
- Limitation for the report: one contiguous stretch of the route (10% of queries) and a smaller database
  than the full protocol, so absolute recalls aren't comparable to published Nordland numbers.
  SALAD (cheap) can also be run on `nordland_full` for that comparison.
- Early observation (10 queries × 40 refs; 10 correct, 390 wrong pairs): median RANSAC inliers
  30 for correct vs 10 for wrong pairs. SIFT does separate them across seasons, but not by much.

### 8. SALAD similarity/search — validated October 27, 2026 (item F)
- Real-model runs on smoke, dev1, and full Nordland passed descriptor validation:
  finite, 8448-dimensional, L2-normalized within absolute tolerance 1e-3.
- Use dot-product cosine similarity, ranked highest first. For unit descriptors,
  squared L2 distance equals `2 - 2 * cosine`, so both produce the same ordering.
- Reference-cache reuse was verified on all 100 smoke references with unchanged recall.
  Query features remain uncached.
- Measurements and provenance limitations are recorded in `docs/SALAD.md`.

### 9. SIFT image size — validated October 27, 2026 (item E)
- Native Nordland resolution is 640×360.
- `max_image_side` is kept as `null` (native resolution).
- At 640×360, SIFT extracts ~400–600 keypoints per image in ~18–20 ms, and pairwise kNN + ratio 0.75 + F-RANSAC runs at ~2.5 ms per pair on Apple Silicon CPU (~270 ms total query time on `nordland_smoke`).
- Preserving native resolution maintains the fine local corner and edge structures essential to surviving severe seasonal changes (summer foliage to winter snow) without imposing an excessive computational penalty.

### 10. Validation split: `nordland_val` (2026-11-26)
- For tuning the hybrid methods (adaptive weights, thresholds). Tune here only, freeze, then report on
  `nordland_dev1` (and `nordland_full`). Never report tuned numbers from this split.
- Official queries 500–775 (**276 winter queries**) vs reference frames 4,999–7,751
  (**2,753 summer references**), stride 1. Same size and protocol as dev1, from a different stretch of the route.
  Built with `prepare_nordland.py --name nordland_val --query-start 500 --num-queries 276`.
- No overlap with `nordland_dev1` or `nordland_smoke` (checked programmatically). 0 queries dropped,
  3 correct refs per query. No dark (tunnel) frames among the queries.
- Random baseline on it: R@1 0.0%, R@5 0.72%, R@10 1.81%, near chance as expected.
- Images are already in the shared `nordland_full` zip on Drive, so nothing new to download.
- Caveat: `nordland_full` contains these queries, so methods tuned here are not fully held out on the full
  protocol (276 of 2,760 queries, 10%). dev1 is the clean held-out result.

### 11. Hybrid top-K candidate file (2026-11-28)
- `scripts/run_hybrid_candidates.py` runs SIFT + Fundamental-Matrix RANSAC (`verify_pair`) **once** on
  SALAD's top-100 candidates per query and writes:
  1. `results/hybrid_candidates/<split>__top100_candidates.json` (gitignored; shared on Drive): per query,
     `timings` (`salad_extract`, `salad_search`, `sift_extract`, `verify_total`) and `candidates` in SALAD
     rank order, each with `ref_id`, `salad_score`, `inliers`, `num_matches`, `inlier_ratio`
     (`inliers / num_matches`, `0.0` when `num_matches == 0`), and `verify_s`.
  2. `cache/hybrid/<split>__pairs.json`: shared pair cache so `scripts/run_hybrid_sweep.py` evaluates any
     `(K, w)` grid instantaneously without re-running RANSAC.
  3. `results/rankings/<split>__hybrid__K100_w1.json`: standard hybrid (`K = 100, w = 1.0`) rankings file.
- Adaptive weighting, K sweeps, and fixed-weight ablations all re-score these saved top-100 candidate files.

## Open (needs a decision, owner in brackets)

| # | Question | Owner | Notes |
|---|---|---|---|
| D | Compute for SALAD | team | Decided: Google Colab GPU. Person 1 shares the images on Drive. |



## Adaptive scoring implementation proposal (November 28, 2026; pending team agreement)

- Offline adaptive scoring reads SALAD rankings plus hybrid pair-cache version 1;
  no geometry is recomputed. Ratio denominator is Lowe-filtered matches, matching
  the current `verify_pair` return contract; zero matches gives zero ratio.
- Proposed comparison: threshold vs sigmoid, maximum candidate confidence per
  query, min-max normalization of each score over the same top K as fixed fusion.
  Equal geometric evidence falls back to SALAD; ties preserve SALAD order.
- Starter parameter grid is explicit in `configs/adaptive_grid.json`; it is not
  a selected configuration. Review search choices with the team before tuning.
- Tune on val only, select R@1 with grid-order tie-breaking, freeze the config,
  then evaluate dev1/full. Full includes validation queries; dev1 is held out.
- Component runtime estimates may mix machines and must be labelled. Offline
  rescoring time does not replace inference/verification runtime.


### Adaptive experimental record (November 29, 2026)
- Initial val-only five-configuration grid selected sigmoid count confidence,
  threshold 20, scale 5, maximum weight 0.5, K100. Frozen before test scoring.
- At equal K100, val-selected fixed weight 0.25 outperformed sigmoid on dev1
  (R@1 89.13% vs 88.04%); threshold scored 83.33%. Report this negative result.
- These results are limited-grid evidence, not proof of an optimal fusion rule.
  Full contains val queries and mixed-machine runtimes remain component estimates.
