# Person 3: SALAD baseline

The implementation is in `src/methods/salad.py`; use the shared runner and evaluator.
Follow `DECISIONS.md` and `PROJECT_HANDOFF.md`. Do not train the network or start hybrids.

## First run

Use Python 3.10 with the dependencies in `requirements.txt`. Put Nordland images under
`data/nordland/{ref,query}/`, or set `VPR_DATA_ROOT` to their parent directory.

```bash
python -m pytest -q
# First check: index 100 references and retrieve one query. Not evaluable as a full split.
python scripts/run_retrieval.py --method salad --split nordland_smoke --limit 1 --tag debug --set methods.salad.batch_size=1
# Then run the entire correctness split and evaluate.
python scripts/run_retrieval.py --method salad --split nordland_smoke
python scripts/evaluate.py results/rankings/nordland_smoke__salad.json
```

The first model load needs internet to fetch official code and weights through torch.hub.
`device=auto` selects CUDA when available, otherwise CPU; batch size is configurable.
Model setup is included in offline indexing, including on cache hits.

## Implementation

- Official pretrained `dinov2_salad`, evaluation mode, inference mode; no training.
- RGB input, bilinear resize to 322 × 322, tensor conversion, ImageNet normalization.
- Float32 inference on CPU or CUDA. Official `eval.py` uses CUDA float16 autocast;
  this baseline deliberately uses float32 and logs the precision in index statistics.
- Every output must be finite, 8448-dimensional and unit length within tolerance.
  Invalid images fail with an image ID/path rather than silently altering the split.
- Reference descriptors and ordered IDs are cached under `cache/salad/`. The key includes
  configuration, ordered references, resolved paths, file sizes and modification times.
  Moving the dataset rebuilds the cache. Modified code/weights require clearing the cache
  or changing the model repository revision/configuration.
- Queries are encoded afresh under `extract`. The CPU descriptor copy waits for CUDA
  completion. CPU matrix multiplication and stable descending sorting run under `search`.
- Cosine similarity is the dot product of unit descriptors. Squared L2 distance is
  `2 - 2 * cosine`, so both produce the same ordering. Ties preserve reference order.

Tests mock descriptor extraction to exercise cache reuse/invalidation, uncached queries,
ranking, timing stages, and invalid outputs without downloading weights. They do not
substitute for a real-image/model smoke run.

## Before reporting results

Real-model descriptor checks passed; see decision 8 in `DECISIONS.md`.
Use the shared `nordland_dev1` split for midterm results and record hardware when
comparing against SIFT. Smoke scores are correctness checks only.
Pin `methods.salad.hub_repo` to a reviewed upstream tag/commit using torch.hub's
`owner/repo:revision` syntax before final experiments; the scaffold default tracks upstream.

Official sources: [hub entry point](https://github.com/serizba/salad/blob/main/hubconf.py),
[preprocessing/evaluation](https://github.com/serizba/salad/blob/main/eval.py),
[descriptor normalization](https://github.com/serizba/salad/blob/main/models/aggregators/salad.py).


## Real-data validation — October 27, 2026

Used official pretrained DINOv2 + SALAD with 322×322 inputs and float32 inference
on a Google Colab Tesla T4. Cosine similarity search ran on CPU. Query descriptors
were never cached. The following measurements were reported from Colab:

| Split | Queries | References | R@1 (%) | R@5 (%) | R@10 (%) | Runtime/query (ms) | Indexing (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| nordland_smoke | 100 | 100 | 90.00 | 100.00 | 100.00 | 47.6 | 22.6 |
| nordland_dev1 | 276 | 2,753 | 86.23 | 97.10 | 98.55 | 56.1 | 113.3 |
| nordland_full | 2,760 | 27,592 | 78.22 | 90.62 | 93.33 | 133.6 | 1179.6 |

Runtime/query includes query extraction and search; database indexing is reported
separately. These initial runs had zero reference-cache hits. Smoke results are
correctness checks, not midterm experimental results. Published Nordland numbers
must be compared against the full protocol with matching evaluation settings;
that comparison is still pending.

A repeated smoke run loaded all 100 references from cache and retained the same
recall (90% R@1, 100% R@5/R@10). Query descriptors were still computed afresh.
The repeated run measured 57.3 ms/query and 9.4 s for offline preparation, which
includes model loading and cache reading.

All real descriptors passed the finite-value, 8448-dimension, and L2 unit-norm
checks (absolute tolerance 1e-3).

Code commit: `36e0480b`. Runs were marked dirty; `git status` showed untracked
`results/`. Upstream SALAD and DINOv2 code used unpinned main revisions; exact
upstream commits were not recorded. Runtime output identified Python 3.13 in
Colab, so this was not the repository's pinned Python 3.10 environment.

Setup also required `pytorch-metric-learning`, installed separately in Colab.
Exact installed package versions were not captured in the supplied evaluation
tables. Save rankings, tables, and per-query outputs from Colab to the shared
Drive before ending the session; these artifacts are not included here.


## Adaptive scoring starter (November 27, 2026)

`src/methods/adaptive.py` provides offline scoring functions for saved candidate
geometry. It does not run SALAD, SIFT, or RANSAC and does not read ground truth.
`CandidateEvidence` is an internal representation, not a proposed replacement
for Vamsi's eventual JSON format; the adapter now supports `run_hybrid_sweep.py` pair-cache version 1. Confirm that
Vamsi uses this format before handing off real files.

Provisional choices for team review before tuning:
- Inputs are exactly K candidates in descending SALAD order.
- Both score signals use min-max normalization within that query's top K.
- A single query weight uses the maximum candidate inlier count or inlier ratio.
- Threshold mode activates `max_weight` at the cutoff. Sigmoid mode uses
  `max_weight * sigmoid((confidence - threshold) / scale)`.
- Geometry's ranking signal can separately be count or ratio. Equal geometric
  scores fall back to SALAD; zero confidence gives zero geometric weight.
- Ties retain SALAD order. The function returns only the supplied K candidates;
  merging any unreranked tail must be handled by the integration layer.

No thresholds, scales, weights, or K have been selected. Required config fields
make that explicit. Normalization and query-level confidence must be coordinated
with Reece and Vamsi before comparing methods. The inlier-ratio denominator and
failed-verification encoding also need agreement. The shared file reader and validation-only tuning/frozen evaluation command
are now implemented in `adaptive_io.py` and `scripts/run_adaptive.py`.
Tune only on `nordland_val`; dev1 is held out, while full includes val queries.
Synthetic tests cover threshold/sigmoid behavior, geometry failure, ties,
ratio confidence, and invalid inputs; real hybrid evidence is not validated yet.


## Running adaptive tuning and evaluation

No images or model weights are needed for this stage. It needs the matching SALAD
rankings and `cache/hybrid/<split>__pairs.json` files generated by the hybrid sweep.
The adapter checks query coverage, exact candidate order, unique reference IDs,
finite cosine scores, counts, and nonnegative timings. Inlier ratio is inliers
 divided by Lowe-filtered matches, or zero for zero matches (per `verify_pair`).

`configs/adaptive_grid.json` is a small starter grid, not tuned settings or an
agreed final search. Review it with the team before using validation data. It
compares count/ratio confidence with count-based geometric scores at K=100.
Add explicit configurations if the team agrees to a broader search; do not use
dev1/full results to revise the search. Selection uses val R@1; ties choose the
first configuration in the listed grid.

```bash
python scripts/run_adaptive.py tune --split nordland_val --salad results/rankings/nordland_val__salad.json --pairs cache/hybrid/nordland_val__pairs.json --grid configs/adaptive_grid.json --frozen configs/adaptive_frozen.json --output results/rankings/nordland_val__adaptive.json
python scripts/run_adaptive.py apply --split nordland_dev1 --salad results/rankings/nordland_dev1__salad.json --pairs cache/hybrid/nordland_dev1__pairs.json --frozen configs/adaptive_frozen.json --output results/rankings/nordland_dev1__adaptive.json
python scripts/evaluate.py results/rankings/nordland_dev1__adaptive.json
```

For full evaluation, replace `nordland_dev1` with `nordland_full` in the apply
command. Full contains validation queries: label that overlap in the report.
The frozen JSON includes every trial, selected settings, feature configs,
validation input hashes, and code metadata. Commit it after tuning. Input hashes
and frozen-config hash also accompany each output rankings file.

Timing is a component estimate: original SALAD extraction/search + saved SIFT
extraction/pair verification + measured local rescoring. It can mix machines;
keep that caveat on tables/slides. `rescore_seconds` measures only offline work.
Original combined index timing is unavailable in this pair-cache format:
`index_seconds=0` is a compatibility placeholder for the current evaluator,
NOT an end-to-end indexing measurement. Do not report that zero as indexing cost.
Pair-cache version 1 lacks geometry machine/code provenance and content hashes
for images; confirm cache freshness with its producer and preserve that provenance
separately. No real adaptive tuning/evaluation has been performed yet.


## Candidate-file evaluation — November 29, 2026

The three user-supplied `__top100_candidates.json` exports passed validation.
Use `--candidates PATH` instead of `--salad/--pairs` in the tuning/apply commands.
The source exports identify commit `2b591933` with dirty working trees; they
omit SALAD feature configuration. SIFT settings match across files, but SALAD
feature-setting equality cannot be independently established from these exports.

The existing five-entry starter grid was run on val only. Its R@1 winner was
sigmoid count confidence: threshold 20, scale 5, maximum weight 0.5, K=100,
count-based geometric score, maximum confidence per query. Parameters were
saved to `configs/adaptive_frozen.json` before dev1/full evaluation. No search
expansion was performed after looking at test results. This is a limited-grid
experiment; comparisons with validation-selected fixed weights remain pending.

| Split | Method | R@1 (%) | R@5 (%) | R@10 (%) |
|---|---|---:|---:|---:|
| val (tuning) | SALAD | 93.12 | 98.55 | 99.28 |
| val (tuning) | Standard K100 | 62.68 | 76.45 | 83.33 |
| val (tuning) | Adaptive | 97.10 | 99.28 | 99.28 |
| dev1 | SALAD | 86.23 | 97.10 | 98.55 |
| dev1 | Standard K100 | 28.99 | 44.57 | 58.70 |
| dev1 | Adaptive | 88.04 | 96.74 | 98.91 |
| full | SALAD | 78.22 | 90.62 | 93.33 |
| full | Standard K100 | 36.63 | 53.73 | 64.38 |
| full | Adaptive | 81.45 | 91.88 | 94.20 |

Standard K100 here is pure inlier-count reranking of all 100 candidates, not
Reece's validation-selected K. Adaptive improves dev1 R@1 by 1.81 percentage
points but reduces R@5 by 0.36 points. Full includes val queries and is not fully
held out. Adaptive component runtime is approximately 324.8 ms/query on dev1 and
389.2 ms/query on full; these combine saved T4 SALAD/CPU geometry with local
rescoring. The evaluator's machine column shows the rescoring host, not the
complete hardware path. Saved indexing component sums are 115.0 s and 1487.3 s.
Do not describe these as single-machine end-to-end measurements.

Outputs: `results/rankings/<split>__adaptive.json`, evaluator tables under
`results/tables/`, and `results/tables/adaptive_comparison.json`. Inputs remain
in the supplied Downloads folder; copy them to shared storage for portability.


## Final weighting ablation and team handoff — November 29, 2026

All rows use K=100, the same candidate evidence, and per-query min-max score
normalization. Fixed weight was selected by val R@1 from the already specified
weights `[0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]` (ascending-weight tie break).
Threshold was selected from the threshold entries in the original adaptive grid;
sigmoid was the overall val winner. No parameters were changed using dev1 scores.

| Method | Parameters selected on val | Dev1 R@1 (%) | Dev1 R@5 (%) | Dev1 R@10 (%) |
|---|---|---:|---:|---:|
| Fixed | weight 0.25 | 89.13 | 97.10 | 98.91 |
| Threshold | count, threshold 20, max weight 0.5 | 83.33 | 95.65 | 97.83 |
| Sigmoid | count, threshold 20, scale 5, max weight 0.5 | 88.04 | 96.74 | 98.91 |

Fixed weighting beats both adaptive rules on dev1. Sigmoid improves over SALAD
at R@1 but slightly reduces R@5. Do not claim adaptive is the best-performing
fusion method. This is a limited-grid comparison; K was held at 100, not selected.

Reproduce the dev1 ablation from the saved validation selections:

```bash
python scripts/run_weighting_ablation.py --candidates /path/to/nordland_dev1__top100_candidates.json
```

This writes three evaluator-compatible rankings files and
`results/tables/weighting_ablation.{csv,md}`. Selection settings and the validation
file hash are in `configs/ablation_frozen.json`; overall adaptive selection and
all original trials are in `configs/adaptive_frozen.json`.

Handoff to Reece: use the committed comparison/ablation tables and preserved
rankings in the handoff archive for the presentation. The standard K100 result
is not a val-selected standard K. Keep mixed-machine timing labels and full/val
overlap caveats on final tables.
Handoff to Farhan: compare `nordland_dev1__adaptive.json` with the original SALAD
rankings using `scripts/visualize_retrievals.py`; images still need the dataset.
The archive contains predictions, not images or pretrained weights.
