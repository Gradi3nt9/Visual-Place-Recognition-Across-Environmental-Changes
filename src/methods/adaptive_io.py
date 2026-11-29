"""Adapter for run_hybrid_sweep pair caches and the shared rankings contract."""
import hashlib
import json
import math
from pathlib import Path
import time

from .adaptive import CandidateEvidence, rerank_candidates
from ..utils.rankings import load_rankings


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _seconds(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("Timings must be finite nonnegative seconds")
    return float(value)


def load_evidence(salad_path, pairs_path, split):
    salad = load_rankings(salad_path)
    pairs = json.loads(Path(pairs_path).read_text())
    meta, sig = salad['meta'], pairs['signature']
    if meta.get('method') != 'salad' or meta.get('split') != split.name or meta.get('limit'):
        raise ValueError('Need complete SALAD rankings for the selected split')
    if sig.get('version') != 1 or sig.get('split') != split.name:
        raise ValueError('Unsupported pair cache or split mismatch')
    expected = set(split.ground_truth)
    if set(salad['queries']) != expected or set(pairs['queries']) != expected:
        raise ValueError('Evidence query coverage must equal the split')
    refs = {r.image_id for r in split.references}
    max_k = sig['max_k']
    if not isinstance(max_k, int) or max_k < 1:
        raise ValueError('Invalid max_k')
    for qid, entry in salad['queries'].items():
        ranked = entry['ranked']
        ids = [r for r, _ in ranked]
        if len(ids) != len(set(ids)) or not set(ids) <= refs or len(ids) < max_k:
            raise ValueError('Invalid SALAD candidates or insufficient depth')
        if any(not math.isfinite(s) or not -1.001 <= s <= 1.001 for _, s in ranked):
            raise ValueError('Expected finite cosine scores')
        p = pairs['queries'][qid]
        if len(p['pairs']) != max_k or [v[0] for v in p['pairs']] != ids[:max_k]:
            raise ValueError('Pair candidates must match SALAD order exactly')
        _seconds(p['extract'])
        for stage in ('extract', 'search'):
            _seconds(entry['timings'][stage])
        for rid, inliers, matches, seconds in p['pairs']:
            if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (inliers, matches)) or inliers > matches:
                raise ValueError('Invalid inlier/match counts')
            _seconds(seconds)
    return salad, pairs


def rescore(salad, pairs, config):
    if config.k > pairs['signature']['max_k']:
        raise ValueError('Requested K exceeds available geometry')
    out, scoring_seconds = {}, 0.0
    for qid, entry in salad['queries'].items():
        p = pairs['queries'][qid]
        start = time.perf_counter()
        evidence = [CandidateEvidence(rid, entry['ranked'][i][1], n, n / m if m else 0.0)
                    for i, (rid, n, m, _) in enumerate(p['pairs'][:config.k])]
        head = rerank_candidates(evidence, config)
        # Same head/tail convention as hybrid.fuse_rerank.
        ranked = [[rid, 2.0 + score] for rid, score in head] + entry['ranked'][config.k:]
        elapsed = time.perf_counter() - start
        scoring_seconds += elapsed
        timings = entry['timings']
        out[qid] = {'ranked': ranked, 'timings': {
            'extract': timings['extract'] + p['extract'],
            'search': timings['search'] + elapsed,
            'verify': sum(row[3] for row in p['pairs'][:config.k]),
        }}
    return out, scoring_seconds


def load_candidate_evidence(path, split):
    """Convert Vamsi's self-contained candidate export to the internal pair representation."""
    data = json.loads(Path(path).read_text())
    meta = data['meta']
    if data.get('schema_version') != 1 or meta.get('split') != split.name:
        raise ValueError('Candidate schema or split mismatch')
    if set(data['queries']) != set(split.ground_truth):
        raise ValueError('Candidate query coverage differs from split')
    k = meta['k']
    if not isinstance(k, int) or k < 1 or meta['top_k'] != k:
        raise ValueError('Standalone export must contain the complete saved top-k')
    refs = {r.image_id for r in split.references}
    salad_queries, pair_queries = {}, {}
    for qid, entry in data['queries'].items():
        candidates = entry['candidates']
        if len(candidates) != k:
            raise ValueError('Incomplete candidate list')
        ids = [c['ref_id'] for c in candidates]
        if len(set(ids)) != k or not set(ids) <= refs:
            raise ValueError('Duplicate or unknown reference ID')
        scores = [c['salad_score'] for c in candidates]
        if any(not math.isfinite(v) or not -1.001 <= v <= 1.001 for v in scores) or any(a < b for a,b in zip(scores,scores[1:])):
            raise ValueError('Invalid or unsorted cosine scores')
        rows = []
        for c in candidates:
            n,m = c['inliers'], c['num_matches']
            if any(isinstance(v,bool) or not isinstance(v,int) or v < 0 for v in (n,m)) or n > m:
                raise ValueError('Invalid geometric counts')
            ratio = n/m if m else 0.0
            if not math.isfinite(c['inlier_ratio']) or not math.isclose(c['inlier_ratio'],ratio,abs_tol=1e-9):
                raise ValueError('Inlier ratio disagrees with counts')
            rows.append([c['ref_id'],n,m,_seconds(c['verify_s'])])
        t = entry['timings']
        for stage in ('salad_extract','salad_search','sift_extract','verify_total'):
            _seconds(t[stage])
        if not math.isclose(sum(r[3] for r in rows),t['verify_total'],rel_tol=1e-6,abs_tol=1e-6):
            raise ValueError('Verification total disagrees with candidate timings')
        salad_queries[qid] = {'ranked': [[c['ref_id'],c['salad_score']] for c in candidates],
                              'timings': {'extract':t['salad_extract'],'search':t['salad_search']}}
        pair_queries[qid] = {'extract':t['sift_extract'],'pairs':rows}
    # Original exports omit SALAD feature config: do not invent it.
    salad_meta = {'method':'salad','split':split.name,'method_config':None,
                  'source_candidate_meta':meta}
    return ({'meta':salad_meta,'queries':salad_queries},
            {'signature':{'version':1,'split':split.name,'max_k':k,'sift':meta['sift_config']},
             'queries':pair_queries})
