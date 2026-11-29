"""Tune on val or apply frozen adaptive parameters; reads saved evidence only."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.base import load_split
from src.evaluation.recall import evaluate_recall
from src.methods.adaptive import AdaptiveConfig
from src.methods.adaptive_io import file_hash, load_evidence, load_candidate_evidence, rescore
from src.utils.rankings import save_rankings
from src.utils.repro import run_metadata


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['tune', 'apply'])
    ap.add_argument('--split', required=True)
    ap.add_argument('--salad')
    ap.add_argument('--candidates', help='Self-contained top-K candidate export; replaces --salad/--pairs')
    ap.add_argument('--pairs')
    ap.add_argument('--grid', help='JSON list of explicit AdaptiveConfig objects (tune only)')
    ap.add_argument('--frozen', required=True, help='Selected config output (tune) or input (apply)')
    ap.add_argument('--output', required=True, help='Rankings JSON output')
    args = ap.parse_args()
    if args.action == 'tune' and (args.split != 'nordland_val' or not args.grid):
        ap.error('Tuning requires nordland_val and --grid')
    if args.action == 'apply' and (args.split not in ('nordland_dev1', 'nordland_full') or args.grid):
        ap.error('Frozen evaluation requires dev1/full and no --grid')
    split = load_split(args.split)
    if args.candidates:
        if args.salad or args.pairs:
            ap.error('Use --candidates OR --salad and --pairs')
        salad, pairs = load_candidate_evidence(args.candidates, split)
        sources = {'candidates_sha256': file_hash(args.candidates)}
    else:
        if not args.salad or not args.pairs:
            ap.error('Supply --candidates or both --salad and --pairs')
        salad, pairs = load_evidence(args.salad, args.pairs, split)
        sources = {'salad_sha256': file_hash(args.salad), 'pairs_sha256': file_hash(args.pairs)}
    if args.action == 'tune':
        grid = json.loads(Path(args.grid).read_text())
        if not isinstance(grid, list) or not grid:
            raise ValueError('Grid must be a nonempty list')
        trials = []
        # Deterministic ties: first listed configuration wins equal R@1.
        for values in grid:
            config = AdaptiveConfig(**values)
            out, _ = rescore(salad, pairs, config)
            ev = evaluate_recall(out, split.ground_truth, [1, 5])
            trials.append({'config': asdict(config), 'recall': ev['recall']})
        best = max(range(len(trials)), key=lambda i: trials[i]['recall'][1])
        frozen = {'version': 1, 'tuned_split': 'nordland_val', 'selection': 'R@1; ties: grid order',
                  'config': trials[best]['config'], 'trials': trials,
                  'normalization': 'per_query_minmax', 'confidence_aggregation': 'max',
                  'sift_config': pairs['signature']['sift'],
                  'salad_config': salad['meta']['method_config'],
                  'validation_sources': sources, 'salad_config_available': salad['meta']['method_config'] is not None, **run_metadata()}
        path = Path(args.frozen)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(frozen, indent=2))
    else:
        frozen = json.loads(Path(args.frozen).read_text())
        if frozen.get('version') != 1 or frozen.get('tuned_split') != 'nordland_val':
            raise ValueError('Need a val-selected frozen configuration')
        if frozen['sift_config'] != pairs['signature']['sift'] or frozen['salad_config'] != salad['meta']['method_config']:
            raise ValueError('Feature configurations differ from validation; do not silently mix experiments')
    config = AdaptiveConfig(**frozen['config'])
    out, seconds = rescore(salad, pairs, config)
    meta = {'method': 'adaptive', 'method_config': asdict(config), 'split': split.name,
            'split_counts': split.meta.get('counts'), 'top_k': min(len(e['ranked']) for e in out.values()),
            'limit': None, 'sources': sources, 'frozen_sha256': file_hash(args.frozen),
            'rescore_seconds': seconds, 'index_seconds': None,
            'runtime_note': 'Component sum from saved SALAD/pair timings plus local rescoring; may mix machines. Offline rescore time is not end-to-end runtime.',
            'salad_source_meta': salad['meta'], 'pairs_signature': pairs['signature'],
            'full_includes_validation': split.name == 'nordland_full', **run_metadata()}
    # Evaluator expects numeric index_seconds; zero means no indexing performed here.
    candidate_meta = salad['meta'].get('source_candidate_meta')
    meta['index_seconds'] = (candidate_meta['salad_index_seconds'] + candidate_meta['sift_index_seconds']) if candidate_meta else 0.0
    meta['index_note'] = 'Sum of saved component indexing times; may mix machines/cache states.' if candidate_meta else 'Original combined indexing unavailable; zero is a placeholder.'
    save_rankings(args.output, meta, out)
    print('Saved', args.output)
    print('Runtime and indexing combine saved components; inspect source metadata before reporting.')


if __name__ == '__main__':
    main()
