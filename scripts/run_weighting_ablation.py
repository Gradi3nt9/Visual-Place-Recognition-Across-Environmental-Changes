"""Reproduce dev1 weighting comparisons from validation-selected frozen settings."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.base import load_split
from src.evaluation.recall import evaluate_recall
from src.evaluation.runtime import summarize_runtime
from src.methods.adaptive import AdaptiveConfig
from src.methods.adaptive_io import file_hash, load_candidate_evidence, rescore
from src.methods.hybrid import fuse_rerank
from src.utils.rankings import save_rankings
from src.utils.repro import run_metadata


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--selection', default='configs/ablation_frozen.json')
    ap.add_argument('--adaptive', default='configs/adaptive_frozen.json')
    ap.add_argument('--results', default='results')
    args = ap.parse_args()
    selection = json.loads(Path(args.selection).read_text())
    frozen = json.loads(Path(args.adaptive).read_text())
    if selection.get('tuned_split') != 'nordland_val' or frozen.get('tuned_split') != 'nordland_val':
        raise ValueError('Only validation-selected configurations are allowed')
    split = load_split('nordland_dev1')
    salad, pairs = load_candidate_evidence(args.candidates, split)
    if pairs['signature']['sift'] != frozen['sift_config']:
        raise ValueError('SIFT settings differ from validation')
    k = selection['k']
    if k > pairs['signature']['max_k']:
        raise ValueError('Not enough candidate evidence')
    threshold = AdaptiveConfig(**selection['threshold_selected']['config'])
    sigmoid = AdaptiveConfig(**frozen['config'])
    if threshold.k != k or sigmoid.k != k:
        raise ValueError('Weighting ablation requires equal K')
    fixed_weight = selection['fixed_selected']['weight']
    fixed, _ = rescore(salad, pairs, threshold)
    for qid, entry in salad['queries'].items():
        start = time.perf_counter()
        fixed[qid]['ranked'] = fuse_rerank(entry['ranked'],
            [r[1] for r in pairs['queries'][qid]['pairs'][:k]], fixed_weight)
        fixed[qid]['timings']['search'] = entry['timings']['search'] + time.perf_counter() - start
    methods = [('fixed', fixed, {'k':k,'weight':fixed_weight}),
               ('threshold',rescore(salad,pairs,threshold)[0],asdict(threshold)),
               ('sigmoid',rescore(salad,pairs,sigmoid)[0],asdict(sigmoid))]
    rows=[]
    root=Path(args.results)
    source_meta=salad['meta']['source_candidate_meta']
    for name, queries, config in methods:
        meta={'method':name,'split':split.name,'method_config':config,'limit':None,
              'top_k':source_meta['top_k'],
              'index_seconds':source_meta['salad_index_seconds']+source_meta['sift_index_seconds'],
              'source_candidate_meta':source_meta,'candidate_sha256':file_hash(args.candidates),
              'selection_sha256':file_hash(args.selection),'adaptive_sha256':file_hash(args.adaptive),
              'runtime_note':'Saved T4 SALAD plus CPU geometry and local fusion: mixed-machine component estimate.',
              **run_metadata()}
        save_rankings(root/'rankings'/f'nordland_dev1__{name}_ablation.json',meta,queries)
        ev=evaluate_recall(queries,split.ground_truth,[1,5,10])
        row={'method':name,'K':k,**{f'R@{v}':round(100*ev['recall'][v],2) for v in (1,5,10)},
             'total_ms':round(1000*summarize_runtime(queries)['total']['mean'],1)}
        rows.append(row)
    table=root/'tables'/'weighting_ablation.csv'
    table.parent.mkdir(parents=True,exist_ok=True)
    with table.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    columns=list(rows[0])
    lines=['| '+' | '.join(columns)+' |','|'+'---|'*len(columns)]
    lines += ['| '+' | '.join(str(row[c]) for c in columns)+' |' for row in rows]
    table.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    main()
