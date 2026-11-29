import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from src.methods.adaptive import AdaptiveConfig
from src.methods.adaptive_io import load_evidence, rescore
from src.utils.rankings import save_rankings, load_rankings


def fixture_files(tmp_path, name='toy', query_ids=None, ref_ids=None):
    query_ids = query_ids or ['q']
    ref_ids = ref_ids or ['a', 'b', 'c', 'd', 'e']
    salad_path = tmp_path / 'salad.json'
    pairs_path = tmp_path / 'pairs.json'
    queries = {q: {'ranked': [[r, 1-i*.001] for i,r in enumerate(ref_ids)],
                   'timings': {'extract': .01, 'search': .02}} for q in query_ids}
    save_rankings(salad_path, {'method':'salad', 'split':name, 'method_config':{}}, queries)
    pairs = {'signature': {'version':1, 'split':name, 'max_k':2, 'sift':{}},
             'queries': {q: {'extract':.03, 'pairs':[[ref_ids[0],0,0,.04], [ref_ids[1],20,40,.05]]}
                         for q in query_ids}}
    pairs_path.write_text(json.dumps(pairs))
    split = SimpleNamespace(name=name, ground_truth={q: [ref_ids[1]] for q in query_ids},
                            references=[SimpleNamespace(image_id=r) for r in ref_ids])
    return salad_path, pairs_path, split


def test_adapter_and_tail_runtime(tmp_path):
    a,b,split = fixture_files(tmp_path)
    salad,pairs = load_evidence(a,b,split)
    cfg = AdaptiveConfig('threshold','inlier_ratio',.4,1,1,2)
    out,seconds = rescore(salad,pairs,cfg)
    assert [r for r,_ in out['q']['ranked']] == ['b','a','c','d','e']
    assert out['q']['timings']['extract'] == pytest.approx(.04)
    assert out['q']['timings']['verify'] == pytest.approx(.09)
    assert out['q']['timings']['search'] >= .02
    assert seconds >= 0
    path = save_rankings(tmp_path/'out.json',{},out)
    load_rankings(path)  # Head remains above tail under the common validator.


@pytest.mark.parametrize('failure',['missing_query','candidate_order','counts','negative_time','duplicate'])
def test_reject_corrupt_evidence(tmp_path, failure):
    a,b,split = fixture_files(tmp_path)
    p=json.loads(b.read_text())
    if failure=='missing_query': p['queries']={}
    if failure=='candidate_order': p['queries']['q']['pairs'].reverse()
    if failure=='counts': p['queries']['q']['pairs'][1][1]=100
    if failure=='negative_time': p['queries']['q']['extract']=-1
    if failure=='duplicate': p['queries']['q']['pairs'][1][0]='a'
    b.write_text(json.dumps(p))
    with pytest.raises(ValueError): load_evidence(a,b,split)


def test_tune_then_frozen_apply_cli(tmp_path):
    from src.datasets.base import load_split
    root=Path(__file__).resolve().parents[1]
    paths={}
    for name in ('nordland_val','nordland_dev1'):
        split=load_split(name)
        directory=tmp_path/name
        directory.mkdir()
        a,b,_=fixture_files(directory,name,[q.image_id for q in split.queries],
                            [r.image_id for r in split.references[:5]])
        paths[name]=(a,b)
    grid=tmp_path/'grid.json'
    grid.write_text(json.dumps([dict(mode='threshold',confidence='inliers',threshold=10,
                                    scale=1,max_weight=.5,k=2)]))
    frozen=tmp_path/'frozen.json'
    output=tmp_path/'out.json'
    def run(action,name,extra=()):
        a,b=paths[name]
        return subprocess.run([sys.executable,str(root/'scripts/run_adaptive.py'),action,
            '--split',name,'--salad',str(a),'--pairs',str(b),'--frozen',str(frozen),
            '--output',str(output),*extra],capture_output=True,text=True,cwd=root)
    result=run('tune','nordland_val',['--grid',str(grid)])
    assert result.returncode==0,result.stderr
    original=frozen.read_bytes()
    result=run('apply','nordland_dev1')
    assert result.returncode==0,result.stderr
    assert frozen.read_bytes()==original
    assert load_rankings(output)['meta']['method']=='adaptive'
    result=run('tune','nordland_dev1',['--grid',str(grid)])
    assert result.returncode!=0


def test_standalone_candidate_adapter(tmp_path):
    from src.methods.adaptive_io import load_candidate_evidence
    split=SimpleNamespace(name='toy',ground_truth={'q':['a']},references=[SimpleNamespace(image_id='a')])
    data={'schema_version':1,'meta':{'split':'toy','k':1,'top_k':1,'sift_config':{}},
          'queries':{'q':{'timings':{'salad_extract':.1,'salad_search':.1,'sift_extract':.1,'verify_total':.2},
                         'candidates':[{'ref_id':'a','salad_score':.9,'inliers':5,'num_matches':10,'inlier_ratio':.5,'verify_s':.2}]}}}
    path=tmp_path/'candidate.json'
    path.write_text(json.dumps(data))
    salad,pairs=load_candidate_evidence(path,split)
    assert pairs['queries']['q']['pairs']==[['a',5,10,.2]]
    assert salad['queries']['q']['ranked']==[['a',.9]]
    data['queries']['q']['candidates'][0]['inlier_ratio']=.8
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='ratio'): load_candidate_evidence(path,split)
