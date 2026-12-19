from dataclasses import replace
from itertools import product
import numpy as np
import pytest
from benchmarks.common import write_json, read_json, read_jsonl
from benchmarks.config import BenchmarkConfig, EXPERIMENTS
from benchmarks.datasets import generate_graph, make_record, validate_manifest, adjacency
from benchmarks.metrics import feasible, objective
from benchmarks.reference_solver import solve_maxcut, cached_highs
from benchmarks.transfer import project, target_data
from benchmarks.preparation import prepare_suite
from benchmarks.experiments import evaluation_cases, context_cases


@pytest.mark.parametrize('n',range(1,9))
def test_cut_milp_matches_enumeration(n):
    a,_=generate_graph(n,'er',n,min(3,n-1))
    result=solve_maxcut(a,5,require_optimal=True)
    optimum=max(objective(a,bits,'maxcut') for bits in product([0,1],repeat=n))
    assert objective(a,result['solution'],'maxcut')==optimum
    assert result['proven_optimal'] and result['solution'][0]==0


def test_cut_objective_validation_cache_and_projection(tmp_path):
    a=np.zeros((5,5),bool)
    a[0,1:]=True; a[1:,0]=True
    assert objective(a,[1,0,0,0,0],'maxcut')==4
    complete=np.ones((4,4),bool); np.fill_diagonal(complete,False)
    record=make_record(complete,'test','er',1,{},task='maxcut',reference_cache=tmp_path/'record')
    assert record['reference_value']==4 and sum(record['reference'])!=4
    validate_manifest([record])
    assert feasible(a,project(a,np.arange(5),'maxcut'),'maxcut')
    solver=dict(backend='scipy_highs')
    cached_highs(a,solver,5,tmp_path,task='mis')
    cached_highs(a,solver,5,tmp_path,task='maxcut')
    assert len(list(tmp_path.glob('*.json')))==2


def test_cover_reduction_preserves_bounds_and_trace():
    from benchmarks.transfer import cover_from_mis_result,target_record
    result=dict(solution=[1,0,0,0],objective=1,trace=[dict(objective=0,best=[0,0,0,0]),
                 dict(objective=1,best=[1,0,0,0])])
    cover=cover_from_mis_result(result,4)
    assert cover['objective']==3 and [e['objective'] for e in cover['trace']]==[4,3]
    assert cover['trace'][-1]['best']==cover['solution']
    assert result['trace'][0]['objective']==0
    a=np.ones((4,4),bool); np.fill_diagonal(a,False)
    r=make_record(a,'test','er',1,{})
    r['reference_solver_info']=dict(upper_bound=1)
    target=target_record(r,'mvc')
    assert target['reference_bounds']==dict(lower_bound=3,upper_bound=3)


def small_source():
    rows=[]
    for seed,split in enumerate(['train','train','validation','test','confirmation']):
        a,params=generate_graph(10,'er',seed+130,3)
        rows.append(make_record(a,split,'er',seed,params))
    return rows


def prepared(tmp_path):
    config=BenchmarkConfig(profile='screening',strategies=['M0'],train_graphs=2,validation_graphs=1,
        test_graphs=1,confirmation_graphs=1,source_family='er',source_size=10,test_sizes=[10,12],
        families=['er','ba','ws','regular','sbm'],reference_solver=dict(backend='scipy_highs'),
        reference_cache=str(tmp_path/'cache'),output=str(tmp_path/'run'),train_steps=2,batch_size=1,
        validation_every=1,transfer_steps=1,target_validation_every=1,nfe_budgets=[2,3],warmup_calls=0)
    return prepare_suite(config,small_source(),tmp_path/'prepared',ood_graphs=1,
                         target_train=2,target_validation=1,target_test=1)


def test_prepared_scope_degree_controls_and_targets(tmp_path):
    c,report=prepared(tmp_path)
    rows=read_json(c.manifest)['graphs']
    assert report['evaluation_instances']=={'E1':1,'E5':4,'E6':5}
    assert len(list(evaluation_cases('E1',c,rows,42)))==1
    assert len(list(evaluation_cases('E3',c,rows,42)))==16
    assert len(list(context_cases(c,rows,42)))==6
    e6=list(evaluation_cases('E6',c,rows,42))
    assert all(case['condition']['degree_matched'] for case in e6)
    targets=read_json(c.transfer_manifest)['graphs']
    assert {r['task'] for r in targets}=={'mvc','maxclique','maxcut'}
    assert not ({r['content_hash'] for r in targets} & {r['content_hash'] for r in rows})


def test_all_eleven_prepared_real_model(tmp_path):
    from benchmarks.runner import Runner
    c,_=prepared(tmp_path)
    jobs=Runner(c).run()
    assert {j['experiment_id'] for j in jobs}==set(EXPERIMENTS)
    assert all(j['status']=='completed' for j in jobs),[(j['experiment_id'],j['failure_reason']) for j in jobs]
    rows=[row for p in (tmp_path/'run'/'jobs').glob('*/instance_results.jsonl') for row in read_jsonl(p)]
    cuts=[r for r in rows if r['task']=='maxcut']
    assert cuts and {r['condition']['policy'] for r in cuts}=={
        'scratch','frozen_encoder','finetune','direct_projection_baseline'}
    assert all(r['feasible'] and r['gap'] is not None for r in cuts)


def test_induced_official_import_and_cli(tmp_path):
    from scripts.prepare_all_benchmarks import main
    edges=[]; labels=[]
    for seed in range(7):
        a,params=generate_graph(12,'er',seed+600,3)
        labels.append(make_record(a,'train','er',seed,params)['reference'])
        edges.append(np.argwhere(np.triu(a,1)))
    padded=np.zeros((7,max(map(len,edges)),2),np.int32)
    for i,e in enumerate(edges):
        padded[i,:len(e)]=e
    np.savez_compressed(tmp_path/'er_700_800_train_repaired.npz',edges=padded,
                        ids=np.arange(7),num_nodes=np.full(7,12))
    np.savez_compressed(tmp_path/'er_700_800_train_repaired_labels.npz',labels=np.array(labels))
    output=tmp_path/'suite'
    main(['--data-dir',str(tmp_path),'--output',str(output),'--source-nodes','10',
          '--train-graphs','2','--validation-graphs','1','--test-graphs','1','--confirmation-graphs','1',
          '--ood-graphs','1','--target-train-graphs','2','--target-validation-graphs','1',
          '--target-test-graphs','1','--test-sizes','10','12','--train-steps','2','--transfer-steps','1'])
    cfg=BenchmarkConfig(**read_json(output/'all_benchmarks.json'))
    rows=read_json(cfg.manifest)['graphs']
    source=[r for r in rows if 'original_N' in r['generator_params']]
    assert len(source)==5 and all(r['N']==10 and r['proven_optimal'] for r in source)
