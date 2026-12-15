from dataclasses import replace
import itertools
import numpy as np
import pytest
from benchmarks.config import BenchmarkConfig
from benchmarks.common import digest,MissingReference
from benchmarks.datasets import (generate_graph,make_record,exact_mis,greedy,adjacency,prepare,
                                 validate_manifest,nested_subsets,perturb,repair,reference_tier,export_npz,import_npz)
from benchmarks.metrics import feasible
from benchmarks.transfer import target_record,project


@pytest.mark.parametrize('n',range(1,9))
def test_exact_matches_enumeration(n):
    a,_=generate_graph(n,'er',n,expected_degree=min(3,n-1))
    x,_=exact_mis(a)
    optimum=max(sum(bits) for bits in itertools.product([0,1],repeat=n) if feasible(a,bits))
    assert x.sum()==optimum
    context=np.zeros(n,bool)
    context[0]=True
    conditional,_=exact_mis(a,context)
    assert conditional[0] and feasible(a,conditional)
    expected=max(sum(bits) for bits in itertools.product([0,1],repeat=n) if bits[0] and feasible(a,bits))
    assert conditional.sum()==expected


@pytest.mark.parametrize('family',['er','ba','ws','regular','sbm'])
def test_generators_reproducible_simple(family):
    a,p=generate_graph(12,family,77,4)
    b,q=generate_graph(12,family,77,4)
    np.testing.assert_array_equal(a,b)
    assert p==q and np.array_equal(a,a.T) and not np.diag(a).any()
    if family in ('regular','ws'):
        assert a.sum()==12*4
    if family=='ba':
        assert np.triu(a,1).sum()==2*(12-2)


def test_er_regimes_and_illegal_degree():
    _,p=generate_graph(100,'er',1,4)
    _,q=generate_graph(200,'er',1,4)
    assert p['p']==pytest.approx(4/99) and q['p']==pytest.approx(4/199)
    _,p=generate_graph(100,'er',1,4,probability=.15)
    _,q=generate_graph(200,'er',1,4,probability=.15)
    assert p['p']==q['p']==.15
    with pytest.raises(ValueError):
        generate_graph(2,'er',1,4)


def test_manifest_isolation_nested_tiers_and_roundtrip(tmp_path):
    c=BenchmarkConfig()
    payload=prepare(c,tmp_path/'manifest.json')
    again=prepare(c,tmp_path/'again.json')
    assert payload['manifest_hash']==again['manifest_hash']
    train=[r for r in payload['graphs'] if r['split']=='train']
    subsets=nested_subsets(train,[.25,.5,1.],42)
    ids=lambda rows:{r['graph_id'] for r in rows}
    assert ids(subsets['0.25'])<=ids(subsets['0.5'])<=ids(subsets['1.0'])
    r=dict(train[0]);r.update(graph_id='new',split='test')
    with pytest.raises(ValueError,match='leakage'):
        validate_manifest(train+[r])
    low=reference_tier(train[0],'remove_50',42)
    assert low['reference_value']<=train[0]['reference_value']
    assert feasible(adjacency(low),low['reference'])
    export_npz(train,tmp_path/'graphs.npz',tmp_path/'labels.npz')
    imported=import_npz(tmp_path/'graphs.npz',tmp_path/'labels.npz','train')
    for a,b in zip(train,imported):
        np.testing.assert_array_equal(adjacency(a),adjacency(b))
        assert a['reference']==b['reference']


@pytest.mark.parametrize('mode',['add','delete','rewire'])
def test_perturb_zero_mapping_simple_and_repair(mode):
    a,_=generate_graph(8,'er',42,3)
    x=greedy(a)
    zero,info=perturb(a,mode,0,42)
    np.testing.assert_array_equal(a,zero)
    assert info['actual_count']==0 and info['node_mapping']==list(range(8))
    changed,info=perturb(a,mode,.3,42)
    assert np.array_equal(changed,changed.T) and not np.diag(changed).any()
    fixed,d=repair(changed,x,42)
    assert feasible(changed,fixed) and np.all(fixed<=x)
    np.testing.assert_array_equal(repair(changed,x,42)[0],fixed)


def test_conflict_stress_and_empty_graph():
    a=np.zeros((4,4),bool);a[2,3]=a[3,2]=True
    initial=np.array([1,1,1,0])
    changed,info=perturb(a,'add',1,42,'conflict',initial)
    _,details=repair(changed,initial,42)
    assert details['initial_violations']>0 and details['repair_removed']>0
    _,info=perturb(np.zeros((3,3),bool),'add',.2,42)
    assert info['actual_count']==0


def test_composition_additivity_and_same_block_instances():
    d,params=generate_graph(9,'composition',42,pattern='disjoint',blocks=3,block_size=3)
    c,other=generate_graph(9,'composition',42,pattern='chain',blocks=3,block_size=3)
    assert params['motifs']==other['motifs']
    for i in range(3):
        sl=slice(3*i,3*i+3)
        np.testing.assert_array_equal(d[sl,sl],c[sl,sl])
    assert exact_mis(d)[0].sum()==sum(exact_mis(d[i:i+3,i:i+3])[0].sum() for i in (0,3,6))
    assert np.triu(c,1).sum()==np.triu(d,1).sum()+2


@pytest.mark.parametrize('task',['mvc','maxclique'])
def test_reduction_correctness(task):
    a,p=generate_graph(8,'er',12,3)
    r=make_record(a,'test','er',12,p)
    target=target_record(r,task)
    assert feasible(adjacency(target),target['reference'],task)
    assert target['reference_value']==(8-r['reference_value'] if task=='mvc' else r['reference_value'])
    assert feasible(adjacency(target),project(adjacency(target),np.arange(8),task),task)


def test_exact_limits_and_reference_failures(tmp_path):
    with pytest.raises(MissingReference):
        exact_mis(np.zeros((30,30)),max_nodes=20)
    with pytest.raises(MissingReference):
        prepare(BenchmarkConfig(profile='screening'),tmp_path/'missing.json')


def test_external_reference_protocol_and_cache(tmp_path):
    import sys
    from benchmarks.datasets import external_reference
    wrapper=tmp_path/'solver.py'
    wrapper.write_text("import json,sys\ngraph=json.load(open(sys.argv[1]))\nx=[0]*graph['N']\nx[0]=1\njson.dump(dict(solution=x,status='feasible',proven_optimal=False,provenance='unit_test_only'),open(sys.argv[2],'w'))\n")
    solver=dict(version='test-v1',command=[sys.executable,str(wrapper),'{graph}','{output}'])
    a=np.zeros((3,3),bool)
    x,info=external_reference(a,solver,5,tmp_path/'cache')
    y,again=external_reference(a,solver,5,tmp_path/'cache')
    np.testing.assert_array_equal(x,y)
    assert info==again and not info['proven_optimal']
    record=make_record(a,'test','er',0,{},exact_limit=0,reference_solver=solver,reference_cache=tmp_path/'cache')
    assert not record['proven_optimal'] and record['reference_value']==1


def test_greedy_tier_does_not_hide_better_than_reference():
    a=np.zeros((3,3),bool)
    record=make_record(a,'train','er',0,{},reference=[1,0,0],reference_provenance='weak_reference')
    tier=reference_tier(record,'greedy',42)
    assert tier['reference_value']==3 and tier['tier_objective_delta']==2
    assert record['reference_value']==1
