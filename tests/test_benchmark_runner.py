from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
from benchmarks.config import BenchmarkConfig,EXPERIMENTS,METHODS
from benchmarks.runner import Runner,plan
from benchmarks.common import read_json,read_jsonl,digest,write_json,Unsupported
from benchmarks.checkpoints import CheckpointRegistry
from benchmarks.reporting import summarize


def test_plan_full_guards_and_dry_run(tmp_path,capsys):
    from benchmarks.__main__ import main
    c=BenchmarkConfig(profile='full',strategies=METHODS,curriculum=[False,True],seeds=[42,43,44])
    planned=plan(c)
    assert planned['shared_source_training_runs']==57
    assert planned['evaluation_jobs']==12*57
    assert planned['hardware_seconds_estimate'] is None
    with pytest.raises(ValueError,match='explicit'):
        Runner(replace(c,output=str(tmp_path/'full'))).run()
    assert main(['--experiment','E1','--dry-run','--output',str(tmp_path/'not_created')])==0
    assert not (tmp_path/'not_created').exists()
    assert 'No jobs executed' in capsys.readouterr().out


def test_checkpoint_registry_hash_and_validation(tmp_path):
    registry=CheckpointRegistry(tmp_path)
    a,b=tmp_path/'a.ckpt',tmp_path/'b.ckpt'
    a.write_bytes(b'first');b.write_bytes(b'second')
    registry.register('run',a,1,'data','method',validation_gap=1)
    registry.register('run',b,2,'data','method',validation_gap=3)
    assert registry.resolve('run',selection='last')['step']==2
    assert registry.resolve('run',selection='best_validation')['step']==1
    with pytest.raises(FileNotFoundError):
        registry.resolve('run',expected_data_hash='different')
    b.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):
        registry.resolve('run')


def test_mock_suite_status_separation_skip_and_config_key(tmp_path):
    c=BenchmarkConfig(output=str(tmp_path),backend='mock',strategies=['M0'],transfer_targets=['mvc'],bootstrap_samples=30)
    first=Runner(c).run()
    by_id={r['experiment_id']:r for r in first}
    assert set(by_id)==set(EXPERIMENTS)
    assert by_id['E2']['status']=='unsupported'  # No fabricated training curve in mock mode.
    assert all(r['status']=='completed' for r in first if r['experiment_id']!='E2')
    rows=read_jsonl(tmp_path/'jobs'/by_id['E1']['job_id']/'instance_results.jsonl')
    assert rows and all(r['backend']=='mock' and r['source_checkpoint_hash'] is None for r in rows)
    second=Runner(c).run()
    again={r['experiment_id']:r for r in second}
    assert by_id['E1']['finished']==again['E1']['finished']
    altered=Runner(replace(c,experiments=['E1'],keep_rate=.2)).run()[0]
    assert altered['job_id']!=by_id['E1']['job_id']
    assert (tmp_path/'analysis.json').exists() and (tmp_path/'summary.csv').exists()


def test_missing_checkpoint_and_partial_results_preserved(tmp_path):
    c=BenchmarkConfig(output=str(tmp_path),experiments=['E1'],strategies=['M0'],checkpoint=str(tmp_path/'missing.ckpt'))
    result=Runner(c).run()
    assert result[0]['status']=='missing_checkpoint'
    summary=read_json(tmp_path/'summary.json')
    assert summary['instances']==0 and summary['jobs_by_status']['missing_checkpoint']==1


def test_missing_reference_is_not_synthetic_screening(tmp_path):
    c=BenchmarkConfig(profile='screening',output=str(tmp_path),experiments=['E5'],strategies=['M0'])
    result=Runner(c).run()
    assert result[0]['status']=='missing_reference'
    assert not (tmp_path/'dataset_manifest.json').exists()


def test_fail_fast_and_unsupported_task(tmp_path):
    c=BenchmarkConfig(output=str(tmp_path),experiments=['E1'],strategies=['M0'],task='tsp',fail_fast=True)
    with pytest.raises(Unsupported):
        Runner(c).run()
    jobs=[read_json(p) for p in (tmp_path/'jobs').glob('*/job.json')]
    assert jobs[0]['status']=='unsupported'


def test_all_real_experiments_end_to_end_and_freeze(tmp_path):
    c=BenchmarkConfig(output=str(tmp_path),strategies=['M0'],bootstrap_samples=30,
                      transfer_targets=['mvc','maxclique','maxcut'],update_stream=2,
                      time_budgets=[.000001],candidate_budgets=[2])
    result=Runner(c).run()
    by_id={r['experiment_id']:r for r in result}
    assert set(by_id)==set(EXPERIMENTS)
    assert all(r['status']=='completed' for r in result if r['experiment_id']!='E7'),[(r['experiment_id'],r['failure_reason']) for r in result]
    assert by_id['E7']['status']=='partial'
    blockers=read_jsonl(tmp_path/'jobs'/by_id['E7']['job_id']/'unsupported.jsonl')
    assert blockers[0]['task']=='maxcut'
    e7=read_jsonl(tmp_path/'jobs'/by_id['E7']['job_id']/'instance_results.jsonl')
    frozen=[r for r in e7 if r['condition']['policy']=='frozen_encoder']
    assert frozen and all(r['transfer']['encoder_hash_before']==r['transfer']['encoder_hash_after'] for r in frozen)
    target_metrics=next((tmp_path/'transfer').glob('*/transfer_train_metrics.jsonl'))
    assert read_jsonl(target_metrics)[-1]['validation_objective'] is not None
    for task in ('mvc','maxclique'):
        matched=[r for r in e7 if r['task']==task and r['condition']['policy'] in ('frozen_encoder','finetune')]
        assert len({r['transfer']['target_decoder_initialization_hash'] for r in matched})==1
        scratch=[r for r in e7 if r['task']==task and r['condition']['policy']=='scratch']
        assert all(not r['transfer']['source_weights_loaded'] for r in scratch)
    e1=read_jsonl(tmp_path/'jobs'/by_id['E1']['job_id']/'instance_results.jsonl')
    assert all(r['feasible'] and r['gap_type']=='optimality_gap' for r in e1)
    e2=read_jsonl(tmp_path/'jobs'/by_id['E2']['job_id']/'instance_results.jsonl')
    assert {r['step'] for r in e2}=={1,2}
    assert all(r['split']=='validation' for r in e2)
    e8=read_jsonl(tmp_path/'jobs'/by_id['E8']['job_id']/'instance_results.jsonl')
    assert any(r['status']=='timeout' for r in e8)
    assert all(r['nfe']==r.get('encoder_nfe',0)+r.get('decoder_nfe',0)+r.get('probe_nfe',0) for r in e8)
    # Only clean source + 50% subset + changed-reference tier; E1/E2/E3/E5/etc reuse.
    source_runs={r['run_id'] for r in CheckpointRegistry(tmp_path).entries() if r.get('role')!='target'}
    assert len(source_runs)<=3


def test_budget_rng_is_paired_across_strategies():
    from masking import Masker,MaskingConfig
    a=np.zeros((4,6,6));x=np.ones((4,6));valid=np.ones_like(x,bool)
    counts=[]
    for strategy in ['M1','M2','M4','M6','M12','M14','M16']:
        _,_,diagnostics=Masker(MaskingConfig(strategy=strategy)).sample(
            a,x,valid,.5,np.random.default_rng(1),budget_rng=np.random.default_rng(900))
        counts.append([d['K'] for d in diagnostics])
    assert all(v==counts[0] for v in counts)


def test_training_resume_matches_uninterrupted_m0(tmp_path,monkeypatch):
    import training.train_mis as original
    import jax
    from benchmarks.training import train_source
    from benchmarks.datasets import prepare
    from training import load_ckpt
    c=BenchmarkConfig(output=str(tmp_path),strategies=['M0'],experiments=['E2'],bootstrap_samples=10)
    records=prepare(c,tmp_path/'manifest.json')['graphs']
    train=[r for r in records if r['split']=='train']
    val=[r for r in records if r['split']=='validation']
    actual=original.train_mis
    registry=CheckpointRegistry(tmp_path)
    full=train_source(c,train,val,tmp_path/'full','full',registry,'M0',False,42,'data')
    def interrupted(*args,**kwargs):
        observe=kwargs['benchmark_callback']
        def crash_after_commit(event):
            observe(event)
            if event['step']==1:
                raise RuntimeError('simulated interruption after durable checkpoint')
        kwargs['benchmark_callback']=crash_after_commit
        return actual(*args,**kwargs)
    monkeypatch.setattr(original,'train_mis',interrupted)
    with pytest.raises(RuntimeError,match='simulated'):
        train_source(c,train,val,tmp_path/'resume','resume',registry,'M0',False,42,'data')
    monkeypatch.setattr(original,'train_mis',actual)
    resumed=train_source(c,train,val,tmp_path/'resume','resume',registry,'M0',False,42,'data')
    for left,right in zip(jax.tree.leaves(load_ckpt(full['path'])[:2]),jax.tree.leaves(load_ckpt(resumed['path'])[:2])):
        np.testing.assert_array_equal(left,right)
    metrics=read_jsonl(tmp_path/'resume/train_metrics.jsonl')
    assert [r['step'] for r in metrics]==[1,2]
    assert metrics[1]['training_seconds']>=metrics[0]['training_seconds']
