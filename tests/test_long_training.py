from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from benchmarks.config import BenchmarkConfig,EXPERIMENTS
from benchmarks.common import write_json,read_json
from benchmarks.datasets import generate_graph,make_record
from scripts.configure_long_training import configure


PRESET=Path(__file__).resolve().parents[1]/'configs/benchmarks/server_long_overrides.json'


def test_m18_clique_binding_preserves_prepared_manifests(tmp_path):
    base = base_config(tmp_path)
    preset = PRESET.with_name('server_m18_clique_overrides.json')
    cfg, report = configure(base, tmp_path / 'm18-clique.json', preset)
    assert cfg.manifest == read_json(base)['manifest']
    assert cfg.transfer_manifest == read_json(base)['transfer_manifest']
    assert cfg.transfer_targets == ['maxclique']
    assert cfg.transfer_policies == ['finetune']
    assert not cfg.transfer_direct_baselines
    assert cfg.seeds == [42] and len(cfg.methods()) == 12
    assert {s for s, c, seed in cfg.methods() if c} == set(cfg.strategies)
    assert {s for s, c, seed in cfg.methods() if not c} == {'M16'}
    assert ('M16', False, 42) in cfg.methods()
    assert report['plan']['evaluation_jobs'] == 132
    assert report['plan']['gradient_updates_upper_bound'] == 7032000


def base_config(tmp_path):
    rows=[]
    for i,split in enumerate(['train','validation','test','confirmation']):
        a,p=generate_graph(8,'er',i+20,3)
        p['benchmark_scope']=['E1']
        rows.append(make_record(a,split,'er',i,p))
    for i,regime in enumerate(['expected_degree','fixed_p']):
        a,p=generate_graph(8,'er',i+110,3)
        p.update(benchmark_scope=['E5'],regime=regime)
        rows.append(make_record(a,'test','er',i,p))
    a,p=generate_graph(8,'er',300,3)
    p['benchmark_scope']=['E6']
    rows.append(make_record(a,'test','er',300,p))
    source=tmp_path/'source.json'
    target=tmp_path/'target.json'
    write_json(source,dict(graphs=rows))
    # Configuration validation needs target cohort counts, not new solver calls.
    write_json(target,dict(graphs=[dict(task=t,split=s) for t in ('mvc','maxclique','maxcut') for s in ('train','validation','test')]))
    cfg=BenchmarkConfig(profile='screening',source_family='er',source_size=8,test_sizes=[8],families=['er'],
                        manifest=str(source),transfer_manifest=str(target),train_graphs=1)
    base=tmp_path/'base.json'
    write_json(base,cfg.to_dict())
    return base


def test_long_budget_binding_all_strategies_and_data_notes(tmp_path):
    base=base_config(tmp_path)
    before=base.read_bytes()
    cfg,report=configure(base,tmp_path/'long.json',PRESET)
    assert base.read_bytes()==before
    assert cfg.profile=='full' and not cfg.full_training
    assert cfg.train_steps==192000 and cfg.transfer_steps==10000
    assert cfg.model['num_layers']==[6,12] and cfg.model['dtype']=='bfloat16'
    assert cfg.checkpoint_every_epochs==10 and cfg.solver_cache_size==2
    assert len(cfg.methods())==60 and set(cfg.experiments)==set(EXPERIMENTS)
    assert report['plan']['evaluation_jobs']==660
    assert report['plan']['gradient_updates_upper_bound']==39960000
    assert report['notes'] and not report['model_training_executed']
    assert cfg.manifest==read_json(base)['manifest']


def test_long_refuses_overwrite_and_missing_target_data(tmp_path):
    base=base_config(tmp_path)
    with pytest.raises(ValueError,match='separate'):
        configure(base,base,PRESET)
    raw=read_json(base); raw['transfer_manifest']=None
    write_json(base,raw)
    with pytest.raises(ValueError,match='complete'):
        configure(base,tmp_path/'long.json',PRESET)


def test_batch_keeps_matched_baseline_in_expanded_config(tmp_path):
    from scripts.run_all_benchmarks import main
    base=base_config(tmp_path)
    configure(base,tmp_path/'long.json',PRESET)
    plan=tmp_path/'plan.json'
    assert main(['--config',str(tmp_path/'long.json'),'--dry-run','--plan-file',str(plan)])==0
    assert read_json(plan)['evaluation_jobs']==660


def test_solver_cache_is_lru_and_bounded(tmp_path,monkeypatch):
    from benchmarks.runner import Runner
    import training
    from flax import nnx
    loads=[]
    def load(path):
        loads.append(path)
        return np.array([1]),None,None,SimpleNamespace(construct_model=lambda:None),None,None
    monkeypatch.setattr(training,'load_ckpt',load)
    monkeypatch.setattr(nnx,'graphdef',lambda x:'graph')
    monkeypatch.setattr('benchmarks.runner.ModelSolver',lambda *a:SimpleNamespace(parameters=a[1]))
    runner=Runner(BenchmarkConfig(solver_cache_size=2,output=str(tmp_path)))
    source=lambda key:dict(sha256=key,path=key)
    a=runner.solver(source('A'))
    runner.solver(source('B'))
    assert runner.solver(source('A')) is a
    runner.solver(source('C'))
    assert list(runner.solvers)==['A','C']
    runner.solver(source('B'))
    assert list(runner.solvers)==['C','B'] and loads==['A','B','C','B']
    with pytest.raises(ValueError,match='positive'):
        BenchmarkConfig(solver_cache_size=0)


def test_configured_attention_check_on_cpu(tmp_path,capsys):
    from scripts.check_benchmark_environment import main
    cfg=BenchmarkConfig()
    path=tmp_path/'config.json'
    write_json(path,cfg.to_dict())
    main(['--config',str(path)])
    assert 'configured_attention' in capsys.readouterr().out
