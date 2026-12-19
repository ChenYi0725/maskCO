from dataclasses import replace
import numpy as np
import pytest
from benchmarks.config import BenchmarkConfig
from benchmarks.datasets import generate_graph, exact_mis, make_record, external_reference
from benchmarks.experiments import evaluation_cases, context_cases
from benchmarks.reference_solver import solve_highs, conditional_reference


@pytest.mark.parametrize('n', [0, 1, 6, 11])
def test_highs_matches_exact(n):
    a, _ = generate_graph(n, 'er', 42, min(3,max(0,n-1)))
    result = solve_highs(a, 3, require_optimal=True)
    assert result['proven_optimal']
    assert sum(result['solution']) == exact_mis(a)[0].sum()


def test_reference_cache_and_tamper(tmp_path, monkeypatch):
    a, _ = generate_graph(10, 'er', 12, 3)
    solver = dict(backend='scipy_highs')
    first, info = external_reference(a, solver, 3, tmp_path)
    monkeypatch.setattr('benchmarks.reference_solver.solve_highs', lambda *a, **k: pytest.fail('Cache missed'))
    second, again = external_reference(a, solver, 3, tmp_path)
    np.testing.assert_array_equal(first, second)
    assert info == again
    from benchmarks.common import read_json, write_json
    path = next(tmp_path.glob('*.json'))
    corrupted = read_json(path)
    corrupted['solution'] = [1]*len(a)
    write_json(path, corrupted)
    with pytest.raises(ValueError, match='Invalid cached'):
        external_reference(a, solver, 3, tmp_path)


def test_conditional_highs_matches_retained_exact(tmp_path):
    a, _ = generate_graph(12, 'er', 7, 3)
    retained = np.zeros(12, bool)
    retained[0] = True
    c = BenchmarkConfig(exact_limit=0, reference_solver=dict(backend='scipy_highs'),
                        reference_cache=str(tmp_path))
    result = conditional_reference(a, retained, c)
    assert result['proven_optimal'] and result['solution'][0]
    assert result['value'] == exact_mis(a, retained)[0].sum()


def test_timeout_is_not_called_optimal(monkeypatch):
    from types import SimpleNamespace
    from benchmarks.common import MissingReference
    a, _ = generate_graph(9,'er',9,3)
    monkeypatch.setattr('benchmarks.reference_solver.milp', lambda *a, **k:
                        SimpleNamespace(status=1, x=None, mip_dual_bound=None, mip_gap=None))
    result = solve_highs(a,.001)
    assert not result['proven_optimal'] and result['status']=='timeout_with_incumbent'
    from benchmarks.metrics import feasible
    assert feasible(a,result['solution'])
    with pytest.raises(MissingReference):
        solve_highs(a,.001,require_optimal=True)


def test_e3_zero_reuses_reference_and_changed_uses_highs(tmp_path):
    a, p = generate_graph(12,'er',77,3)
    r = make_record(a,'test','er',77,p)
    c = BenchmarkConfig(exact_limit=0, perturbation_rates=[0.], perturbation_modes=['add'], output=str(tmp_path))
    cells = list(evaluation_cases('E3',c,[r],42))
    assert cells[0]['record']['reference'] == r['reference']
    c = replace(c, perturbation_rates=[.2], reference_solver=dict(backend='scipy_highs'))
    cells = list(evaluation_cases('E3',c,[r],42))
    assert cells[0]['record']['proven_optimal']
    contexts = list(context_cases(c,[r],42))
    assert all(cell['conditional_reference_info']['proven_optimal'] for cell in contexts)


def test_real_e3_e10_integration(tmp_path):
    from benchmarks.common import write_json, read_jsonl
    from benchmarks.runner import Runner
    records = []
    for seed, split in enumerate(['train','train','validation','test','confirmation']):
        a, params = generate_graph(28,'er',seed+71,3)
        records.append(make_record(a,split,'er',seed,params,exact_limit=0,
                       reference_solver=dict(backend='scipy_highs'), reference_cache=tmp_path/'cache'))
    manifest = tmp_path/'manifest.json'
    write_json(manifest,dict(graphs=records))
    c = BenchmarkConfig(profile='screening', manifest=str(manifest), output=str(tmp_path/'run'),
        experiments=['E3','E10'], strategies=['M0'], source_size=28, train_graphs=2,
        validation_graphs=1,test_graphs=1,confirmation_graphs=1,train_steps=2,batch_size=1,
        validation_every=1, exact_limit=0, reference_solver=dict(backend='scipy_highs'),
        reference_cache=str(tmp_path/'cache'), context_retention=[.5], nfe_budgets=[2,3])
    runner = Runner(c)
    runner.prepare()
    for experiment in ('E3','E10'):
        job = runner.execute(experiment,'M0',False,42)
        assert job['status']=='completed', job
    rows = [r for p in (tmp_path/'run'/'jobs').rglob('instance_results.jsonl') for r in read_jsonl(p)]
    context = [r for r in rows if r['condition'].get('phase')=='context']
    assert context and all(r['conditional_gap'] is not None for r in context)
    assert all(r['conditional_reference_info']['proven_optimal'] for r in context)
    assert all(r['conditional_gap_type']=='optimality_gap' for r in context)


def test_migrate_previous_rb_config(tmp_path):
    from scripts.prepare_reference_experiments import main
    from benchmarks.common import write_json, read_json
    original = BenchmarkConfig().to_dict()
    original.update(composition_patterns=['chain'],composition_blocks=[2],block_size=3)
    original['experiments'].append('E13')
    source, output = tmp_path/'old.json', tmp_path/'new.json'
    write_json(source, original)
    main(['--rb-config',str(source),'--rb-output',str(output),'--cache',str(tmp_path/'cache')])
    updated = BenchmarkConfig(**read_json(output))
    assert len(updated.experiments)==11 and updated.reference_solver['backend']=='scipy_highs'

