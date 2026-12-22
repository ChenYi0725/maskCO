from pathlib import Path
import pytest
from benchmarks.common import read_json, read_jsonl
from benchmarks.config import BenchmarkConfig
from benchmarks.runner import Runner, plan
from scripts.run_all_benchmarks import main

PRESET = Path(__file__).resolve().parents[1] / 'configs/benchmarks/server_m18_clique_overrides.json'


def test_exact_method_matrix_and_budget(tmp_path):
    config = BenchmarkConfig(**read_json(PRESET))
    assert len(config.methods()) == 12
    assert config.methods()[0] == ('M0', True, 42)
    assert set(config.methods()) == {(s, True, 42) for s in config.strategies} | {('M16', False, 42)}
    for s, c, seed in config.methods():
        assert config.method_config(s, c)['curriculum'] == c
    p = plan(config)
    assert p['evaluation_jobs'] == 132
    assert p['shared_source_training_runs'] == 12
    assert p['additional_subset_training_runs'] == 12
    assert p['additional_reference_tier_runs'] == 12
    assert p['transfer_runs_upper_bound'] == 12
    assert p['gradient_updates_upper_bound'] == 7032000
    output = tmp_path / 'plan.json'
    assert main(['--config', str(PRESET), '--dry-run', '--plan-file', str(output)]) == 0
    assert read_json(output)['evaluation_jobs'] == 132
    assert {(r['strategy'], r['curriculum'], r['seed']) for r in read_json(output)['jobs']} == set(config.methods())


@pytest.mark.parametrize('direct', [False, True])
def test_e7_maxclique_finetune_only_and_legacy_baseline(tmp_path, direct):
    config = BenchmarkConfig(output=str(tmp_path), backend='mock', experiments=['E7'],
        strategies=['M0'], transfer_targets=['maxclique'], transfer_policies=['finetune'],
        transfer_direct_baselines=direct)
    runner = Runner(config)
    runner.prepare()
    job = runner.execute('E7', 'M0', False, 42)
    assert job['status'] == 'completed'
    rows = read_jsonl(tmp_path / 'jobs' / job['job_id'] / 'instance_results.jsonl')
    assert rows and {r['task'] for r in rows} == {'maxclique'}
    policies = {r['condition']['policy'] for r in rows}
    assert policies == ({'finetune', 'direct_reduction_baseline'} if direct else {'finetune'})


def test_legacy_matrix_and_invalid_override():
    assert BenchmarkConfig(strategies=['M0', 'M0_matched'], curriculum=[False, True]).methods() == [
        ('M0', False, 42), ('M0_matched', False, 42)]
    with pytest.raises(ValueError, match='method_curriculum'):
        BenchmarkConfig(method_curriculum={'M0': [1]})
