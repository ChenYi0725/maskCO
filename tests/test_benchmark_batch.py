from dataclasses import replace
from pathlib import Path
import json
import pytest
from benchmarks.config import BenchmarkConfig
from benchmarks.common import read_json, read_jsonl, file_hash
from scripts.run_all_benchmarks import main, run_batch


def test_default_plan_covers_all_strategies_and_experiments(tmp_path, capsys):
    path = tmp_path / 'plan.json'
    assert main(['--dry-run', '--plan-file', str(path), '--output', str(tmp_path / 'not-created')]) == 0
    plan = read_json(path)
    assert plan['evaluation_jobs'] == 19 * 12
    assert plan['shared_source_training_runs'] == 19
    assert len({r['experiment_id'] for r in plan['jobs']}) == 12
    assert not (tmp_path / 'not-created').exists()
    capsys.readouterr()


def test_mock_batch_keeps_numbers_figures_failures_and_previous_attempts(tmp_path):
    root = tmp_path / 'batch'
    cfg = BenchmarkConfig(output=str(root), backend='mock', strategies=['M0', 'M1'],
                          curriculum=[False], experiments=['E1', 'E2'], bootstrap_samples=10)
    assert run_batch(cfg, formats=('png', 'svg', 'pdf')) == 0
    state = read_json(root / 'batch_state.json')
    assert len(state['latest']) == 4 and state['status'] == 'partial'
    e1 = state['latest']['M1:False:42:E1']
    snapshot = root / e1['snapshot']
    for filename in ('summary.csv', 'conclusions.json', 'conclusions.csv', 'conclusions.md',
                     'report.md', 'analysis.json', 'snapshot_manifest.json', 'figures/status.png',
                     'figures/status.svg', 'figures/status.pdf'):
        assert (snapshot / filename).is_file(), filename
    assert any(row['paired_vs_M0']['common_count'] > 0 for row in read_json(snapshot / 'summary.json')['summary'] if row['strategy_id'] == 'M1')
    unsupported = root / state['latest']['M0:False:42:E2']['snapshot']
    assert (unsupported / 'figures/no-results.png').exists()
    assert read_json(unsupported / 'conclusions.json')['primary_job']['status'] == 'unsupported'
    old_hash = file_hash(snapshot / 'conclusions.json')
    assert run_batch(cfg, formats=('png',), resume=True) == 0
    resumed = read_json(root / 'batch_state.json')
    assert resumed['latest']['M1:False:42:E1']['snapshot'] == e1['snapshot']
    assert file_hash(snapshot / 'conclusions.json') == old_hash
    assert run_batch(replace(cfg, skip_completed=False), formats=('svg',), resume=True) == 0
    rerun = read_json(root / 'batch_state.json')
    assert rerun['latest']['M1:False:42:E1']['snapshot'] != e1['snapshot']
    assert file_hash(snapshot / 'conclusions.json') == old_hash
    assert len(read_jsonl(root / 'batch_results.jsonl')) == 10  # 4 first + 2 unsupported retry + 4 explicit reruns


def test_full_batch_cannot_start_implicitly(tmp_path):
    with pytest.raises(ValueError, match='allow-full-training'):
        run_batch(BenchmarkConfig(profile='full', output=str(tmp_path / 'full')))
    assert not (tmp_path / 'full').exists()


def test_changed_resume_configuration_rejected(tmp_path):
    from argparse import Namespace
    from scripts.run_all_benchmarks import build_config
    from benchmarks.common import write_json
    root = tmp_path / 'existing'
    write_json(root / 'batch_config.json', BenchmarkConfig().to_dict())
    args = Namespace(resume=str(root), config=None, strategy=['M4'], experiment=None, seed=None,
                     curriculum=None, backend=None, rerun_completed=False, fail_fast=False,
                     allow_full_training=False)
    with pytest.raises(ValueError, match='configuration changed'):
        build_config(args)


def test_console_proxy_can_outlive_logfile():
    import io
    from scripts.run_all_benchmarks import Tee
    terminal, logfile = io.StringIO(), io.StringIO()
    proxy = Tee(terminal, logfile)
    proxy.write('during run\n')
    logfile.close()
    proxy.write('after run\n')
    proxy.close()
    assert 'after run' in terminal.getvalue()
