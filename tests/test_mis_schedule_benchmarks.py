import json

import numpy as np
import pytest

from benchmarks.common import write_json
from masking import Masker, MaskingConfig
from scripts.run_all_benchmarks import main as run_batch
from scripts.run_mis_schedule_benchmarks import build_schedule_config, main


def test_mis_schedule_dry_run_and_combined_ramps(tmp_path, capsys):
    manifest = tmp_path / 'source.json'
    write_json(manifest, {'graphs': []})
    base = tmp_path / 'all_benchmarks.json'
    write_json(base, {'manifest': str(manifest), 'source_size': 64})
    assert main(['--base-config', str(base), '--dry-run']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['evaluation_jobs'] == 168
    assert report['gradient_updates_upper_bound'] == 12_096_000
    assert report['transfer_runs_upper_bound'] == 0
    assert {job['strategy'] for job in report['jobs']} == {
        'M0_matched', 'M1', 'M1_uniform_down', 'M1_uniform_up', 'M2', 'M2_k_up',
        'M3', 'M3_uniform_down', 'M3_uniform_up', 'M3_k_up', 'M3_uniform_down_k_up',
        'M3_uniform_05', 'M3_uniform_03',
        'M14', 'M14_uniform_down', 'M14_uniform_up',
        'M16', 'M16_uniform_down', 'M16_uniform_up', 'M16_tau_up', 'M16_uniform_down_tau_up',
    }
    assert {job['experiment_id'] for job in report['jobs']} == {'E1', 'E2', 'E3', 'E4', 'E8', 'E9', 'E10', 'E11'}
    assert all(job['curriculum'] is False and job['seed'] == 42 for job in report['jobs'])

    config = build_schedule_config(base)
    merged = tmp_path / 'merged.json'
    batch_plan = tmp_path / 'plan.json'
    write_json(merged, config.to_dict())
    assert run_batch(['--config', str(merged), '--dry-run', '--plan-file', str(batch_plan)]) == 0
    assert json.loads(batch_plan.read_text())['jobs'] == report['jobs']
    labels = np.array([1, 0, 1, 0, 1])
    adjacency = np.eye(5, k=1) + np.eye(5, k=-1)
    valid = np.ones(5, dtype=bool)
    model_scores = dict(scores=np.linspace(0.1, 0.9, 5), reliable=valid)
    progress_points = [0., .249, .25, .5, .749, .75, 1.]
    for method, field, expected in [('M3_uniform_down_k_up', 'k', [2, 2, 3, 3, 3, 4, 4]),
                                    ('M16_uniform_down_tau_up', 'tau', [.25 + 1.75 * p for p in progress_points])]:
        masker = Masker(MaskingConfig(**config.method_config(method, False)))
        for p, value in zip(progress_points, expected):
            removal, _, diag = masker.sample(adjacency, labels, valid, .5, np.random.default_rng(5),
                                             progress=p, model_scores=model_scores,
                                             budget_rng=np.random.default_rng(2))
            assert removal.sum() == diag['K'] == 1
            assert diag['uniform_fraction'] == pytest.approx(1 - p)
            assert diag[field] == pytest.approx(value)

    cases = {'M14_uniform_up': [0., .5, 1.], 'M16_uniform_up': [0., .5, 1.],
             'M3_uniform_05': [.5] * 3, 'M3_uniform_03': [.3] * 3}
    for method, fractions in cases.items():
        masker = Masker(MaskingConfig(**config.method_config(method, False)))
        for p, fraction in zip([0., .5, 1.], fractions):
            removal, _, diag = masker.sample(adjacency, labels, valid, .5, np.random.default_rng(5),
                                             progress=p, model_scores=model_scores,
                                             budget_rng=np.random.default_rng(2))
            assert diag['actual_strategy'] == masker.config.strategy
            assert diag['uniform_fraction'] == pytest.approx(fraction)
            assert removal.sum() == diag['K'] == 1
