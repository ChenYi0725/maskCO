from dataclasses import replace
import pickle
from pathlib import Path
import numpy as np
import pytest

from benchmarks.config import BenchmarkConfig
from benchmarks.common import read_jsonl, file_hash
from common.progress import (atomic_pickle, save_progress, load_progress, previous_path,
                             epoch_checkpoint_due, restore_metrics)


def test_epoch_boundaries_round_to_completed_updates():
    assert [s for s in range(1, 11) if epoch_checkpoint_due(s, 10, 4, 1.)] == [3, 5, 8, 10]
    assert [s for s in range(1, 11) if epoch_checkpoint_due(s, 10, 4, 2.)] == [5, 10]
    assert epoch_checkpoint_due(2, 10, 4, 5., final_step=2)
    assert epoch_checkpoint_due(1, 2, 8, 1.)  # One update can cross several epochs.
    assert epoch_checkpoint_due(1, 100, 2, None)  # Historical source default.


@pytest.mark.parametrize('interval', [0, -1, float('nan'), float('inf')])
def test_invalid_intervals(interval):
    with pytest.raises(ValueError, match='checkpoint_every_epochs'):
        BenchmarkConfig(checkpoint_every_epochs=interval)


def test_progress_falls_back_and_failed_write_preserves_last_good(tmp_path, monkeypatch):
    import common.progress as module
    path = tmp_path / 'resume.pkl'
    save_progress(path, dict(step=1), keep_previous=True)
    save_progress(path, dict(step=2), keep_previous=True)
    assert load_progress(previous_path(path))['step'] == 1
    path.write_bytes(b'interrupted')
    with pytest.warns(RuntimeWarning, match='Recovered previous'):
        assert load_progress(path)['step'] == 1
    save_progress(path, dict(step=3), keep_previous=True)
    original = module.os.replace
    def fail_commit(source, destination):
        if Path(destination) == path:
            raise OSError('simulated power loss before commit')
        return original(source, destination)
    monkeypatch.setattr(module.os, 'replace', fail_commit)
    with pytest.raises(OSError, match='power loss'):
        save_progress(path, dict(step=4), keep_previous=True)
    assert load_progress(path)['step'] == 3
    assert not list(tmp_path.glob('*.tmp'))


def test_metrics_remove_uncommitted_and_partial_tail(tmp_path):
    path = tmp_path / 'metrics.jsonl'
    path.write_text('{"step":1}\n{"step":2}\n{"step":', encoding='utf-8')
    with pytest.warns(RuntimeWarning, match='interrupted metric tail'):
        assert restore_metrics(path, 1) == [dict(step=1)]
    assert read_jsonl(path) == [dict(step=1)]


def test_corrupted_checkpoint_uses_previous_progress(tmp_path):
    from benchmarks.training import validate_progress_checkpoint
    first, second = tmp_path / 'step1.ckpt', tmp_path / 'step2.ckpt'
    first.write_bytes(b'committed first checkpoint')
    second.write_bytes(b'committed second checkpoint')
    state = tmp_path / 'resume.pkl'
    save_progress(state, dict(step=1, checkpoint=str(first), checkpoint_sha256=file_hash(first)), validate_progress_checkpoint, keep_previous=True)
    save_progress(state, dict(step=2, checkpoint=str(second), checkpoint_sha256=file_hash(second)), validate_progress_checkpoint, keep_previous=True)
    second.write_bytes(b'torn write')
    with pytest.warns(RuntimeWarning, match='Recovered previous'):
        assert load_progress(state, validate_progress_checkpoint)['step'] == 1


def test_batch_cli_sets_epoch_interval_without_running(tmp_path, capsys):
    from scripts.run_all_benchmarks import main
    from benchmarks.common import read_json
    plan = tmp_path / 'plan.json'
    assert main(['--dry-run', '--save-every-epochs', '5', '--plan-file', str(plan)]) == 0
    capsys.readouterr()
    assert read_json(plan)['progress_saving']['every_epochs'] == 5.
    from argparse import Namespace
    from scripts.run_all_benchmarks import build_config
    args = Namespace(resume=None, config=None, output=str(tmp_path), strategy=['M0'], experiment=['E1'],
                     seed=[42], curriculum='off', backend='mock', rerun_completed=False, fail_fast=False,
                     allow_full_training=False, save_every_epochs=5.)
    assert build_config(args).checkpoint_every_epochs == 5.


def _data(config, tmp_path):
    from benchmarks.datasets import prepare
    records = prepare(config, tmp_path / 'manifest.json')['graphs']
    return [r for r in records if r['split'] == 'train'], [r for r in records if r['split'] == 'validation']


def test_source_periodic_checkpoints_resume_exactly(tmp_path, monkeypatch):
    import jax
    import training.train_mis as module
    from benchmarks.training import train_source
    from benchmarks.checkpoints import CheckpointRegistry
    from training import load_ckpt
    cfg = BenchmarkConfig(train_steps=4, validation_every=100, checkpoint_every_epochs=1., warmup_calls=0, checkpoint_retention='all')
    train, val = _data(cfg, tmp_path)
    registry = CheckpointRegistry(tmp_path)
    full = train_source(cfg, train, val, tmp_path / 'full', 'full', registry, 'M0', False, 42, 'data')
    assert [p.name for p in sorted((tmp_path / 'full').glob('step*.ckpt'))] == ['step3.ckpt', 'step4.ckpt']
    actual = module.train_mis
    def interrupt(*args, **kwargs):
        callback = kwargs['benchmark_callback']
        def observe(event):
            callback(event)
            if event['step'] == 3:
                raise RuntimeError('power loss after epoch 1 commit')
        kwargs['benchmark_callback'] = observe
        return actual(*args, **kwargs)
    monkeypatch.setattr(module, 'train_mis', interrupt)
    with pytest.raises(RuntimeError, match='power loss'):
        train_source(cfg, train, val, tmp_path / 'resume', 'resume', registry, 'M0', False, 42, 'data')
    monkeypatch.setattr(module, 'train_mis', actual)
    result = train_source(cfg, train, val, tmp_path / 'resume', 'resume', registry, 'M0', False, 42, 'data')
    for left, right in zip(jax.tree.leaves(load_ckpt(full['path'])[:2]), jax.tree.leaves(load_ckpt(result['path'])[:2])):
        np.testing.assert_array_equal(left, right)
    assert [r['step'] for r in read_jsonl(tmp_path / 'resume/train_metrics.jsonl')] == [1, 2, 3, 4]
    assert load_progress(tmp_path / 'resume/resume.pkl')['epoch'] == pytest.approx(4*2/6)


def test_target_epoch_resume_preserves_optimizer_and_frozen_encoder(tmp_path, monkeypatch):
    import jax
    import optax
    from flax import nnx
    from models import MISModelConfig
    import benchmarks.transfer as module
    from training import load_ckpt
    cfg = BenchmarkConfig(transfer_steps=4, target_validation_every=100, checkpoint_every_epochs=1., warmup_calls=0, checkpoint_retention='all')
    train, val = _data(cfg, tmp_path)
    train = [module.target_record(r, 'mvc') for r in train]
    val = [module.target_record(r, 'mvc') for r in val]
    _, source = nnx.split(MISModelConfig(**cfg.model).construct_model())
    full_model, full_info = module.finetune(cfg, source, train, 'frozen_encoder', 42, tmp_path / 'full', validation=val)
    actual = module.save_progress
    def interrupt(path, state, validator=None, **kwargs):
        actual(path, state, validator, **kwargs)
        if state['step'] == 3:
            raise RuntimeError('power loss after target epoch commit')
    monkeypatch.setattr(module, 'save_progress', interrupt)
    with pytest.raises(RuntimeError, match='power loss'):
        module.finetune(cfg, source, train, 'frozen_encoder', 42, tmp_path / 'resume', validation=val)
    monkeypatch.setattr(module, 'save_progress', actual)
    result_model, info = module.finetune(cfg, source, train, 'frozen_encoder', 42, tmp_path / 'resume', validation=val)
    tx = optax.adamw(cfg.learning_rate, weight_decay=1e-4)
    full = load_ckpt(str(tmp_path / 'full/target.ckpt'), optimizer=tx)
    result = load_ckpt(str(tmp_path / 'resume/target.ckpt'), optimizer=tx)
    assert full[1] is not None and result[1] is not None
    for left, right in zip(jax.tree.leaves(full[:2]), jax.tree.leaves(result[:2])):
        np.testing.assert_array_equal(left, right)
    assert info['encoder_hash_before'] == info['encoder_hash_after']
    assert [r['step'] for r in read_jsonl(tmp_path / 'resume/transfer_train_metrics.jsonl')] == [1, 2, 3, 4]
    assert load_progress(tmp_path / 'resume/target_resume.pkl')['step'] == 4
    assert load_progress(previous_path(tmp_path / 'resume/target_resume.pkl'))['step'] == 3


def test_runner_recovers_owned_completed_checkpoint(tmp_path):
    import jax
    from benchmarks.runner import Runner
    from training import load_ckpt
    cfg = BenchmarkConfig(output=str(tmp_path / 'batch'), train_steps=4, validation_every=100,
                          checkpoint_every_epochs=1., warmup_calls=0, strategies=['M0'], experiments=['E1'], checkpoint_retention='all')
    runner = Runner(cfg)
    runner.prepare()
    reference = runner.source('M0', False, 42)
    expected = [np.array(value) for value in jax.tree.leaves(load_ckpt(reference['path'])[:2])]
    Path(reference['path']).write_bytes(b'simulated corrupt latest checkpoint')
    resumed = Runner(cfg)
    resumed.prepare()
    with pytest.warns(RuntimeWarning, match='Recovered previous'):
        result = resumed.source('M0', False, 42)
    for left, right in zip(expected, jax.tree.leaves(load_ckpt(result['path'])[:2])):
        np.testing.assert_array_equal(left, right)
