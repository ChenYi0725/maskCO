from pathlib import Path
import pytest

from benchmarks.config import BenchmarkConfig
from benchmarks.common import file_hash
from common.progress import save_progress, load_progress, previous_path, prune_checkpoints


def test_latest_pointer_replaces_only_after_validation(tmp_path):
    path = tmp_path / 'resume.pkl'
    save_progress(path, dict(step=1))
    def reject(state):
        if state['step'] == 2:
            raise ValueError('new checkpoint verification failed')
    with pytest.raises(ValueError, match='verification'):
        save_progress(path, dict(step=2), reject)
    assert load_progress(path)['step'] == 1
    save_progress(path, dict(step=3))
    assert load_progress(path)['step'] == 3
    assert not previous_path(path).exists()


def test_readback_corruption_does_not_replace_old_file(tmp_path, monkeypatch):
    import common.progress as module
    path = tmp_path / 'resume.pkl'
    save_progress(path, dict(step=1))
    actual = module.atomic_write
    def corrupt(path, writer, binary=True, verify=None):
        def check(candidate):
            candidate.write_bytes(b'corrupt new candidate')
            verify(candidate)
        return actual(path, writer, binary=binary, verify=check)
    monkeypatch.setattr(module, 'atomic_write', corrupt)
    with pytest.raises(ValueError, match='read-back SHA256'):
        save_progress(path, dict(step=2))
    assert load_progress(path)['step'] == 1


def test_large_pickle_buffers_pass_readback_verification(tmp_path):
    import pickle
    import numpy as np
    from common.progress import atomic_pickle
    path = tmp_path / 'large.ckpt'
    weights = np.ones((512,512), dtype=np.float32)
    atomic_pickle(path, dict(weights=weights))
    with path.open('rb') as stream:
        restored = pickle.load(stream)
    np.testing.assert_array_equal(restored['weights'], weights)


def test_pruning_is_limited_to_owned_numbered_files(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    keep = root / 'step2.ckpt'
    keep.write_bytes(b'new verified checkpoint')
    (root / 'step1.ckpt').write_bytes(b'old')
    other = root / 'custom.ckpt'
    other.write_bytes(b'not owned by epoch retention')
    outside = tmp_path / 'step0.ckpt'
    outside.write_bytes(b'outside run')
    prune_checkpoints(root, keep)
    assert not (root / 'step1.ckpt').exists()
    assert keep.exists() and outside.exists() and other.exists()
    with pytest.raises(ValueError, match='inside the run'):
        prune_checkpoints(root, outside)


def test_latest_only_conflicts_with_best_validation():
    with pytest.raises(ValueError, match='best_validation requires'):
        BenchmarkConfig(checkpoint_selection='best_validation')
    assert BenchmarkConfig(checkpoint_selection='best_validation', checkpoint_retention='all').checkpoint_retention == 'all'


def test_source_keeps_one_checkpoint_and_registry_entry(tmp_path):
    from benchmarks.datasets import prepare
    from benchmarks.training import train_source
    from benchmarks.checkpoints import CheckpointRegistry
    cfg = BenchmarkConfig(train_steps=4, validation_every=100, checkpoint_every_epochs=.5, warmup_calls=0)
    graphs = prepare(cfg, tmp_path / 'manifest.json')['graphs']
    registry = CheckpointRegistry(tmp_path)
    result = train_source(cfg, [r for r in graphs if r['split']=='train'],
        [r for r in graphs if r['split']=='validation'], tmp_path / 'source', 'source', registry,
        'M0', False, 42, 'dataset')
    assert [p.name for p in (tmp_path/'source').glob('*.ckpt')] == ['step4.ckpt']
    assert [r['step'] for r in registry.entries()] == [4]
    pointer = tmp_path/'source/resume.pkl'
    assert load_progress(pointer)['checkpoint_sha256'] == file_hash(result['path'])
    assert not previous_path(pointer).exists()


def test_target_completion_keeps_one_model_file(tmp_path):
    from flax import nnx
    from models import MISModelConfig
    from benchmarks.datasets import prepare
    from benchmarks.transfer import target_record, finetune
    cfg = BenchmarkConfig(transfer_steps=2, checkpoint_every_epochs=.25, warmup_calls=0)
    graphs = prepare(cfg, tmp_path/'manifest.json')['graphs']
    train = [target_record(r,'mvc') for r in graphs if r['split']=='train']
    val = [target_record(r,'mvc') for r in graphs if r['split']=='validation']
    _, params = nnx.split(MISModelConfig(**cfg.model).construct_model())
    finetune(cfg, params, train, 'frozen_encoder', 42, tmp_path/'target', validation=val)
    assert [p.name for p in (tmp_path/'target').glob('*.ckpt')] == ['target.ckpt']
    pointer = tmp_path/'target/target_resume.pkl'
    assert Path(load_progress(pointer)['checkpoint']).name == 'target.ckpt'
    assert not previous_path(pointer).exists()
