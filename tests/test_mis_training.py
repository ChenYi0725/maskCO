import json
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from flax import nnx

from training.mis_masking import mask_mis_labels_bernoulli, uncertainty_from_logits, probe_scores
from models import MISModelConfig
from masking import MaskingConfig, STRATEGIES


def test_m0_exact_rng_regression():
    labels = jnp.array([[1, 0, 1, 0], [0, 1, 1, 0]])
    for seed in range(10):
        key = jax.random.key(seed)
        key, subkey = jax.random.split(key)
        t = jax.random.uniform(subkey, [2], dtype=jnp.float32)
        key, subkey = jax.random.split(key)
        expected = jnp.where(jax.random.bernoulli(subkey, t.reshape(2, 1), shape=[2, 4]), labels.astype(jnp.float32), 0)
        actual = jax.jit(mask_mis_labels_bernoulli)(labels, t, subkey)
        np.testing.assert_array_equal(actual, expected)


def test_entropy_stop_gradient():
    logits = jnp.array([0., -4.595, 4.595])
    values = uncertainty_from_logits(logits, None, jnp.ones(3, bool))
    assert values[0] > values[1] and values[0] > values[2]
    grad = jax.grad(lambda v: uncertainty_from_logits(v, None, jnp.ones(3, bool)).sum())(logits)
    np.testing.assert_array_equal(grad, np.zeros(3))
    cat = uncertainty_from_logits(None, jnp.zeros(3), jnp.ones(3, bool))
    assert float(cat.sum()) == pytest.approx(1.)


def fixture_batch():
    n = 6
    pairs = np.array([(i, i+1) for i in range(n-1)] + [(i+1, i) for i in range(n-1)], dtype=np.int32)
    return (np.full(2, n, np.int32), np.tile(pairs[None], (2, 1, 1)),
            np.tile((np.arange(n) % 2 == 0).astype(np.int8), (2, 1)))


@pytest.mark.parametrize('strategy', list(STRATEGIES))
@pytest.mark.parametrize('curriculum', [False, True])
def test_real_forward_backward_and_checkpoint(strategy, curriculum, tmp_path, monkeypatch):
    if strategy == 'M0' and curriculum:
        pytest.skip('M0 is the unwrapped legacy baseline')
    import training.train_mis as training_module
    from training.TrainConfig import TrainConfig
    from training.ckpt_utils import load_ckpt
    from data.MISDataloader import MISDataloader
    config = MISModelConfig(num_layers=(1, 1), embed_dim=8, num_heads=2, dtype='float32')
    model = config.construct_model()
    before = [np.array(v) for v in jax.tree.leaves(nnx.state(model, nnx.Param))]
    nodes, edges, labels = fixture_batch()
    dataloader = MISDataloader(dict(num_nodes=nodes, edges=edges, labels=labels), 2)
    observed = []
    class Logger:
        def __init__(self, logdir, step=0):
            import os
            os.makedirs(logdir, exist_ok=True)
        def __call__(self, **values):
            observed.append({k: np.asarray(v) for k, v in values.items()})
        def flush(self):
            pass
    monkeypatch.setattr(training_module, 'Logger', Logger)
    masking = MaskingConfig(strategy=strategy, curriculum=curriculum).to_dict()
    train_config = TrainConfig(num_nodes=None, num_steps=4, batch_size=2, target_disruption=None, masking=masking)
    # Resume-like absolute step ensures uncertainty probes and full curriculum run.
    training_module.train_mis(dataloader, config, train_config, model, None,
                             save_interval=1, logdir=str(tmp_path / 'logs'), savedir=str(tmp_path), step=3, max_batches=1)
    assert observed and all(np.isfinite(v).all() for v in observed[0].values())
    params, opt_state, np_state, _, restored, step = load_ckpt(str(tmp_path / 'step4.ckpt'))
    assert step == 4 and restored.masking == masking and opt_state is not None
    assert any(not np.array_equal(a, b) for a, b in zip(before, jax.tree.leaves(params)))
    if strategy != 'M0':
        records = json.loads((tmp_path / 'logs/masking.jsonl').read_text())['graphs']
        assert len(records) == 2
        if strategy in ('M14', 'M16'):
            assert any(d['probe_count'] > 0 for d in records if d['K'] > 0) or all(d['K'] == 0 for d in records)


def test_probe_no_model_mutation_and_no_parameter_gradient():
    model = MISModelConfig(num_layers=(1, 1), embed_dim=8, num_heads=2, dtype='float32').construct_model()
    graphdef, params = nnx.split(model)
    before = [np.array(v) for v in jax.tree.leaves(nnx.state(model))]
    adj, current, t, nodes = jnp.zeros((1, 4, 4)), jnp.zeros((1, 4)), jnp.array([.5]), jnp.array([4])
    gradient = jax.grad(lambda p: probe_scores(graphdef, p, adj, current, t, nodes, jax.random.key(1)).sum())(params)
    assert all(np.all(np.asarray(v) == 0) for v in jax.tree.leaves(gradient))
    for a, b in zip(before, jax.tree.leaves(nnx.state(model))):
        np.testing.assert_array_equal(a, b)


def test_resume_matches_uninterrupted(tmp_path, monkeypatch):
    import training.train_mis as module
    from training.TrainConfig import TrainConfig
    from training.ckpt_utils import load_ckpt
    from data.MISDataloader import MISDataloader
    class Logger:
        def __init__(self, logdir, step=0):
            from pathlib import Path
            Path(logdir).mkdir(parents=True, exist_ok=True)
        def __call__(self, **kwargs):
            pass
        def flush(self):
            pass
    monkeypatch.setattr(module, 'Logger', Logger)
    config = MISModelConfig(num_layers=(1, 1), embed_dim=8, num_heads=2, dtype='float32')
    train_config = TrainConfig(num_steps=5, batch_size=2, target_disruption=None,
                               masking=MaskingConfig(strategy='M16', curriculum=True).to_dict())
    nodes, edges, labels = fixture_batch()
    # Different graph sizes/labels exercise the restored dataloader RNG too.
    labels[1] = 1 - labels[1]
    loader = MISDataloader(dict(num_nodes=nodes, edges=edges, labels=labels), 2)
    np.random.seed(88)
    module.train_mis(loader, config, train_config, config.construct_model(), None,
                     save_interval=1, logdir=str(tmp_path/'full'), savedir=str(tmp_path/'ckpts'),
                     step=2, max_batches=2)
    uninterrupted = load_ckpt(str(tmp_path/'ckpts/step4.ckpt'))
    params, opt, state, mc, tc, step = load_ckpt(str(tmp_path/'ckpts/step3.ckpt'))
    np.random.set_state(state)
    model = nnx.merge(nnx.graphdef(mc.construct_model()), params)
    module.train_mis(loader, mc, tc, model, opt, save_interval=1,
                     logdir=str(tmp_path/'resume'), savedir=str(tmp_path/'resumed'), step=step, max_batches=1)
    resumed = load_ckpt(str(tmp_path/'resumed/step4.ckpt'))
    for left, right in zip(jax.tree.leaves(uninterrupted[:2]), jax.tree.leaves(resumed[:2])):
        np.testing.assert_array_equal(left, right)
    full = json.loads((tmp_path/'full/masking.jsonl').read_text().splitlines()[1])
    resumed_log = json.loads((tmp_path/'resume/masking.jsonl').read_text())
    for rows in (full['graphs'], resumed_log['graphs']):
        for row in rows:
            row.pop('mask_seconds_per_graph')
            row.pop('probe_seconds')
    assert full == resumed_log


def test_old_checkpoint_config_defaults():
    from training.TrainConfig import TrainConfig
    cfg = TrainConfig(target_disruption=None)
    del cfg.masking  # old pickles do not have the newly introduced instance field
    assert getattr(cfg, 'masking', None) is None
