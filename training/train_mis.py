import jax
import jax.numpy as jnp
from flax import nnx
from flax.jax_utils import replicate
from models import MISModelConfig, MISModel
from training.TrainConfig import TrainConfig
from training import Logger, load_ckpt, save_ckpt
from data import MISDataloader
from helpers.mis_transform import edges2adj
import optax
import argparse
import numpy as np
from functools import partial
from training.mis_masking import mask_mis_labels_bernoulli, prepare_mask_batch
import json
import os
import time


# M0 is imported above and kept as a named baseline for future comparisons.


def train_mis(
    dataloader: MISDataloader, model_config: MISModelConfig, train_config: TrainConfig,
    model: MISModel, opt_state: optax.OptState | None, 
    save_interval: int, logdir: str, savedir: str,
    step: int = 0,
    max_batches: int | None = None,
    benchmark_callback=None,
    initial_key=None,
):
    tx = train_config.init_optimizer()
    graphdef, params = nnx.split(model)
    if opt_state is None:
        opt_state = tx.init(params)
    num_nodes = train_config.num_nodes
    logger = Logger(logdir, step=step)

    num_devices = jax.device_count()
    assert train_config.batch_size % num_devices == 0
    is_replicated = num_devices > 1
    batch_size_per_device = train_config.batch_size // num_devices
    if is_replicated:
        params = replicate(params)
        opt_state = replicate(opt_state)

    num_nodes_padded = dataloader.num_nodes_padded
    # Old checkpoints lack this field: they continue down the exact M0 RNG path.
    masking_options = getattr(train_config, 'masking', None)
    masker = None
    if masking_options:
        from masking import MaskingConfig, Masker
        masking_config = MaskingConfig(**masking_options)
        if masking_config.strategy != 'original':
            masker = Masker(masking_config)
    initial_step = step
    
    @partial(jax.jit, donate_argnums=[1, 2])
    def train_step(
        graphdef: nnx.GraphDef[MISModel], params: nnx.State, opt_state: optax.OptState,
        num_nodes: jax.Array, edges: jax.Array, labels: jax.Array,
        key: jax.Array,
        current_override: jax.Array | None = None,
    ):
        key, subkey = jax.random.split(key)
        timestep = jax.random.uniform(subkey, shape=[batch_size_per_device], dtype=jnp.float32)
        key, subkey = jax.random.split(key)
        # M0 retains its full-array draw. New policies supply a host-generated
        # partial solution, keeping t conditioning, encoder, loss and optimizer intact.
        current = (mask_mis_labels_bernoulli(labels, timestep, subkey)
                   if current_override is None else current_override)
        adjmat = edges2adj(edges, num_nodes_padded=num_nodes_padded, dtype=jnp.float16)
        def loss_fn(params: nnx.State):
            model = nnx.merge(graphdef, params)
            features = model.encode(adjmat, key)
            sigmoid_logits, softmax_logits = model.decode(features, current, timestep, adjmat, num_nodes)
            if sigmoid_logits is not None:
                sigmoid_loss = optax.sigmoid_binary_cross_entropy(sigmoid_logits, labels).mean()
            else:
                sigmoid_loss = 0.
            if softmax_logits is not None:
                softmax_loss = optax.softmax_cross_entropy(softmax_logits, labels / labels.sum(axis=-1, keepdims=True)).mean()
            else:
                softmax_loss = 0.
            loss = sigmoid_loss + softmax_loss
            return loss, (sigmoid_loss, softmax_loss)
        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, (sigmoid_loss, softmax_loss)), grads = grad_fn(params)
        if is_replicated:
            grads = jax.lax.pmean(grads, axis_name='data')
        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return (loss, sigmoid_loss, softmax_loss), new_params, new_opt_state, key
    
    if not is_replicated:
        train_step = jax.jit(train_step, donate_argnums=[1, 2])
    else:
        train_step = jax.pmap(train_step, donate_argnums=[1, 2], axis_name='data')
    
    while True:
        if masker is None:
            if initial_key is not None:
                key, initial_key = initial_key, None
            else:
                key = jax.random.wrap_key_data(np.random.randint(np.iinfo(np.uint32).min, np.iinfo(np.uint32).max, size=[2], dtype=np.uint32))
                if num_devices > 1:
                    key = jax.random.split(key, num_devices)
        for num_nodes, edges, labels in dataloader:
            if max_batches is not None and step - initial_step >= max_batches:
                logger.flush()
                return
            if masker is not None and step >= train_config.num_steps:
                logger.flush()
                return
            # Optional benchmark observation only; the legacy CLI never installs it.
            batch_started = time.perf_counter() if benchmark_callback is not None else None
            records = []
            # New paths derive the JAX/masking streams from seed + absolute step.
            # This survives checkpoint resume without adding mutable RNG state.
            # Legacy M0 retains the original key lifecycle above.
            if masker is not None:
                key = jax.random.fold_in(jax.random.key(train_config.seed), step)
                if is_replicated:
                    key = jax.random.split(key, num_devices)
                progress = float(np.clip(step / max(1, train_config.num_steps - 1), 0, 1))
                currents, records = [], []
                for device in range(num_devices):
                    sl = slice(device * batch_size_per_device, (device + 1) * batch_size_per_device)
                    device_key = key[device] if is_replicated else key
                    _, time_key = jax.random.split(device_key)
                    timestep = np.asarray(jax.random.uniform(time_key, [batch_size_per_device], dtype=jnp.float32))
                    local_params = jax.tree.map(lambda v: v[device], params) if is_replicated else params
                    seed_sequence = np.random.SeedSequence([train_config.seed, step, device])
                    _, current, diagnostics = prepare_mask_batch(
                        masker, graphdef, local_params, num_nodes[sl], edges[sl], labels[sl],
                        timestep, np.random.default_rng(seed_sequence), progress,
                        budget_rng=(np.random.default_rng(np.random.SeedSequence([train_config.seed,step,device,888]))
                                    if benchmark_callback is not None else None),
                    )
                    currents.append(current.astype(np.float32))
                    records.extend(diagnostics)
                current_override = np.concatenate(currents)
                if is_replicated:
                    current_override = current_override.reshape(num_devices, batch_size_per_device, -1)
                # JSONL preserves categorical diagnostics without full masks/solutions.
                with open(os.path.join(logdir, 'masking.jsonl'), 'a', encoding='utf-8') as f:
                    f.write(json.dumps(dict(step=step, graphs=records)) + '\n')
            else:
                current_override = None
            step += 1

            if is_replicated:
                num_nodes, edges, labels = tuple(map(
                    lambda x: x.reshape((num_devices, batch_size_per_device) + x.shape[1:]),
                    (num_nodes, edges, labels),
                ))
            
            (loss, sigmoid_loss, softmax_loss), params, opt_state, key = train_step(graphdef, params, opt_state, num_nodes, edges, labels, key, current_override)
            logger(**{'loss/loss': loss, 'loss/sigmoid': sigmoid_loss, 'loss/softmax': softmax_loss})
            if benchmark_callback is not None:
                jax.block_until_ready((loss, params))
                benchmark_callback(dict(step=step, graphdef=graphdef, params=params, opt_state=opt_state,
                                        key=key, loss=float(np.asarray(loss).mean()),
                                        batch_seconds=time.perf_counter()-batch_started,
                                        processed_graphs=step*train_config.batch_size, masking=records,
                                        is_replicated=is_replicated))

            if step % save_interval == 0:
                save_ckpt(
                    params, opt_state, np.random.get_state(),
                    model_config, train_config, step, savedir,
                    is_replicated=is_replicated,
                )



if __name__ == '__main__':
    np.random.seed(42)

    from helpers import with_invalid_kwargs_filtered, maybe_eval
    parser = argparse.ArgumentParser()
    # train config
    parser.add_argument('--num_steps', type=int, default=10 ** 6)
    parser.add_argument('--num_warmup_steps', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--peak_lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--clip_norm', type=float, default=None)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--optimizer_type', type=str, default='adamw')

    parser.add_argument('--save_interval', type=int, default=10 ** 10)  # default value leads to never save
    parser.add_argument('--logdir', type=str, required=True)
    parser.add_argument('--savedir', type=str, default=None)
    
    parser.add_argument('--model_config', type=str, default='')

    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--label', type=str, required=True)

    parser.add_argument('--ignore_ckpt_train_config', action='store_true', default=False)
    parser.add_argument('--target_disruption', type=lambda _: None, default=None)

    parser.add_argument('--fake_data', action='store_true', default=False)
    parser.add_argument('--masking_config', help='JSON file with MaskingConfig fields (MIS only)')
    parser.add_argument('--mask_strategy', help='M0/M1/.../M16 or registry name; overrides config strategy')
    parser.add_argument('--mask_curriculum', action='store_true', help='Enable M18 strategy mixing')
    parser.add_argument('--smoke_steps', type=int, help='Use tiny model and feasible synthetic path graphs for N updates')

    args = parser.parse_args()
    if args.masking_config or (args.mask_strategy and args.mask_strategy not in ('M0', 'original')):
        np.random.seed(args.seed)
    if args.smoke_steps is not None and args.smoke_steps < 1:
        parser.error('--smoke_steps must be positive')

    a = jnp.ones([])
    a = replicate(a)
    del a

    params, opt_state, np_rd_state, model_config, train_config, step = load_ckpt(args.ckpt)
    if args.ignore_ckpt_train_config:
        opt_state, np_rd_state, train_config, step = None, None, None, 0
    if np_rd_state is not None:
        np.random.set_state(np_rd_state)
    if train_config is None:
        train_config = with_invalid_kwargs_filtered(TrainConfig)(**vars(args))
    if args.masking_config or args.mask_strategy or args.mask_curriculum:
        from masking import MaskingConfig
        options = getattr(train_config, 'masking', None) or {}
        if args.masking_config:
            options = MaskingConfig.from_json(args.masking_config).to_dict()
        if args.mask_strategy:
            options['strategy'] = args.mask_strategy
        if args.mask_curriculum:
            options['curriculum'] = True
        train_config.masking = MaskingConfig(**options).to_dict()
    if model_config is None:
        model_config = MISModelConfig.get_config(args.model_config)
    if args.smoke_steps:
        if args.ckpt:
            parser.error('--smoke_steps uses a fresh tiny model; omit --ckpt')
        model_config = MISModelConfig(num_layers=(1, 1), embed_dim=16, num_heads=2, dtype='float32')
    model = model_config.construct_model()
    if params is not None:
        graphdef = nnx.graphdef(model)
        model = nnx.merge(graphdef, params)
    if args.smoke_steps:
        n = 8
        pairs = np.array([(i, i + 1) for i in range(n - 1)] + [(i + 1, i) for i in range(n - 1)], dtype=np.int32)
        data = dict(edges=np.tile(pairs[None], (train_config.batch_size, 1, 1)),
                    labels=np.tile((np.arange(n) % 2 == 0).astype(np.int8), (train_config.batch_size, 1)),
                    num_nodes=np.full(train_config.batch_size, n, dtype=np.int32))
    elif not args.fake_data:
        data = dict(np.load(args.data))
        label = dict(np.load(args.label))
        data.update(**label)
    else:
        num_nodes = num_nodes_padded = 77
        num_instances = 4096
        edges = np.random.randint(0, num_nodes, size=[num_instances, num_nodes ** 2 // 10, 2], dtype=np.int16)
        labels = np.random.randint(0, 2, size=[num_instances, num_nodes], dtype=np.int8)
        data = {'edges': edges, 'labels': labels, 'num_nodes': np.full(num_instances, num_nodes, dtype=np.int32)}
    dataloader = MISDataloader(
        data,
        batch_size=train_config.batch_size,
        seed=None,
    )
    
    train_mis(
        dataloader, model_config, train_config, model, opt_state, 
        save_interval=args.save_interval,
        logdir=args.logdir, savedir=args.savedir,
        step=step,
        max_batches=args.smoke_steps,
    )

