"""Bounded orchestration of the existing MIS train loop; no alternative source loss."""
from pathlib import Path
import math
import time
import numpy as np
from .common import digest, write_json, read_json, append_jsonl, read_jsonl, stream_seed, file_hash
from common.progress import load_progress, save_progress, epoch_checkpoint_due, sync_file, restore_metrics, prune_checkpoints
from .datasets import export_npz, adjacency
from .metrics import gap
from .inference import ModelSolver


class PairedLoader:
    """Seed/absolute-step data stream independent of masking/probe RNG consumption."""
    def __init__(self, records, batch_size, seed, step=0):
        self.records, self.batch_size, self.seed, self.step = records, batch_size, seed, step
        self.num_nodes_padded = max(r['N'] for r in records)
        max_edges = max(1, max(2*r['E'] for r in records))
        self.nodes = np.array([r['N'] for r in records], np.int32)
        self.labels = np.zeros((len(records), self.num_nodes_padded), np.int8)
        self.edges = np.zeros((len(records), max_edges, 2), np.int32)
        for i,r in enumerate(records):
            self.labels[i,:r['N']] = r['reference']
            pairs = r['edges'] + [[j,i] for i,j in r['edges']]
            if pairs:
                self.edges[i,:len(pairs)] = pairs

    def __iter__(self):
        return self

    def __next__(self):
        rng = np.random.default_rng(stream_seed(self.seed, 'data', self.step))
        indices = rng.integers(len(self.records), size=self.batch_size)
        self.step += 1
        return self.nodes[indices], self.edges[indices], self.labels[indices]


def validate_progress_checkpoint(state):
    if not isinstance(state.get('checkpoint'), str):
        raise ValueError('Progress has no valid checkpoint path')
    path = Path(state['checkpoint'])
    if not path.is_file():
        raise ValueError(f'Progress checkpoint is missing: {path}')
    if state.get('checkpoint_sha256') and file_hash(path) != state['checkpoint_sha256']:
        raise ValueError('Progress checkpoint SHA256 mismatch')


def train_source(config, records, validation, root, run_id, registry, strategy, curriculum, seed, data_hash,
                 steps=None, source_model=None, freeze_encoder=False, resume=True):
    import jax
    from flax import nnx
    from models import MISModelConfig
    from training import save_ckpt, load_ckpt
    from training.TrainConfig import TrainConfig
    from training.train_mis import train_mis
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    total_steps = steps or config.train_steps
    mc = MISModelConfig(**{**config.model, 'rngs': seed})
    tc = TrainConfig(num_steps=total_steps, batch_size=config.batch_size, seed=seed,
                     peak_lr=config.learning_rate, target_disruption=None,
                     optimizer_type=config.optimizer_type,weight_decay=config.weight_decay,
                     num_warmup_steps=config.warmup_steps,end_lr=config.end_lr,clip_norm=config.clip_norm,
                     masking=config.method_config(strategy, curriculum))
    model, opt, step, initial_key = mc.construct_model(), None, 0, None
    training_seconds = validation_seconds = 0.
    state_path = root / 'resume.pkl'
    state = load_progress(state_path, validate_progress_checkpoint) if resume else None
    if state is not None:
        params, opt, np_state, saved_mc, saved_tc, step = load_ckpt(state['checkpoint'])
        if (digest(saved_tc.__dict__)!=digest(tc.__dict__) or digest(vars(saved_mc))!=digest(vars(mc)) or
            state.get('data_hash',data_hash)!=data_hash):
            raise ValueError('Resume training configuration mismatch')
        model = nnx.merge(nnx.graphdef(saved_mc.construct_model()), params)
        if opt is None:
            raise ValueError('Cannot restore optimizer state; refusing to silently restart optimizer')
        np.random.set_state(np_state)
        initial_key = state['key']
        training_seconds, validation_seconds = state['training_seconds'], state['validation_seconds']
    else:
        np.random.seed(stream_seed(seed, 'legacy_mask'))
        if source_model is not None:
            model = source_model
    if freeze_encoder:
        raise NotImplementedError('Frozen transfer uses the separate target adapter')
    loader = PairedLoader(records, config.batch_size, seed, step)
    rows_path = root / 'train_metrics.jsonl'
    # A crash after metric write but before resume commit must not duplicate steps.
    committed_rows = restore_metrics(rows_path, step)
    if state is not None and config.checkpoint_retention == 'latest':
        state.update(checkpoint_sha256=file_hash(state['checkpoint']), step=step)
        save_progress(state_path, state, validate_progress_checkpoint)
        prune_checkpoints(root, state['checkpoint'])
        registry.retain_latest(run_id, step)
    if step >= total_steps:
        last_row = committed_rows[-1] if committed_rows else {}
        registry.register(run_id, state['checkpoint'], step, data_hash, digest(tc.masking),
                          validation_gap=last_row.get('validation_gap'), training_seed=seed, strategy=strategy,
                          curriculum=curriculum, processed_graphs=step*config.batch_size,role='source',task='mis')
        return registry.resolve(run_id=run_id, selection=config.checkpoint_selection)
    selected_policy = config.inference_policy
    def observe(event):
        nonlocal training_seconds, validation_seconds
        params = event['params']
        if event['is_replicated']:
            params = jax.tree.map(lambda v:v[0], params)
        training_seconds += event['batch_seconds']
        if not np.isfinite(event['loss']):
            raise RuntimeError('Nonfinite source training loss')
        mask_seconds = sum(d['mask_seconds_per_graph'] for d in event['masking'])
        probe_seconds = sum(d['probe_seconds'] for d in event['masking'])
        row = dict(step=event['step'], global_step=event['step'], epoch=event['processed_graphs']/len(records),
                   processed_graphs=event['processed_graphs'], unique_pairs=len(records), reuse=event['processed_graphs']/len(records),
                   training_seconds=training_seconds, batch_seconds=event['batch_seconds'],
                   mask_seconds=mask_seconds, probe_seconds=probe_seconds,
                   mask_seconds_excluding_probe=max(0.,mask_seconds-probe_seconds),
                   probe_count=sum(d['probe_count'] for d in event['masking']),
                   probe_forward_calls=2*sum(d['probe_count'] for d in event['masking']),
                   reference_labeling_seconds=sum(r.get('reference_seconds') or 0 for r in records),
                   train_loss=event['loss'], progress=(event['step']-1)/max(1,total_steps-1),
                   actual_strategies=[d['actual_strategy'] for d in event['masking']],
                   peak_memory=None, peak_memory_reason='not_available_from_portable_CPU_runtime')
        val_gaps, val_objectives, val_instances = [], [], []
        if event['step'] % config.validation_every == 0 or event['step'] == total_steps:
            started = time.perf_counter()
            solver = ModelSolver(event['graphdef'], params, selected_policy)
            for record in validation:
                for _ in range(config.warmup_calls):
                    solver.warmup(record['N'], stream_seed(seed,'validation_warmup',record['graph_id']))
                result = solver.solve(adjacency(record), stream_seed(seed,'validation',record['graph_id']),
                                      nfe_budget=max(config.nfe_budgets), keep_rate=config.keep_rate)
                if result['feasible']:
                    val_objectives.append(result['objective'])
                    g = gap(result['objective'], record['reference_value'])['gap']
                    if g is not None:
                        val_gaps.append(g)
                    val_instances.append(dict(graph_id=record['graph_id'],objective=result['objective'],gap=g,
                                              nfe=result['nfe'],runtime_seconds=result['runtime_seconds']))
            validation_seconds += time.perf_counter()-started
        row.update(validation_gap=float(np.mean(val_gaps)) if val_gaps else None,
                   validation_objective=float(np.mean(val_objectives)) if val_objectives else None,
                   validation_seconds=validation_seconds,validation_instances=val_instances)
        should_save = (epoch_checkpoint_due(event['step'], len(records), config.batch_size,
                                           config.checkpoint_every_epochs, final_step=total_steps)
                       or event['step'] % config.validation_every == 0)
        row['checkpoint_saved'] = should_save
        append_jsonl(rows_path, row)
        if should_save:
            path = root / f'step{event["step"]}.ckpt'
            local_opt = jax.tree.map(lambda v:v[0],event['opt_state']) if event['is_replicated'] else event['opt_state']
            save_ckpt(params, local_opt, np.random.get_state(), mc, tc, event['step'], savepath=str(path),
                      is_replicated=False)
            registry.register(run_id, path, event['step'], data_hash, digest(tc.masking),
                              validation_gap=row['validation_gap'], training_seed=seed, strategy=strategy,
                              curriculum=curriculum, processed_graphs=event['processed_graphs'],role='source',task='mis')
            sync_file(rows_path)
            progress_state = dict(checkpoint=str(path), checkpoint_sha256=file_hash(path), step=event['step'],
                         epoch=row['epoch'], key=event['key'], training_seconds=training_seconds,
                         validation_seconds=validation_seconds,data_hash=data_hash)
            save_progress(state_path, progress_state, validate_progress_checkpoint,
                          keep_previous=config.checkpoint_retention == 'all')
            if config.checkpoint_retention == 'latest':
                prune_checkpoints(root, path)
                registry.retain_latest(run_id, event['step'])
    # Logger uses existing RESUME_LOG policy; only benchmark sets/restores this flag.
    import importlib
    logger_module = importlib.import_module('training.Logger')
    previous = logger_module.RESUME_ALLOWED
    logger_module.RESUME_ALLOWED = step > 0
    logdir = root / 'tensorboard'
    if step == 0 and logdir.exists():
        # Failed uncommitted first step: choose a fresh writer directory.
        logdir = root / f'tensorboard-retry-{time.time_ns()}'
    try:
        train_mis(loader, mc, tc, model, opt, save_interval=total_steps+1,
                  logdir=str(logdir), savedir=str(root), step=step,
                  max_batches=total_steps-step, benchmark_callback=observe, initial_key=initial_key)
    finally:
        logger_module.RESUME_ALLOWED = previous
    return registry.resolve(run_id=run_id, selection=config.checkpoint_selection)
