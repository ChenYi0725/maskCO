"""Native-label MVC/Clique/MaxCut adapters, plus explicitly named baselines.

Reuse the MISModel encoder and binary decoder architecture. Target labels,
constraint projection and task names are explicit; no MIS-only M12 on MVC.
"""
from pathlib import Path
import time
import numpy as np
from .common import digest, Unsupported, append_jsonl, stream_seed
from .datasets import adjacency, generate_graph, make_record, nested_subsets,graph_stats,validate_manifest
from .metrics import feasible, gap, objective
from common.progress import load_progress, save_progress, epoch_checkpoint_due, sync_file, restore_metrics, prune_checkpoints, previous_path


ENCODER_KEYS = ('encoder', 'init_proj')


def finalize_latest_target(root):
    """After the final checkpoint/metadata commit, retire numbered recovery files."""
    from .common import file_hash
    from .training import validate_progress_checkpoint
    root = Path(root)
    pointer = root / 'target_resume.pkl'
    final = root / 'target.ckpt'
    try:
        state = load_progress(pointer, validate_progress_checkpoint)
    except ValueError:
        state = None  # The independently verified completed target is authoritative.
    if state is not None:
        state.update(checkpoint=str(final), checkpoint_sha256=file_hash(final))
        save_progress(pointer, state, validate_progress_checkpoint)
    else:
        for obsolete in (pointer, previous_path(pointer)):
            if obsolete.exists():
                obsolete.unlink()
    prune_checkpoints(root, final, target=True)


def target_record(record, task):
    r = dict(record)
    a = adjacency(record)
    x = np.asarray(record['reference'], bool)
    if task == 'mvc':
        x = ~x
    elif task == 'maxclique':
        a = ~a
        np.fill_diagonal(a, False)
    elif task != 'mis':
        raise Unsupported(f'Target adapter unavailable: {task}')
    from .datasets import edges_of
    r.update(task=task, edges=edges_of(a), E=int(a.sum()//2), reference=x.astype(int).tolist(),
             reference_value=int(x.sum()), graph_id=digest([record['graph_id'],task]),
             parent_id=record['graph_id'], group_id=record['group_id'])
    r['content_hash']=digest(dict(n=len(a),edges=edges_of(a)))
    if task=='mvc' and 'reference_solver_info' in r:
        original=r.pop('reference_solver_info')
        r['source_mis_reference_solver_info']=original
        r['reference_bounds']=dict(upper_bound=int(x.sum()),
            lower_bound=len(a)-original['upper_bound'] if original.get('upper_bound') is not None else None)
    r.update(graph_stats(a))
    return r


def cover_from_mis_result(result, n):
    """Transform both the solution and the complete anytime trace into cover semantics."""
    result=dict(result)
    result['solution']=(1-np.asarray(result['solution'],int)).tolist()
    result['objective']=sum(result['solution'])
    trace=[]
    for event in result.get('trace',[]):
        event=dict(event)
        if event.get('objective') is not None:
            event['objective']=n-event['objective']
        for name in ('current','candidate','best'):
            if name in event:
                event[name]=(1-np.asarray(event[name],int)).tolist()
        trace.append(event)
    result['trace']=trace
    return result


def target_data(config, task, source_records, *, progress=False):
    if task not in ('mis','mvc','maxclique','maxcut'):
        raise Unsupported(f'No {task} model/label/constraint adapter')
    source_contents = {r['content_hash'] for r in source_records}
    if config.transfer_manifest:
        from .common import read_json
        data=[r for r in read_json(config.transfer_manifest)['graphs'] if r['task']==task]
        validate_manifest(data)
        for split in ('train','validation',config.evaluation_split):
            if not any(r['split']==split for r in data):
                raise ValueError(f'Target manifest missing {task}/{split}')
        if any(r['content_hash'] in source_contents for r in data):
            raise ValueError('Target manifest overlaps source data')
        return data
    data = []
    for split,count in [('train',config.train_graphs),('validation',config.validation_graphs),
                        (config.evaluation_split,config.test_graphs)]:
        for i in range(count):
            if progress:
                print(f'Preparing target {task}: {split} {i+1}/{count}',flush=True)
            for attempt in range(100):
                seed = stream_seed(config.data_seed,'transfer', [task,split,i,attempt])
                family = 'ba' if task == 'mis' else 'er'
                a, params = generate_graph(config.source_size,family,seed,config.expected_degree)
                r = make_record(a,split,family,seed,params,config.exact_limit,config.reference_timeout,
                                task='maxcut' if task=='maxcut' else 'mis',
                                reference_solver=config.reference_solver,reference_cache=config.reference_cache or Path(config.output)/'references')
                if r['content_hash'] not in source_contents:
                    transformed=r if task=='maxcut' else target_record(r,task)
                    if transformed['content_hash'] in source_contents:
                        continue
                    source_contents.add(r['content_hash'])
                    source_contents.add(transformed['content_hash'])
                    data.append(transformed)
                    break
            else:
                raise ValueError('Cannot isolate target graph content from source')
    validate_manifest(data)
    return data


def project(a, scores, task):
    order = np.argsort(-np.asarray(scores), kind='stable')
    if task == 'maxcut':
        from .reference_solver import improve_cut
        initial=np.zeros(len(a),bool)
        initial[order[:len(a)//2]]=True
        return improve_cut(a,initial)
    if task == 'mvc':
        # Prefer to exclude low-cover-probability nodes while retaining every edge.
        x = np.ones(len(a),bool)
        for v in order[::-1]:
            x[v] = False
            if not feasible(a,x,'mvc'):
                x[v] = True
    else:
        x = np.zeros(len(a),bool)
        for v in order:
            allowed = not np.any(a[v]&x) if task == 'mis' else bool(np.all(a[v,x]))
            if allowed:
                x[v] = True
    assert feasible(a,x,task)
    return x


def encoder_hash(params):
    import jax
    return digest([(k,[np.asarray(v).tolist() for v in jax.tree.leaves(params[k])])
                   for k in ENCODER_KEYS if k in params])


def solve_target(model, record, seed):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from .inference import _encode, _decode
    graphdef, params = nnx.split(model)
    a = adjacency(record)
    start = time.perf_counter()
    device_a = jnp.asarray(a[None],jnp.float16)
    features = _encode(graphdef,params,device_a,jax.random.key(seed))
    sig, _ = _decode(graphdef,params,features,jnp.zeros((1,len(a))),jnp.array([0.]),device_a,jnp.array([len(a)]))
    jax.block_until_ready(sig)
    x = project(a,np.asarray(sig)[0],record['task'])
    value=objective(a,x,record['task'])
    return dict(solution=x.astype(int).tolist(),objective=value,feasible=True,
                nfe=2,encoder_nfe=1,decoder_nfe=1,probe_nfe=0,runtime_seconds=time.perf_counter()-start,
                status='completed',termination='target_projection',
                trace=[dict(seconds=time.perf_counter()-start,nfe=2,objective=value,feasible=True)])


def finetune(config, source_params, data, policy, seed, output, validation=None):
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    from models import MISModelConfig
    from training.mis_masking import mask_mis_labels_bernoulli
    from .training import PairedLoader, validate_progress_checkpoint
    from .common import read_json,file_hash
    root=Path(output)
    if config.resume and (root/'target.json').exists() and (root/'target.ckpt').exists():
        info=read_json(root/'target.json')
        if info.get('checkpoint_sha256')==file_hash(root/'target.ckpt'):
            from training import load_ckpt
            params,_,_,saved_mc,_,_=load_ckpt(str(root/'target.ckpt'))
            if config.checkpoint_retention == 'latest':
                finalize_latest_target(root)
            return nnx.merge(nnx.graphdef(saved_mc.construct_model()),params),info
    if policy not in ('scratch','frozen_encoder','finetune','full_pretrained'):
        raise Unsupported(f'Unknown transfer policy: {policy}')
    if policy=='full_pretrained' and data[0]['task']!='mis':
        raise Unsupported('Full MIS decoder is not semantically interchangeable with MVC/Clique target decoder')
    mc = MISModelConfig(**{**config.model,'rngs':stream_seed(seed,'target_initialization'),
                          'sigmoid_head':True,'softmax_head':False})
    model = mc.construct_model()
    graphdef, params = nnx.split(model)
    scratch_encoder = encoder_hash(params)
    target_decoder_hash = digest([np.asarray(v).tolist() for k in params if k not in ENCODER_KEYS for v in jax.tree.leaves(params[k])])
    if policy != 'scratch':
        if policy=='full_pretrained' and set(params)!=set(source_params):
            raise Unsupported('Full-pretrained decoder parameter structure is incompatible')
        names = list(params) if policy == 'full_pretrained' else ENCODER_KEYS
        for name in names:
            if name in source_params and name in params:
                if [v.shape for v in jax.tree.leaves(params[name])] != [v.shape for v in jax.tree.leaves(source_params[name])]:
                    raise Unsupported('Source encoder shape does not match configured target architecture')
                params[name] = source_params[name]
    before = encoder_hash(params)
    tx = optax.adamw(config.learning_rate, weight_decay=1e-4)
    opt = tx.init(params)
    progress_path = root / 'target_resume.pkl'
    fingerprint = digest(dict(model=vars(mc), policy=policy, seed=seed, steps=config.transfer_steps,
        batch_size=config.batch_size, learning_rate=config.learning_rate,
        train=[(r['graph_id'], r['reference']) for r in data],
        validation=[(r['graph_id'], r['reference']) for r in (validation or [])],
        validation_every=config.target_validation_every, target_gap=config.target_gap,
        source_encoder=encoder_hash(source_params) if policy!='scratch' else None))
    state = load_progress(progress_path, validate_progress_checkpoint) if config.resume else None
    start_step = 0
    update_seconds = validation_seconds = 0.
    if state is not None:
        if state['config_hash'] != fingerprint:
            raise ValueError('Target progress configuration mismatch')
        from training import load_ckpt
        params, opt, np_state, saved_mc, _, start_step = load_ckpt(state['checkpoint'], optimizer=tx)
        if opt is None:
            raise ValueError('Cannot restore target optimizer state')
        graphdef = nnx.graphdef(saved_mc.construct_model())
        np.random.set_state(np_state)
        before = state['encoder_hash_before']
        scratch_encoder = state['scratch_encoder_hash']
        target_decoder_hash = state['target_decoder_initialization_hash']
        update_seconds, validation_seconds = state['training_seconds'], state['validation_seconds']
    metrics_path = root / 'transfer_train_metrics.jsonl'
    validation_history = restore_metrics(metrics_path, start_step)
    loader = PairedLoader(data,config.batch_size,seed,start_step)
    def update(params,opt,nodes,edges,labels,key):
        from helpers.mis_transform import edges2adj
        key,time_key,mask_key,encode_key = jax.random.split(key,4)
        t = jax.random.uniform(time_key,[len(labels)])
        current = mask_mis_labels_bernoulli(labels,t,mask_key)
        a = edges2adj(edges,labels.shape[-1],dtype=jnp.float16)
        def objective(p):
            m = nnx.merge(graphdef,p)
            features = m.encode(a,encode_key,attn_options={})
            logits,_ = m.decode(features,current,t,a,nodes,attn_options={})
            return optax.sigmoid_binary_cross_entropy(logits,labels).mean()
        loss,grad = jax.value_and_grad(objective)(params)
        if policy == 'frozen_encoder':
            for name in ENCODER_KEYS:
                if name in grad:
                    grad[name] = jax.tree.map(jnp.zeros_like,grad[name])
        updates,opt = tx.update(grad,opt,params)
        if policy == 'frozen_encoder':
            for name in ENCODER_KEYS:
                if name in updates:
                    updates[name] = jax.tree.map(jnp.zeros_like,updates[name])
        return optax.apply_updates(params,updates),opt,loss
    update = jax.jit(update)
    start = time.perf_counter()
    for step in range(start_step, config.transfer_steps):
        update_started = time.perf_counter()
        nodes,edges,labels = next(loader)
        params,opt,loss = update(params,opt,jnp.asarray(nodes),jnp.asarray(edges),jnp.asarray(labels),
                               jax.random.key(stream_seed(seed,'target_mask',step)))
        jax.block_until_ready((params,loss))
        if not np.isfinite(float(loss)):
            raise RuntimeError('Nonfinite target training loss')
        update_seconds += time.perf_counter()-update_started
        objectives, gaps = [], []
        if validation and ((step+1)%config.target_validation_every==0 or step+1==config.transfer_steps):
            validation_started=time.perf_counter()
            validation_model=nnx.merge(graphdef,params)
            for record in validation:
                prediction=solve_target(validation_model,record,stream_seed(seed,'target_validation',record['graph_id']))
                objectives.append(prediction['objective'])
                value=gap(prediction['objective'],record['reference_value'],maximize=record['task']!='mvc')['gap']
                if value is not None:
                    gaps.append(value)
            validation_seconds+=time.perf_counter()-validation_started
        metric=dict(step=step+1,loss=float(loss),training_seconds=update_seconds,validation_seconds=validation_seconds,
                    policy=policy,task=data[0]['task'],training_seed=seed,validation_objective=float(np.mean(objectives)) if objectives else None,
                    validation_gap=float(np.mean(gaps)) if gaps else None,split='validation')
        metric['epoch'] = (step+1)*config.batch_size/len(data)
        should_save = (epoch_checkpoint_due(step+1, len(data), config.batch_size,
                            config.checkpoint_every_epochs if config.checkpoint_every_epochs is not None else 1.,
                            final_step=config.transfer_steps)
                       or (validation and (step+1)%config.target_validation_every == 0))
        metric['checkpoint_saved'] = bool(should_save)
        validation_history.append(metric)
        append_jsonl(metrics_path,metric)
        if should_save:
            from training import save_ckpt
            from training.TrainConfig import TrainConfig
            path = root / f'target-step{step+1}.ckpt'
            save_ckpt(params,opt,np.random.get_state(),mc,
                      TrainConfig(num_steps=config.transfer_steps,batch_size=config.batch_size,
                                  peak_lr=config.learning_rate,target_disruption=None),step+1,savepath=str(path))
            sync_file(metrics_path)
            save_progress(progress_path,dict(checkpoint=str(path),checkpoint_sha256=file_hash(path),
                config_hash=fingerprint,step=step+1,epoch=metric['epoch'],
                training_seconds=update_seconds,validation_seconds=validation_seconds,
                encoder_hash_before=before,scratch_encoder_hash=scratch_encoder,
                target_decoder_initialization_hash=target_decoder_hash),validate_progress_checkpoint,
                keep_previous=config.checkpoint_retention == 'all')
            if config.checkpoint_retention == 'latest':
                prune_checkpoints(root, path, target=True)
    after = encoder_hash(params)
    if policy == 'frozen_encoder' and before != after:
        raise RuntimeError('Frozen encoder changed')
    total = sum(v.size for v in jax.tree.leaves(params))
    frozen = sum(v.size for k in ENCODER_KEYS if k in params for v in jax.tree.leaves(params[k])) if policy == 'frozen_encoder' else 0
    metadata = dict(policy=policy,encoder_hash_before=before,encoder_hash_after=after,
                    source_encoder_hash=encoder_hash(source_params) if policy!='scratch' else None,scratch_encoder_hash=scratch_encoder,
                    target_decoder_initialization_hash=target_decoder_hash,total_parameters=total,
                    trainable_parameters=total-frozen,training_seconds=update_seconds,validation_seconds=validation_seconds,
                    steps_to_target=next((m['step'] for m in validation_history if m['validation_gap'] is not None and m['validation_gap']<=config.target_gap),None),
                    target_censored=not any(m['validation_gap'] is not None and m['validation_gap']<=config.target_gap for m in validation_history),
                    source_weights_loaded=policy!='scratch',task=data[0]['task'],target_mask='M0',target_optimizer='adamw',
                    target_reference_hash=digest([r['reference'] for r in data]))
    # Use existing checkpoint format, with task semantics in an adjacent manifest.
    from training import save_ckpt
    from training.TrainConfig import TrainConfig
    root = Path(output)
    root.mkdir(parents=True,exist_ok=True)
    save_ckpt(params,opt,np.random.get_state(),mc,
              TrainConfig(num_steps=config.transfer_steps,batch_size=config.batch_size,target_disruption=None),
              config.transfer_steps,savepath=str(root/'target.ckpt'))
    from .common import write_json
    metadata['checkpoint_sha256']=file_hash(root/'target.ckpt')
    write_json(root/'target.json',metadata)
    if config.checkpoint_retention == 'latest':
        finalize_latest_target(root)
    return nnx.merge(graphdef,params), metadata
