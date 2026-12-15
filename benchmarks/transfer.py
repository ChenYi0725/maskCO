"""Minimal native-label MVC/Clique adapters, plus separately named reductions.

Reuse the MISModel encoder and binary decoder architecture. Target labels,
constraint projection and task names are explicit; no MIS-only M12 on MVC.
"""
from pathlib import Path
import time
import numpy as np
from .common import digest, Unsupported, append_jsonl, stream_seed
from .datasets import adjacency, generate_graph, make_record, nested_subsets,graph_stats,validate_manifest
from .metrics import feasible, gap


ENCODER_KEYS = ('encoder', 'init_proj')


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
    r.update(graph_stats(a))
    return r


def target_data(config, task, source_records):
    if task not in ('mis','mvc','maxclique'):
        raise Unsupported(f'No {task} model/label/constraint adapter')
    source_contents = {r['content_hash'] for r in source_records}
    data = []
    for split,count in [('train',config.train_graphs),('validation',config.validation_graphs),
                        (config.evaluation_split,config.test_graphs)]:
        for i in range(count):
            for attempt in range(100):
                seed = stream_seed(config.data_seed,'transfer', [task,split,i,attempt])
                family = 'ba' if task == 'mis' else 'er'
                a, params = generate_graph(config.source_size,family,seed,config.expected_degree)
                r = make_record(a,split,family,seed,params,config.exact_limit,config.reference_timeout,
                                reference_solver=config.reference_solver,reference_cache=Path(config.output)/'references')
                if r['content_hash'] not in source_contents:
                    transformed=target_record(r,task)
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
    return dict(solution=x.astype(int).tolist(),objective=int(x.sum()),feasible=True,
                nfe=2,encoder_nfe=1,decoder_nfe=1,probe_nfe=0,runtime_seconds=time.perf_counter()-start,
                status='completed',termination='target_projection',
                trace=[dict(seconds=time.perf_counter()-start,nfe=2,objective=int(x.sum()),feasible=True)])


def finetune(config, source_params, data, policy, seed, output, validation=None):
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    from models import MISModelConfig
    from training.mis_masking import mask_mis_labels_bernoulli
    from .training import PairedLoader
    from .common import read_json,file_hash
    root=Path(output)
    if config.resume and (root/'target.json').exists() and (root/'target.ckpt').exists():
        info=read_json(root/'target.json')
        if info.get('checkpoint_sha256')==file_hash(root/'target.ckpt'):
            from training import load_ckpt
            params,_,_,saved_mc,_,_=load_ckpt(str(root/'target.ckpt'))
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
    loader = PairedLoader(data,config.batch_size,seed)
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
    update_seconds = validation_seconds = 0.
    validation_history = []
    for step in range(config.transfer_steps):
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
        validation_history.append(metric)
        append_jsonl(Path(output)/'transfer_train_metrics.jsonl',metric)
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
    return nnx.merge(graphdef,params), metadata
