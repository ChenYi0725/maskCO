"""Durable graph jobs, bounded spawn workers and restartable selected-row staging."""
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
from collections import deque
from pathlib import Path
import multiprocessing as mp
import os
import traceback
import numpy as np
import scipy
from .common import digest,read_json,write_json,file_hash,stream_seed
from common.file_lock import file_lock
from .preparation_progress import PreparationProgress, write_display_progress


def initialize_worker(threads):
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]=str(threads)
    from . import reference_solver
    reference_solver.PREPARATION_THREADS=threads
    try:
        from threadpoolctl import threadpool_limits
        reference_solver.PREPARATION_THREAD_LIMIT=threadpool_limits(limits=threads)
    except ImportError:
        pass


def compute(payload):
    from .config import BenchmarkConfig
    from .datasets import make_record,adjacency,generate_graph
    kind=payload['kind']
    if kind=='source':
        saved=read_json(payload['input'])
        item=saved['item']
        if digest(item)!=payload['input_hash'] or saved['checksum']!=payload['input_hash']:
            raise ValueError('Staged source input checksum mismatch')
        a=np.zeros((item['N'],item['N']),bool)
        for i,j in item['edges']:
            a[i,j]=a[j,i]=True
        return make_record(a,item['split'],'er',item['seed'],item['params'],reference=item['reference'],
            reference_provenance='Official MaskCO supplied labels; optimality unverified' if item['reference'] is not None else None,
            reference_solver=payload['solver'],reference_cache=payload['cache'],timeout=payload['timeout'])
    cfg=BenchmarkConfig(**payload['config'])
    if kind=='ood':
        from .preparation import matched_graph
        split,experiment,size,family,regime,index,attempt=payload['spec']
        seed=stream_seed(cfg.data_seed,'prepared_ood',payload['spec'])
        a,params=(matched_graph(size,family,seed,cfg.expected_degree,cfg.degree_tolerance) if experiment=='E6'
                  else generate_graph(size,family,seed,cfg.expected_degree,probability=cfg.edge_probability if regime=='fixed_p' else None))
        params.update(regime=regime,benchmark_scope=[experiment],prepared_protocol='er_controlled_v1')
        return make_record(a,split,family,seed,params,cfg.exact_limit,cfg.reference_timeout,
                           reference_solver=cfg.reference_solver,reference_cache=cfg.reference_cache)
    if kind=='target':
        from .transfer import target_record
        task,split,index,attempt=payload['spec']
        seed=stream_seed(cfg.data_seed,'transfer',payload['spec'])
        family='ba' if task=='mis' else 'er'
        a,params=generate_graph(cfg.source_size,family,seed,cfg.expected_degree)
        r=make_record(a,split,family,seed,params,cfg.exact_limit,cfg.reference_timeout,
                      task='maxcut' if task=='maxcut' else 'mis',reference_solver=cfg.reference_solver,reference_cache=cfg.reference_cache)
        result=r if task=='maxcut' else target_record(r,task)
        return dict(record=result,original_content=r['content_hash'])
    from .experiments import evaluation_cases,context_cases
    r=payload['record']; seed=payload['seed']
    if kind=='E3':
        cases=list(evaluation_cases('E3',cfg,[r],seed))
        return dict(count=len(cases),graphs=list({c['record']['graph_id']:c['record'] for c in cases}.values()))
    if kind=='E10':
        cases=list(context_cases(cfg,[r],seed))
        for c in cases:
            c['initial']=c['initial'].astype(int).tolist()
            if c['conditional_reference_info'] is None:
                raise ValueError('Missing conditional reference')
        return dict(count=len(cases),contexts=cases)
    raise ValueError(f'Unknown preparation job: {kind}')


def load_result(path,identity):
    saved=read_json(path)
    if saved.get('identity')!=identity or saved.get('checksum')!=digest(saved['result']):
        raise ValueError(f'Preparation result corrupted: {path}')
    return saved['result']


def execute_job(root,stage,payload):
    identity=digest(payload)
    path=Path(root)/'tasks'/stage/f'{identity}.json'
    with file_lock(path.with_suffix('.lock')):
        if path.exists():
            return load_result(path,identity)
        try:
            result=compute(payload)
            write_json(path,dict(identity=identity,checksum=digest(result),result=result))
            return load_result(path,identity)
        except BaseException as exc:
            write_json(path.with_suffix('.error.json'),dict(identity=identity,error=str(exc),traceback=traceback.format_exc()))
            raise


class PreparationEngine:
    def __init__(self,root,identity,workers=4,solver_threads=1):
        self.root=Path(root).resolve()/'preparation-state'
        self.identity=identity
        self.workers=workers; self.solver_threads=solver_threads
        self.completed=self.reused=0
        self.pool=None
        self._env={}

    def __enter__(self):
        if self.workers<1 or self.solver_threads<1:
            raise ValueError('workers and solver_threads must be positive')
        self._lock=file_lock(self.root/'prepare.lock',blocking=False)
        self._lock.__enter__()
        try:
            path=self.root/'identity.json'
            if path.exists():
                from .preparation_compat import compatible_identity
                previous=read_json(path)
                if not compatible_identity(previous,self.identity):
                    raise ValueError('Preparation configuration/input/code changed; use a NEW output directory')
                if previous!=self.identity:
                    write_json(path,self.identity)
            else:
                write_json(path,self.identity)
            write_display_progress(self.root/'progress.json',dict(stage='starting',completed_this_run=0,reused_this_run=0))
            names=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')
            self._env={name:os.environ.get(name) for name in names}
            for name in names:
                os.environ[name]=str(self.solver_threads)
            self.pool=ProcessPoolExecutor(max_workers=self.workers,mp_context=mp.get_context('spawn'),
                                          initializer=initialize_worker,initargs=(self.solver_threads,))
            return self
        except BaseException:
            self.restore_environment()
            self._lock.__exit__(None,None,None)
            raise

    def __exit__(self,*exc):
        try:
            if self.pool:
                self.pool.shutdown(wait=True,cancel_futures=True)
        finally:
            self.restore_environment()
            self._lock.__exit__(*exc)

    def restore_environment(self):
        for name,value in self._env.items():
            if value is None:
                os.environ.pop(name,None)
            else:
                os.environ[name]=value

    def map(self,stage,payloads,show_progress=True):
        """Bounded queue, deterministic result order, worker-owned atomic commits."""
        payloads=list(payloads)
        label=stage+(f' seed={payloads[0]["seed"]}' if payloads and 'seed' in payloads[0] else '')
        bar=PreparationProgress(label,len(payloads),enabled=show_progress)
        collected=stage_reused=0
        queue=deque()
        def collect():
            nonlocal collected,stage_reused
            payload,future,cached=queue.popleft()
            if cached is not None:
                result=cached; self.reused+=1
                stage_reused+=1
            else:
                if self.pool:
                    while True:
                        try:
                            result=future.result(timeout=.25)
                            break
                        except FutureTimeout:
                            if future.done():
                                result=future.result()
                                break
                            bar.update(collected,reused=stage_reused)
                else:
                    result=execute_job(self.root,stage,payload)
                self.completed+=1
            collected+=1
            bar.update(collected,reused=stage_reused)
            write_display_progress(self.root/'progress.json',dict(stage=stage,completed_this_run=self.completed,
                       reused_this_run=self.reused,workers=self.workers,solver_threads=self.solver_threads,**bar.snapshot()))
            return result
        try:
            for payload in payloads:
                identity=digest(payload)
                path=self.root/'tasks'/stage/f'{identity}.json'
                if path.exists():
                    queue.append((payload,None,load_result(path,identity)))
                elif self.pool:
                    queue.append((payload,self.pool.submit(execute_job,self.root,stage,payload),None))
                else:
                    queue.append((payload,None,None))
                if len(queue)>=2*self.workers:
                    yield collect()
            while queue:
                yield collect()
        finally:
            bar.close()

    def one(self,stage,payload):
        return next(self.map(stage,[payload],show_progress=False))

    def finish(self):
        names=('source_and_ood_manifest.json','target_manifest.json','all_benchmarks.json','preparation_report.json')
        hashes={name:file_hash(self.root.parent/name) for name in names}
        write_json(self.root/'complete.json',dict(identity=digest(self.identity),files=hashes))
        write_display_progress(self.root/'progress.json',dict(stage='complete',completed_this_run=self.completed,
                   reused_this_run=self.reused,workers=self.workers,solver_threads=self.solver_threads))


def check_prepared_manifest(path):
    """An interrupted preparation must not publish partially assembled data."""
    path=Path(path).resolve()
    state=path.parent/'preparation-state'
    if not (state/'identity.json').exists():
        return
    if not (state/'complete.json').exists() or read_json(state/'progress.json').get('stage')!='complete':
        raise ValueError('Dataset preparation is incomplete; resume preparation before training')
    expected=read_json(state/'complete.json')['files'].get(path.name)
    if expected is None or expected!=file_hash(path):
        raise ValueError('Prepared manifest checksum mismatch')


def preparation_identity(args,graph_path,label_path):
    """Fast restart identity; strict full file hashing is available on demand."""
    root=Path(args.output).resolve()/'preparation-state'
    fingerprint=root/'input-fingerprints.json'
    stored=read_json(fingerprint) if fingerprint.exists() else {}
    inputs={}
    for path in (graph_path,label_path):
        path=Path(path).resolve(); stat=path.stat(); key=str(path)
        stamp=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)
        old=stored.get(key)
        if old and old['stat']!=stamp:
            raise ValueError(f'Input file changed: {path}; use a NEW preparation output')
        sha=file_hash(path) if args.verify_inputs or not old else old['sha256']
        if old and sha!=old['sha256']:
            raise ValueError(f'Input checksum changed: {path}')
        inputs[key]=dict(stat=stamp,sha256=sha)
    write_json(fingerprint,inputs)
    options={k:(str(v.expanduser().resolve()) if isinstance(v,Path) else v) for k,v in vars(args).items()
             if k not in ('workers','solver_threads','verify_inputs')}
    code_root=Path(__file__).resolve().parents[1]
    files=['benchmarks/parallel_preparation.py','benchmarks/preparation.py','benchmarks/datasets.py',
           'benchmarks/experiments.py','benchmarks/transfer.py','benchmarks/reference_solver.py',
           'scripts/prepare_all_benchmarks.py','scripts/prepare_rb_experiment.py','common/file_lock.py',
           'benchmarks/metrics.py','benchmarks/config.py','benchmarks/common.py','common/progress.py']
    return dict(schema=1,options=options,inputs=inputs,numpy=np.__version__,scipy=scipy.__version__,
                code={name:file_hash(code_root/name) for name in files})


def stage_source(args,engine,graph_path,label_path,config,counts):
    from scripts.prepare_rb_experiment import selected_edge_rows
    from .datasets import edges_of
    index_path=engine.root/'source-index.json'
    if index_path.exists():
        saved=read_json(index_path)
        index=saved['rows']
        if saved['checksum']!=digest(index):
            raise ValueError('Source index checksum mismatch')
    else:
        with np.load(graph_path,allow_pickle=False) as f:
            sizes=f['num_nodes']; ids=f['ids'] if 'ids' in f.files else np.arange(len(sizes))
        if sum(counts.values())>len(sizes) or len(ids)!=len(sizes):
            raise ValueError('Invalid source row counts')
        order=np.random.default_rng(args.seed).permutation(len(sizes))[:sum(counts.values())]
        index=[]; offset=0
        for split,count in counts.items():
            for row in order[offset:offset+count]:
                index.append(dict(row=int(row),N=int(sizes[row]),original_id=int(ids[row]),split=split))
            offset+=count
        index.sort(key=lambda r:r['row'])
        write_json(index_path,dict(rows=index,checksum=digest(index)))
    paths={r['row']:engine.root/'inputs'/f'{r["row"]}.json' for r in index}
    missing={r['row']:r for r in index if not paths[r['row']].exists()}
    if missing:
        print(f'Staging {len(missing)} missing NPZ rows; existing staged graphs are preserved.',flush=True)
    bar=PreparationProgress('source staging',len(index),initial=len(index)-len(missing),reused=len(index)-len(missing))
    write_display_progress(engine.root/'progress.json',dict(stage='source_staging',total_inputs=len(index),
                                               staged_inputs=len(index)-len(missing)))
    inputs=engine.identity['inputs']
    try:
        if missing:
            staged_count=len(index)-len(missing)
            with np.load(label_path,allow_pickle=False) as f:
                labels=f['labels']
            for row,edges in selected_edge_rows(graph_path,missing):
                spec=missing[row]; n=spec['N']; original=spec['original_id']
                if labels.ndim!=2 or not 0<=original<len(labels) or labels.shape[1]<n:
                    raise ValueError('Invalid original label ID/width')
                reference=labels[original,:n]
                if not np.isin(reference,[0,1]).all():
                    raise ValueError('Nonbinary source labels')
                edges=edges[edges[:,0]!=edges[:,1]]
                if np.any(edges<0) or np.any(edges>=n):
                    raise ValueError('Invalid source edge')
                a=np.zeros((n,n),bool)
                a[edges[:,0],edges[:,1]]=True; a|=a.T.copy()
                params=dict(import_graph_file_hash=inputs[str(Path(graph_path).resolve())]['sha256'],
                            import_label_file_hash=inputs[str(Path(label_path).resolve())]['sha256'],
                            original_id=original,original_row=row)
                if args.source_nodes and args.source_nodes<n:
                    nodes=np.sort(np.random.default_rng(stream_seed(args.seed,'induced_nodes',row)).choice(n,args.source_nodes,replace=False))
                    a=a[np.ix_(nodes,nodes)]
                    params.update(original_N=n,induced_node_ids=nodes.tolist(),source_protocol='official_ER_induced_subgraph')
                    reference=None
                item=dict(N=len(a),edges=edges_of(a),reference=reference.tolist() if reference is not None else None,
                          params=params,seed=args.seed,split=spec['split'])
                write_json(paths[row],dict(item=item,checksum=digest(item)))
                staged_count+=1
                write_display_progress(engine.root/'progress.json',dict(stage='source_staging',total_inputs=len(index),
                                                           staged_inputs=staged_count))
                bar.update(staged_count)
        else:
            print('All source inputs already staged; compressed edges are not reopened.',flush=True)
    finally:
        bar.close()
    def jobs():
        for spec in index:
            path=paths[spec['row']]
            saved=read_json(path)
            if digest(saved['item'])!=saved['checksum']:
                raise ValueError(f'Staged graph checksum mismatch: {path}')
            yield dict(kind='source',input=str(path),input_hash=saved['checksum'],solver=config.reference_solver,
                       cache=config.reference_cache,timeout=config.reference_timeout)
    return list(engine.map('source',jobs()))


def parallel_ood(config,specs,seen,engine):
    cfg=config.to_dict()
    jobs=[dict(kind='ood',config=cfg,spec=[*s,0]) for s in specs]
    records=[]
    for base,r in zip(specs,engine.map('ood',jobs)):
        for attempt in range(100):
            if r['content_hash'] not in seen:
                break
            r=engine.one('ood',dict(kind='ood',config=cfg,spec=[*base,attempt+1]))
        else:
            raise ValueError('Unable to isolate OOD graph contents')
        seen.add(r['content_hash']); records.append(r)
    return records


def parallel_targets(config,task,source_records,engine):
    from .datasets import validate_manifest
    seen={r['content_hash'] for r in source_records}
    specs=[(task,split,i) for split,count in [('train',config.train_graphs),('validation',config.validation_graphs),
           (config.evaluation_split,config.test_graphs)] for i in range(count)]
    cfg=config.to_dict(); records=[]
    jobs=[dict(kind='target',config=cfg,spec=[*s,0]) for s in specs]
    for spec,result in zip(specs,engine.map('target-'+task,jobs)):
        for attempt in range(100):
            r=result['record']
            if result['original_content'] not in seen and r['content_hash'] not in seen:
                break
            result=engine.one('target-'+task,dict(kind='target',config=cfg,spec=[*spec,attempt+1]))
        else:
            raise ValueError('Cannot isolate target content')
        seen.update((result['original_content'],r['content_hash'])); records.append(r)
    validate_manifest(records)
    return records
