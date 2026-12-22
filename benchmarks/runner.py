"""Unified lifecycle, shared training cohorts and honest per-job outcomes."""
from dataclasses import replace
from pathlib import Path
from collections import Counter, OrderedDict
import math
import time
import traceback
import numpy as np
from .common import (digest, file_hash, write_json, read_json, append_jsonl, read_jsonl,
                     stream_seed, environment, now, Unsupported, MissingReference)
from .config import EXPERIMENTS
from .datasets import (prepare, adjacency, nested_subsets, reference_tier, greedy, local_search,
                       exact_mis, validate_manifest, export_npz)
from .metrics import feasible, gap, diversity, refinement, jaccard, time_to_target, gap_integral
from .checkpoints import CheckpointRegistry
from .inference import ModelSolver, MockSolver
from .experiments import evaluation_cases, context_cases, evaluation_records
from .reporting import summarize


def failure_status(exc):
    text = str(exc).lower()
    if isinstance(exc, Unsupported):
        return 'unsupported'
    if isinstance(exc, MissingReference):
        return 'missing_reference'
    if isinstance(exc, FileNotFoundError):
        return 'missing_checkpoint'
    if isinstance(exc, TimeoutError):
        return 'timeout'
    if 'out of memory' in text or 'resource_exhausted' in text:
        return 'oom'
    return 'failed'


def plan(config):
    methods = config.methods()
    training = len(methods) if not config.checkpoint and not config.checkpoint_run_id else 0
    extra_subset = len({f for f in config.data_fractions if f<1})*len(methods) if 'E4' in config.experiments else 0
    extra_tiers = len({t for t in config.reference_tiers if t!='clean'})*len(methods) if 'E10' in config.experiments else 0
    transfer = len(config.transfer_targets)*len(config.transfer_policies)*len(config.transfer_fractions)*len(methods) if 'E7' in config.experiments else 0
    return dict(profile=config.profile,backend=config.backend,task=config.task,full_training=config.full_training,
                data=config.manifest or config.dataset_sources or ('synthetic_smoke_exact (generated only on prepare/run)' if config.profile=='smoke' else 'MISSING: explicit manifest/dataset_sources required'),
                checkpoint=config.checkpoint or config.checkpoint_run_id or 'shared source training registry',
                jobs=[dict(experiment_id=e,strategy=s,curriculum=c,seed=seed) for e in config.experiments for s,c,seed in methods],
                evaluation_jobs=len(config.experiments)*len(methods),shared_source_training_runs=training,
                additional_subset_training_runs=extra_subset,additional_reference_tier_runs=extra_tiers,
                transfer_runs_upper_bound=transfer,
                gradient_updates_upper_bound=(training+extra_subset+extra_tiers)*config.train_steps+transfer*config.transfer_steps,
                source_data_shape=dict(N=config.source_size,train_graphs=config.train_graphs,batch_size=config.batch_size),
                inference_budgets=dict(nfe=config.nfe_budgets,seconds=config.time_budgets,candidates=config.diversity_candidates),
                progress_saving=dict(every_epochs=config.checkpoint_every_epochs,
                    retention=config.checkpoint_retention,
                    source_default='every_update', target_default='every_epoch',
                    validation_checkpoint=True, final_checkpoint=True),
                hardware_seconds_estimate=None,hardware_seconds_reason='Unknown until measured on target hardware; no extrapolated fake cost',
                warning='No jobs executed. Unsupported target adapters count in upper bound; no automatic downloads.')


class Runner:
    def __init__(self, config, allow_training=True):
        self.config, self.root = config, Path(config.output)
        self.registry = CheckpointRegistry(self.root)
        self.env = environment()
        self.sources, self.solvers = {}, OrderedDict()
        self.saved_graphs={}
        self.allow_training=allow_training

    def prepare(self):
        started=time.perf_counter()
        self.root.mkdir(parents=True,exist_ok=True)
        self.manifest = prepare(self.config,self.root/'dataset_manifest.json')
        self.records = self.manifest['graphs']
        write_json(self.root/'run_config.json',self.config.to_dict())
        write_json(self.root/'plan.json',plan(self.config))
        write_json(self.root/'preprocessing.json',dict(seconds=time.perf_counter()-started,
            reference_solver_seconds=sum(r.get('reference_seconds') or 0 for r in self.records),
            origin=self.manifest['origin'],included_in_training_time=False))
        return self.manifest

    def source(self, strategy, curriculum, seed, fraction=1., tier='clean'):
        config = self.config
        train = [r for r in self.records if r['split']=='train']
        train = nested_subsets(train,[fraction],stream_seed(seed,'subset'))[str(fraction)]
        train = [reference_tier(r,tier,stream_seed(seed,'reference_tier',r['graph_id'])) for r in train]
        data_hash = digest([(r['graph_id'],r['reference']) for r in train])
        model_hash = digest(dict(model=config.model,mask=config.method_config(strategy,curriculum),seed=seed,
                                 batch_size=config.batch_size,steps=config.train_steps,lr=config.learning_rate,
                                 optimizer=config.optimizer_type,weight_decay=config.weight_decay,lr_warmup_steps=config.warmup_steps,
                                 end_lr=config.end_lr,clip_norm=config.clip_norm,
                                 budget=config.data_budget,validation_every=config.validation_every,
                                 validation_ids=[r['graph_id'] for r in self.records if r['split']=='validation'],
                                 validation_reference_hash=digest([(r['graph_id'],r['reference']) for r in self.records if r['split']=='validation']),
                                 inference_policy=config.inference_policy,nfe=config.nfe_budgets,warmup=config.warmup_calls))
        identity = dict(data_hash=data_hash,model_hash=model_hash,code_hash=self.env['code_hash'],backend=config.backend,
                        runtime=dict(packages=self.env['packages'],devices=self.env['devices']))
        run_id = digest(identity)
        if run_id in self.sources:
            return self.sources[run_id]
        if config.backend=='mock':
            result = dict(run_id=run_id,sha256=None,path=None,mock=True,unique_pairs=len(train),data_hash=data_hash)
        elif config.checkpoint or config.checkpoint_run_id:
            if fraction<1 or tier!='clean':
                raise Unsupported('Subset/reference-tier retraining requires source training, not relabeling one external checkpoint')
            result = self.registry.resolve(run_id=config.checkpoint_run_id,path=config.checkpoint,selection=config.checkpoint_selection)
            if result.get('role')=='target':
                raise Unsupported('Target-task checkpoint cannot be relabeled as an MIS source run')
            from training import load_ckpt
            _,_,_,_,tc,_ = load_ckpt(result['path'])
            actual = getattr(tc,'masking',None) or dict(strategy='original',curriculum=False)
            from masking import MaskingConfig
            if MaskingConfig(**actual).strategy != config.method_config(strategy,curriculum)['strategy'] or bool(actual.get('curriculum',False)) != curriculum:
                raise Unsupported('External checkpoint training strategy does not match requested method label')
            result.update(unique_pairs=len(train),data_hash=data_hash)
        else:
            job_id = digest(dict(kind='train',**identity))
            directory = self.root/'jobs'/job_id
            path = directory/'job.json'
            metadata = self.job_metadata(job_id,'TRAIN',strategy,curriculum,seed,identity)
            reusable = False
            if not self.allow_training or (config.skip_completed and path.exists() and read_json(path)['status']=='completed'):
                try:
                    result = self.registry.resolve(run_id=run_id,selection=config.checkpoint_selection)
                    reusable = True
                except (ValueError, FileNotFoundError):
                    if not self.allow_training or not config.resume:
                        raise
                    # Recover an owned source run via its validated progress/backup.
            if not reusable:
                metadata.update(status='running',started=now())
                write_json(path,metadata)
                try:
                    from .training import train_source
                    full_size=sum(r['split']=='train' for r in self.records)
                    steps = config.train_steps if config.data_budget=='updates' else max(1,math.ceil(config.train_steps*len(train)/max(1,full_size)))
                    result = train_source(config,train,[r for r in self.records if r['split']=='validation'],
                                          self.root/'training'/run_id,run_id,self.registry,strategy,curriculum,seed,data_hash,
                                          steps=steps,resume=config.resume)
                    metadata.update(status='completed',finished=now(),checkpoint=result)
                except Exception as exc:
                    metadata.update(status=failure_status(exc),finished=now(),failure_reason=str(exc))
                    write_json(path,metadata)
                    raise
                write_json(path,metadata)
            result.update(unique_pairs=len(train),data_hash=data_hash)
        self.sources[run_id]=result
        return result

    def solver(self, source):
        if self.config.backend=='mock':
            return MockSolver()
        key = source['sha256']
        if key in self.solvers:
            self.solvers.move_to_end(key)
        if key not in self.solvers:
            # Bound resident inference parameters during long, multi-cohort runs.
            while len(self.solvers)>=self.config.solver_cache_size:
                self.solvers.popitem(last=False)
            from training import load_ckpt
            from flax import nnx
            params,_,_,mc,_,_ = load_ckpt(source['path'])
            graphdef = nnx.graphdef(mc.construct_model())
            self.solvers[key] = ModelSolver(graphdef,params,self.config.inference_policy)
        return self.solvers[key]

    def job_metadata(self,job_id,experiment,strategy,curriculum,seed,settings):
        return dict(job_id=job_id,run_id=job_id,experiment_id=experiment,strategy_id=strategy,curriculum=curriculum,
                    training_seed=seed,profile=self.config.profile,backend=self.config.backend,task=self.config.task,
                    settings=settings,method_config_hash=digest(self.config.method_config(strategy,curriculum)),
                    data_manifest_hash=self.manifest['manifest_hash'],environment=self.env,
                    source_checkpoint_hash=None,started=None,finished=None,status='planned',failure_reason=None)

    def base_row(self, metadata, record, condition):
        c = self.config
        cohort=digest({k:v for k,v in metadata['settings'].items() if k not in ('strategy','curriculum','seed','checkpoint_sha256')})
        return dict(experiment_id=metadata['experiment_id'],run_id=metadata['run_id'],graph_id=record['graph_id'],comparison_cohort=cohort,
                    parent_id=record.get('parent_id'),strategy_id=metadata['strategy_id'],curriculum=metadata['curriculum'],
                    training_seed=metadata['training_seed'],inference_seed=stream_seed(metadata['training_seed'],'inference',record['graph_id']),
                    task=record['task'],N=record['N'],E=record['E'],distribution=record['family'],split=record['split'],
                    budget_type='nfe',budget=max(c.nfe_budgets),reference_value=record.get('reference_value'),
                    proven_optimal=record['proven_optimal'],reference_provenance=record['reference_provenance'],
                    source_checkpoint_hash=metadata['source_checkpoint_hash'],data_manifest_hash=self.manifest['manifest_hash'],
                    condition=condition,condition_id=digest(condition),backend=c.backend,inference_strategy=c.inference_policy,
                    training_strategy=metadata['strategy_id'],objective=None,gap=None,feasible=False,nfe=None,
                    generator_params=record['generator_params'],mean_degree=record['mean_degree'],
                    degree_variance=record['degree_variance'],clustering=record['clustering'],components=record['components'],density=record['density'],
                    runtime_seconds=None,status='planned',failure_reason=None,phase='confirmation' if record['split']=='confirmation' else 'exploratory')

    def record_result(self,directory,metadata,record,condition,result,**extra):
        saved=self.saved_graphs.setdefault(str(directory),set())
        if record['graph_id'] not in saved:
            append_jsonl(directory/'evaluation_graphs.jsonl',record)
            saved.add(record['graph_id'])
        row = self.base_row(metadata,record,condition)
        row.update({k:v for k,v in result.items() if k not in ('solution','trace')})
        solution = result.get('solution')
        if solution is not None:
            row['feasible'] = feasible(adjacency(record),solution,record['task'])
            if not row['feasible']:
                row['objective']=None
                row['status']='infeasible'
        row.update(gap(row['objective'] if row['feasible'] else None,record.get('reference_value'),
                       maximize=record['task']!='mvc',proven_optimal=record['proven_optimal']))
        row.update(extra)
        row['result_id']=digest([metadata['job_id'],record['graph_id'],condition])
        if solution is not None:
            append_jsonl(directory/'solutions.jsonl',dict(result_id=row['result_id'],graph_id=record['graph_id'],solution=solution))
        for event in result.get('trace',[]):
            append_jsonl(directory/'trace.jsonl',dict(result_id=row['result_id'],graph_id=record['graph_id'],**event))
        append_jsonl(directory/'instance_results.jsonl',row)
        return row

    def run_cases(self,directory,metadata,source,experiment,fraction=1.,tier='clean'):
        c = self.config
        solver = self.solver(source)
        stream_solutions={}
        cases = evaluation_cases(experiment,c,self.records,metadata['training_seed'])
        if experiment=='E10':
            cases=list(cases)
            cases = [dict(case,condition={**case['condition'],'phase':'reference','tier':tier}) for case in cases]
            if tier=='clean':
                cases += list(context_cases(c,self.records,metadata['training_seed']))
        for case in cases:
            r,condition = case['record'],dict(case['condition'])
            if experiment=='E4':
                condition.update(data_fraction=fraction,data_budget=c.data_budget)
            a,initial = adjacency(r),case.get('initial')
            try:
                if any(source_record['content_hash']==r['content_hash'] and source_record['split']!=r['split'] for source_record in self.records):
                    raise ValueError('Generated evaluation graph duplicates content from another split')
                initial_extra={}
                if experiment=='E3' and condition['start']=='stream' and case['stream_id'] in stream_solutions:
                    from .datasets import repair
                    initial,repair_info=repair(a,stream_solutions[case['stream_id']],metadata['training_seed'])
                    case['repair']=repair_info
                if initial is not None:
                    initial_extra.update(initial_solution=np.asarray(initial,dtype=int).tolist(),initial_objective=int(np.sum(initial)))
                if experiment=='E3' and condition['start']=='greedy_repair':
                    started=time.perf_counter()
                    solution=greedy(a,current=initial)
                    result=dict(solution=solution.astype(int).tolist(),objective=int(solution.sum()),feasible=True,nfe=0,
                                encoder_nfe=0,decoder_nfe=0,probe_nfe=0,runtime_seconds=time.perf_counter()-started,status='completed',
                                budget_type='greedy_pass',budget=1)
                elif experiment=='E11' or case.get('candidate_count'):
                    results=[]
                    for candidate in range(case['candidate_count']):
                        candidate_start=time.perf_counter()
                        try:
                            result=self.solve_case(solver,r,metadata,case,candidate=candidate,temperature=1.)
                        except Exception as exc:
                            result=dict(status=failure_status(exc),failure_reason=str(exc),feasible=False,
                                        solution=None,nfe=None,runtime_seconds=time.perf_counter()-candidate_start)
                            if c.fail_fast:
                                raise
                        results.append(result)
                        append_jsonl(directory/'candidates.jsonl',dict(graph_id=r['graph_id'],condition=condition,
                                      candidate=candidate,**result))
                    solutions=[v['solution'] if v.get('feasible') else None for v in results]
                    stats=diversity(solutions,a,r['reference_value'],c.quality_threshold)
                    valid=[v for v in results if v.get('feasible')]
                    result=dict(max(valid,key=lambda v:v['objective'])) if valid else dict(status='failed',feasible=False)
                    result.update(stats,nfe=sum(v.get('nfe',0) for v in results) if all(v.get('nfe') is not None for v in results) else None,
                                  runtime_seconds=sum(v['runtime_seconds'] for v in results),
                                  encoder_nfe=sum(v.get('encoder_nfe',0) for v in results),
                                  decoder_nfe=sum(v.get('decoder_nfe',0) for v in results),
                                  probe_nfe=sum(v.get('probe_nfe',0) for v in results))
                    merged_trace=[]
                    offset_seconds=offset_nfe=0
                    best_objective=None
                    for candidate_result in results:
                        for event in candidate_result.get('trace',[]):
                            if event.get('feasible'):
                                best_objective=max(best_objective or 0,event['objective'])
                            merged_trace.append({**event,'seconds':offset_seconds+event['seconds'],
                                                 'nfe':offset_nfe+event['nfe'],'objective':best_objective})
                        offset_seconds+=candidate_result['runtime_seconds']
                        offset_nfe+=candidate_result.get('nfe') or 0
                    result['trace']=merged_trace
                    result['candidate_failures']=sum(v['status'] not in ('completed','timeout') for v in results)
                    if result['candidate_failures']:
                        result['status']='partial'
                    if experiment=='E8':
                        result.update(budget_type='candidates',budget=case['candidate_count'])
                else:
                    case['initial']=initial
                    result=self.solve_case(solver,r,metadata,case)
                if experiment=='E3' and condition['start']=='stream' and result.get('solution') is not None:
                    stream_solutions[case['stream_id']]=np.array(result['solution'],bool)
                extras=dict(unique_training_pairs=source['unique_pairs'],data_fraction=fraction,reference_tier=tier,**initial_extra)
                for name in ('perturbation','repair','conditional_reference','conditional_reference_info'):
                    if name in case:
                        extras[name]=case[name]
                if initial is not None and result.get('solution') is not None:
                    if experiment in ('E9','E3'):
                        extras.update(refinement(int(np.sum(initial)),result['objective'],r['reference_value']))
                        extras['solution_jaccard_change']=jaccard(initial,result['solution'])
                    if experiment=='E10':
                        conditional_info=case.get('conditional_reference_info') or {}
                        conditional_metrics=gap(result['objective'],case.get('conditional_reference'),
                                                proven_optimal=conditional_info.get('proven_optimal',False))
                        extras['conditional_gap']=conditional_metrics['gap']
                        extras['conditional_gap_type']=conditional_metrics['gap_type']
                if result.get('trace'):
                    horizon=case.get('seconds_budget',result['runtime_seconds'])
                    target=r['reference_value']*(1-c.target_gap/100)
                    extras['time_to_target']=time_to_target(result['trace'],target,horizon)
                    extras.update(gap_integral(result['trace'],r['reference_value'],horizon))
                self.record_result(directory,metadata,r,condition,result,**extras)
            except Exception as exc:
                self.record_result(directory,metadata,r,condition,dict(status=failure_status(exc),failure_reason=str(exc),feasible=False))
                if c.fail_fast:
                    raise
        if experiment=='E1':
            for r in evaluation_records(c,self.records,'E1'):
                for baseline in ('min_degree_greedy','local_search'):
                    started=time.perf_counter()
                    x=greedy(adjacency(r)) if baseline=='min_degree_greedy' else local_search(adjacency(r),seed=metadata['training_seed'])
                    self.record_result(directory,metadata,r,dict(baseline=baseline),
                                       dict(solution=x.astype(int).tolist(),objective=int(x.sum()),feasible=True,
                                            nfe=0,runtime_seconds=time.perf_counter()-started,status='completed',solver_kind=baseline,
                                            budget_type='greedy_pass' if baseline=='min_degree_greedy' else 'local_search_rounds',
                                            budget=1 if baseline=='min_degree_greedy' else 20))

    def solve_case(self,solver,record,metadata,case,candidate=0,temperature=0.):
        c=self.config
        warmup_start=time.perf_counter()
        for _ in range(c.warmup_calls):
            solver.warmup(record['N'],stream_seed(metadata['training_seed'],'warmup',record['graph_id']))
        warmup_seconds=time.perf_counter()-warmup_start
        seed=stream_seed(metadata['training_seed'],'inference',[record['graph_id'],candidate])
        result=solver.solve(adjacency(record),seed,nfe_budget=case['nfe_budget'],seconds_budget=case.get('seconds_budget'),
                            initial=case.get('initial'),keep_rate=c.keep_rate,
                            inference_mask=case.get('inference_mask','original'),temperature=temperature,
                            preserve_context=case.get('preserve_context',False))
        result.update(inference_seed=seed,warmup_seconds=warmup_seconds,budget_type='seconds' if case.get('seconds_budget') else 'nfe',
                      budget=case.get('seconds_budget',case['nfe_budget']),
                      inference_mask=case.get('inference_mask','original'),cold_warm='warm' if c.warmup_calls else 'cold',
                      peak_memory=None,peak_memory_reason='No portable per-job peak memory counter')
        return result

    def training_efficiency(self,directory,metadata,source):
        metrics=read_jsonl(self.root/'training'/source['run_id']/'train_metrics.jsonl') if not source.get('mock') else []
        if not metrics:
            raise Unsupported('E2 requires periodic validation history; external/mock checkpoint has no training curve')
        validation=[r for r in self.records if r['split']=='validation']
        by_id={r['graph_id']:r for r in validation}
        for event in metrics:
            for item in event.get('validation_instances',[]):
                self.record_result(directory,metadata,by_id[item['graph_id']],dict(step=event['step']),
                                   dict(status='completed',feasible=True,objective=item['objective'],nfe=item['nfe'],
                                        runtime_seconds=item['runtime_seconds']),**event)
        # Aggregate target crossing is predefined, never picked from test performance.
        trace=[dict(seconds=e['training_seconds'],objective=e['validation_gap'],feasible=e['validation_gap'] is not None,
                    step=e['step']) for e in metrics if e.get('validation_gap') is not None]
        horizon=metrics[-1]['training_seconds']
        write_json(directory/'training_efficiency.json',dict(
            time_to_target=time_to_target(trace,self.config.target_gap,horizon,maximize=False),
            steps_to_target=next((e['step'] for e in metrics if e.get('validation_gap') is not None and e['validation_gap']<=self.config.target_gap),None),
            epochs_to_target=next((e['epoch'] for e in metrics if e.get('validation_gap') is not None and e['validation_gap']<=self.config.target_gap),None),
            censored=not any(e.get('validation_gap') is not None and e['validation_gap']<=self.config.target_gap for e in metrics),
            target_gap=self.config.target_gap,target_source=self.config.target_source,history=metrics))

    def transfer(self,directory,metadata,source):
        from .transfer import target_data,finetune,solve_target,project,target_record,cover_from_mis_result
        from .metrics import objective
        from flax import nnx
        from training import load_ckpt
        c=self.config
        params=None
        if c.backend=='real':
            params,_,_,_,_,_=load_ckpt(source['path'])
        for task in c.transfer_targets:
            try:
                data=target_data(c,task,self.records)
            except Unsupported as exc:
                # Unknown target tasks remain explicit blockers.
                append_jsonl(directory/'unsupported.jsonl',dict(task=task,status='unsupported',reason=str(exc)))
                continue
            write_json(directory/f'target-{task}-manifest.json',dict(graphs=data))
            train=[r for r in data if r['split']=='train']
            test=[r for r in data if r['split']==c.evaluation_split]
            for fraction,subset in nested_subsets(train,c.transfer_fractions,stream_seed(metadata['training_seed'],'target_subset')).items():
                for policy in c.transfer_policies:
                    condition=dict(target=task,policy=policy,data_fraction=float(fraction))
                    target_identity=dict(task=task,policy=policy,seed=metadata['training_seed'],model=c.model,
                                         data_hash=digest([(r['graph_id'],r['reference']) for r in subset]),
                                         steps=c.transfer_steps,lr=c.learning_rate,optimizer='adamw',weight_decay=1e-4,
                                         target_validation_every=c.target_validation_every,
                                         validation_hash=digest([(r['graph_id'],r['reference']) for r in data if r['split']=='validation']),
                                         code_hash=self.env['code_hash'],source_hash=None if policy=='scratch' else source['sha256'])
                    target_run_id=digest(target_identity)
                    subroot=self.root/'transfer'/target_run_id
                    if c.backend=='real':
                        model,info=finetune(c,params,subset,policy,metadata['training_seed'],subroot,
                                            validation=[r for r in data if r['split']=='validation'])
                        self.registry.register(target_run_id,subroot/'target.ckpt',c.transfer_steps,
                            target_identity['data_hash'],digest(target_identity),role='target',task=task,policy=policy,
                            source_checkpoint_hash=target_identity['source_hash'])
                    else:
                        model,info=None,dict(mock_training=True,reason='Infrastructure mock; no encoder-freeze/transfer claim')
                    for r in test:
                        if c.backend=='real':
                            result=solve_target(model,r,stream_seed(metadata['training_seed'],'target_eval',r['graph_id']))
                        else:
                            x=project(adjacency(r),np.random.default_rng(metadata['training_seed']).random(r['N']),task)
                            result=dict(solution=x.astype(int).tolist(),objective=objective(adjacency(r),x,task),feasible=True,status='completed',nfe=0,runtime_seconds=0.,mock=True)
                        self.record_result(directory,metadata,r,condition,result,transfer=info)
            if not c.transfer_direct_baselines:
                continue
            # Direct equivalence reduction is a separate baseline, never a transfer gain.
            for r in test:
                original_a=adjacency(r)
                if task=='maxcut':
                    # Zero-shot MIS scores projected into a cut; no equivalence claim.
                    solver=self.solver(source)
                    result=solve_target(nnx.merge(solver.graphdef,solver.params),r,
                                        stream_seed(metadata['training_seed'],'cut_projection',r['graph_id'])) if c.backend=='real' else dict(
                                            solution=project(original_a,np.arange(r['N']),'maxcut').astype(int).tolist(),
                                            feasible=True,status='completed',nfe=0,runtime_seconds=0.,mock=True)
                    result['objective']=objective(original_a,result['solution'],'maxcut')
                    self.record_result(directory,metadata,r,dict(target=task,policy='direct_projection_baseline'),result)
                    continue
                mis_graph=~original_a if task=='maxclique' else original_a.copy()
                np.fill_diagonal(mis_graph,False)
                result=self.solver(source).solve(mis_graph,stream_seed(metadata['training_seed'],'reduction',r['graph_id']),nfe_budget=max(c.nfe_budgets))
                if task=='mvc':
                    result=cover_from_mis_result(result,r['N'])
                self.record_result(directory,metadata,r,dict(target=task,policy='direct_reduction_baseline'),result)

    def execute(self,experiment,strategy,curriculum,seed):
        c=self.config
        settings={k:v for k,v in c.to_dict().items() if k not in ('output','resume','skip_completed','fail_fast','experiments','strategies','curriculum','seeds')}
        settings.update(experiment=experiment,strategy=strategy,curriculum=curriculum,seed=seed,
                        data_hash=self.manifest['manifest_hash'],code_hash=self.env['code_hash'],
                        runtime=dict(packages=self.env['packages'],devices=self.env['devices'],platform=self.env['platform']))
        # Resolve source first: completed eval keys include the actual checkpoint bytes.
        try:
            if c.task!='mis':
                raise Unsupported('Source task currently MIS only; target tasks are E7 adapters')
            source=self.source(strategy,curriculum,seed)
            settings['checkpoint_sha256']=source['sha256']
            if experiment in ('E4','E10'):
                dependencies={}
                for variant in c.data_fractions if experiment=='E4' else c.reference_tiers:
                    fraction,tier=(variant,'clean') if experiment=='E4' else (1.,variant)
                    dependencies[str(variant)]=self.source(strategy,curriculum,seed,fraction,tier)['sha256']
                settings['variant_checkpoint_hashes']=dependencies
        except Exception as exc:
            source=None
            blocker=exc
        job_id=digest(settings)
        directory=self.root/'jobs'/job_id
        metadata=self.job_metadata(job_id,experiment,strategy,curriculum,seed,settings)
        path=directory/'job.json'
        if c.skip_completed and path.exists() and read_json(path)['status']=='completed':
            saved=read_json(path)
            artifacts=saved.get('artifacts',{})
            if artifacts and all((directory/name).is_file() and file_hash(directory/name)==sha for name,sha in artifacts.items()):
                return saved
        metadata.update(started=now(),status='running',source_checkpoint_hash=source['sha256'] if source else None)
        write_json(path,metadata)
        # A rerun replaces its own partial artifacts; other methods/cohorts are untouched.
        self.saved_graphs[str(directory)]=set()
        for name in ('instance_results.jsonl','solutions.jsonl','trace.jsonl','candidates.jsonl','unsupported.jsonl','evaluation_graphs.jsonl'):
            (directory/name).write_text('',encoding='utf-8')
        started=time.perf_counter()
        try:
            if source is None:
                raise blocker
            if experiment=='E2':
                self.training_efficiency(directory,metadata,source)
            elif experiment=='E7':
                self.transfer(directory,metadata,source)
            elif experiment in ('E4','E10'):
                variants=c.data_fractions if experiment=='E4' else c.reference_tiers
                for variant in variants:
                    fraction,tier=(variant,'clean') if experiment=='E4' else (1.,variant)
                    checkpoint=self.source(strategy,curriculum,seed,fraction,tier)
                    local_metadata={**metadata,'source_checkpoint_hash':checkpoint['sha256']}
                    self.run_cases(directory,local_metadata,checkpoint,experiment,fraction,tier)
            else:
                self.run_cases(directory,metadata,source,experiment)
            rows=read_jsonl(directory/'instance_results.jsonl')
            unsuccessful=[r for r in rows if r['status'] not in ('completed','timeout')]
            blockers=read_jsonl(directory/'unsupported.jsonl')
            metadata.update(status='partial' if unsuccessful or blockers else 'completed',instance_count=len(rows),
                            instance_status_counts=dict(Counter(r['status'] for r in rows)),
                            failure_reason=f'{len(unsuccessful)} unsuccessful instances; {len(blockers)} unsupported subcases' if unsuccessful or blockers else None)
            if not rows and experiment!='E2':
                metadata.update(status='unsupported',failure_reason='No executable instances')
        except Exception as exc:
            saved_rows=read_jsonl(directory/'instance_results.jsonl')
            metadata.update(status='partial' if saved_rows else failure_status(exc),failure_reason=str(exc),
                            blocker_status=failure_status(exc),instance_count=len(saved_rows),traceback=traceback.format_exc())
            if c.fail_fast:
                metadata.update(finished=now(),wall_seconds=time.perf_counter()-started)
                write_json(path,metadata)
                raise
        metadata.update(finished=now(),wall_seconds=time.perf_counter()-started)
        metadata['artifacts']={name:file_hash(directory/name) for name in ('instance_results.jsonl','solutions.jsonl','trace.jsonl') if (directory/name).exists()}
        write_json(path,metadata)
        return metadata

    def run(self):
        if self.config.profile=='full' and not self.config.full_training:
            raise ValueError('full profile requires explicit --allow-full-training; dry-run is always safe')
        try:
            self.prepare()
        except Exception as exc:
            self.root.mkdir(parents=True,exist_ok=True)
            blocked=[]
            for e in self.config.experiments:
                for s,m,seed in self.config.methods():
                    job_id=digest([self.config.to_dict(),e,s,m,seed,'prepare_blocked'])
                    row=dict(job_id=job_id,run_id=job_id,experiment_id=e,strategy_id=s,curriculum=m,
                             training_seed=seed,status=failure_status(exc),failure_reason=str(exc),started=now(),finished=now())
                    write_json(self.root/'jobs'/job_id/'job.json',row)
                    blocked.append(row)
            summarize(self.root,self.config.bootstrap_samples)
            if self.config.fail_fast:
                raise
            return blocked
        results=[]
        for experiment in self.config.experiments:
            for strategy,curriculum,seed in self.config.methods():
                results.append(self.execute(experiment,strategy,curriculum,seed))
        summarize(self.root,self.config.bootstrap_samples)
        return results

    def train_cohorts(self):
        result={}
        for strategy,curriculum,seed in self.config.methods():
            cohorts=[(1.,'clean')]
            if 'E4' in self.config.experiments:
                cohorts += [(f,'clean') for f in self.config.data_fractions]
            if 'E10' in self.config.experiments:
                cohorts += [(1.,tier) for tier in self.config.reference_tiers]
            for fraction,tier in cohorts:
                ref=self.source(strategy,curriculum,seed,fraction,tier)
                result[ref['run_id']]=ref
        return list(result.values())
