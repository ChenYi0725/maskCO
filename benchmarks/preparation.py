"""Explicit offline preparation for all benchmark cells, with no test-label leakage."""
from dataclasses import replace
from pathlib import Path
from collections import Counter
import numpy as np
from .common import digest, stream_seed, write_json
from .datasets import adjacency, edges_of, generate_graph, make_record, validate_manifest
from .experiments import evaluation_cases, context_cases


ID_EXPERIMENTS = ['E1','E3','E4','E8','E9','E10','E11']


def matched_graph(n, family, seed, degree, tolerance):
    requested=degree
    if family=='ba':
        candidates=range(1,max(2,n))
        m=min(candidates,key=lambda m: abs(2*m*(n-m)/n-degree))
        requested=2*m
    for attempt in range(100):
        a,params=generate_graph(n,family,stream_seed(seed,'degree_match',attempt),requested)
        actual=float(a.sum()/n)
        if abs(actual-degree)<=tolerance:
            params.update(requested_mean_degree=degree,actual_mean_degree=actual,
                          degree_match_tolerance=tolerance,degree_match_attempts=attempt+1)
            return a,params
    raise ValueError(f'Cannot degree-match {family} N={n} to {degree}; adjust controls explicitly')


def prepare_suite(config, source_records, directory, *, ood_graphs=4,
                  target_train=32,target_validation=8,target_test=8,engine=None):
    """Source ER labels are retained; OOD/target references are generated and audited."""
    from .transfer import target_data
    if min(ood_graphs,target_train,target_validation,target_test)<1:
        raise ValueError('Preparation counts must be positive')
    if config.source_family!='er' or any(r['family']!='er' or r['task']!='mis' for r in source_records):
        raise ValueError('Controlled scale/distribution suite requires an ER source cohort')
    root=Path(directory).resolve()
    root.mkdir(parents=True,exist_ok=True)
    records=list(source_records)
    for r in records:
        r['generator_params']['benchmark_scope']=ID_EXPERIMENTS.copy()
        r['graph_id']=digest([r['content_hash'],r['generator_params']])
    seen={r['content_hash'] for r in records}
    train=[r for r in records if r['split']=='train']
    if not train:
        raise ValueError('Missing source training cohort')
    n=int(np.median([r['N'] for r in train]))
    degree=float(np.mean([r['mean_degree'] for r in train]))
    probability=float(np.mean([r['density'] for r in train]))
    config=replace(config,source_size=n,expected_degree=degree,edge_probability=probability)
    if any(size<=degree for size in config.test_sizes):
        raise ValueError('E5 expected-degree controls require all test sizes > source mean degree')
    if engine:
        from .parallel_preparation import parallel_ood
        specs=[]
        for split in ('test','confirmation'):
            cells=[('E5',size,'er',regime) for size in config.test_sizes for regime in ('expected_degree','fixed_p')]
            cells += [('E6',n,family,'matched_degree') for family in config.families]
            specs.extend((split,e,size,f,regime,i) for e,size,f,regime in cells for i in range(ood_graphs))
        records.extend(parallel_ood(config,specs,seen,engine))
    for split in ('test','confirmation'):
        if engine:
            break
        cells=[('E5',size,'er',regime) for size in config.test_sizes for regime in ('expected_degree','fixed_p')]
        cells += [('E6',n,family,'matched_degree') for family in config.families]
        for experiment,size,family,regime in cells:
            for index in range(ood_graphs):
                for attempt in range(100):
                    seed=stream_seed(config.data_seed,'prepared_ood',[split,experiment,size,family,regime,index,attempt])
                    if experiment=='E6':
                        a,params=matched_graph(size,family,seed,degree,config.degree_tolerance)
                    else:
                        a,params=generate_graph(size,family,seed,degree,
                            probability=probability if regime=='fixed_p' else None)
                    content=digest(dict(n=size,edges=edges_of(a)))
                    if content not in seen:
                        break
                else:
                    raise ValueError('Unable to isolate OOD graph contents')
                params.update(regime=regime,benchmark_scope=[experiment],prepared_protocol='er_controlled_v1')
                r=make_record(a,split,family,seed,params,config.exact_limit,config.reference_timeout,
                              reference_solver=config.reference_solver,reference_cache=config.reference_cache)
                seen.add(content)
                records.append(r)
            print(f'Prepared {split} {experiment}: {family} N={size} {regime}',flush=True)
    validate_manifest(records)
    source_path=root/'source_and_ood_manifest.json'
    write_json(source_path,dict(schema_version=1,origin='official_ER_with_prepared_OOD',graphs=records,
                               manifest_hash=digest(records)))
    target_config=replace(config,train_graphs=target_train,validation_graphs=target_validation,
                          test_graphs=target_test,transfer_manifest=None)
    targets=[]
    for task in config.transfer_targets:
        if engine:
            from .parallel_preparation import parallel_targets
            targets.extend(parallel_targets(target_config,task,records+targets,engine))
        else:
            targets.extend(target_data(target_config,task,records+targets,progress=True))
        print(f'Prepared target {task}',flush=True)
    validate_manifest(targets)
    if any(r['content_hash'] in seen for r in targets):
        raise ValueError('Target/source content leakage')
    target_path=root/'target_manifest.json'
    write_json(target_path,dict(schema_version=1,graphs=targets,origin='independent_generated_target_data'))
    config=replace(config,manifest=str(source_path),transfer_manifest=str(target_path),dataset_sources={})
    config_path=root/'all_benchmarks.json'
    coverage={e:len(list(evaluation_cases(e,config,records,42))) for e in ('E1','E5','E6')}
    if not all(coverage.values()):
        raise ValueError('Prepared suite has empty mandatory evaluation cells')
    dynamic={}
    for seed in config.seeds:
        if engine:
            from .experiments import evaluation_records
            for stage in ('E3','E10'):
                payloads=(dict(kind=stage,config=config.to_dict(),record=r,seed=seed)
                          for r in evaluation_records(config,records,stage))
                dynamic[f'{stage}/{seed}']=sum(result['count'] for result in engine.map(stage,payloads))
            continue
        print(f'Checking E3 reference cells for seed {seed}',flush=True)
        count=0
        for case in evaluation_cases('E3',config,records,seed):
            count+=1
            if count%16==0:
                print(f'E3 reference cells ready: {count}',flush=True)
        dynamic[f'E3/{seed}']=count
        print(f'Checking E10 conditional references for seed {seed}',flush=True)
        count=0
        for case in context_cases(config,records,seed):
            if case['conditional_reference_info'] is None:
                raise ValueError('Missing conditional reference after preparation')
            count+=1
            print(f'E10 conditional references ready: {count}',flush=True)
        dynamic[f'E10/{seed}']=count
    report=dict(source_counts=dict(Counter(r['split'] for r in source_records if len(r['generator_params']['benchmark_scope'])>1)),
                evaluation_instances=coverage,target_counts=dict(Counter(f"{r['task']}/{r['split']}" for r in targets)),
                proven_generated_references=sum(bool(r['proven_optimal']) for r in records+targets),
                unproven_references=sum(not r['proven_optimal'] for r in records+targets),
                source_size=n,source_expected_degree=degree,source_probability=probability,
                source_policy='Disjoint held-out splits sampled from official ER training file; '
                              'induced subgraphs, when requested, are re-solved. Official test remains unused.',
                requirements='Supplied references and time-bounded references are not automatically optimal.',
                dynamic_reference_cells=dynamic,model_training_executed=False)
    write_json(config_path,config.to_dict())
    write_json(root/'preparation_report.json',report)
    return config,report
