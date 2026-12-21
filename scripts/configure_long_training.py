"""Bind a declared long-training budget to prepared manifests without relabeling data."""
import argparse
from collections import Counter
from pathlib import Path
from benchmarks.common import read_json,write_json,file_hash,digest
from benchmarks.config import BenchmarkConfig,EXPERIMENTS,METHODS
from benchmarks.experiments import evaluation_cases


def configure(base_path, output_path, overrides_path):
    base_path,output_path=Path(base_path).resolve(),Path(output_path).resolve()
    if base_path==output_path:
        raise ValueError('Long-training output must be separate from the prepared base config')
    base=read_json(base_path)
    options={**base,**read_json(overrides_path)}
    config=BenchmarkConfig(**options)
    if config.checkpoint or config.checkpoint_run_id:
        raise ValueError('Long training starts fresh; remove external checkpoint fields from base config')
    if set(config.experiments)!=set(EXPERIMENTS) or not set(METHODS)<=set(config.strategies):
        raise ValueError('Long preset must include all primary strategies and E1--E11')
    if not config.manifest or not config.transfer_manifest:
        raise ValueError('Prepare the complete source/OOD/target manifests first')
    from benchmarks.parallel_preparation import check_prepared_manifest
    check_prepared_manifest(config.manifest)
    check_prepared_manifest(config.transfer_manifest)
    records=read_json(config.manifest)['graphs']
    targets=read_json(config.transfer_manifest)['graphs']
    coverage={e:len(list(evaluation_cases(e,config,records,42))) for e in ('E1','E5','E6')}
    if not all(coverage.values()):
        raise ValueError('Missing mandatory held-out evaluation graphs')
    train=[r for r in records if r['split']=='train']
    if not train or not any(r['split']=='validation' for r in records):
        raise ValueError('Missing source train/validation cohort')
    target_counts=Counter(f"{r['task']}/{r['split']}" for r in targets)
    for task in config.transfer_targets:
        for split in ('train','validation',config.evaluation_split):
            if target_counts[f'{task}/{split}']==0:
                raise ValueError(f'Missing target cohort: {task}/{split}')
    from benchmarks.runner import plan
    protocol_plan=plan(config)
    messages=[]
    if len(train)<10000:
        messages.append(f'Only {len(train)} source train graphs: long training does not increase independent data.')
    for task in config.transfer_targets:
        if target_counts[f'{task}/train']<1000:
            messages.append(f'Only {target_counts[f"{task}/train"]} {task} train graphs; consider preparing 1000.')
    source_sizes=sorted({r['N'] for r in train})
    report=dict(base_config=str(base_path),base_sha256=file_hash(base_path),
        config_hash=digest(config.to_dict()),source_manifest_sha256=file_hash(config.manifest),
        target_manifest_sha256=file_hash(config.transfer_manifest),source_train_graphs=len(train),
        source_sizes=source_sizes,source_effective_epochs=config.train_steps*config.batch_size/len(train),
        target_counts=dict(target_counts),target_effective_epochs={task:config.transfer_steps*config.batch_size/target_counts[f'{task}/train'] for task in config.transfer_targets},
        evaluation_coverage=coverage,notes=messages,
        model_training_executed=False,plan=protocol_plan,
        interpretation='Prespecified long-training budget, not a convergence guarantee or original-paper replication. '
                       'Dataset sizes and node counts are inherited from the prepared manifests.')
    write_json(output_path,config.to_dict())
    write_json(output_path.with_suffix('.report.json'),report)
    print(f'Long config: {output_path}',flush=True)
    print(f'Source train: {len(train)}; N={source_sizes}; epochs={report["source_effective_epochs"]:.2f}',flush=True)
    print(f'Jobs: {protocol_plan["evaluation_jobs"]}; update upper bound: {protocol_plan["gradient_updates_upper_bound"]:,}',flush=True)
    for message in messages:
        print(f'Data note: {message}',flush=True)
    return config,report


def main(argv=None):
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-config',type=Path,default=Path('datasets/all-benchmarks/all_benchmarks.json'))
    p.add_argument('--output',type=Path,default=Path('configs/benchmarks/server_long.json'))
    p.add_argument('--overrides',type=Path,default=root/'configs/benchmarks/server_long_overrides.json')
    args=p.parse_args(argv)
    configure(args.base_config,args.output,args.overrides)


if __name__=='__main__':
    main()
