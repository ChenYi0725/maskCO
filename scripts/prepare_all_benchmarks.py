"""Prepare real ER source data and every E1--E11 / target-task dependency."""
import argparse
from pathlib import Path
from benchmarks.config import BenchmarkConfig, EXPERIMENTS, METHODS
from benchmarks.preparation import prepare_suite
from scripts.prepare_rb_experiment import import_selected


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('datasets/all-benchmarks'))
    p.add_argument('--source-nodes',type=int,default=128,help='Induced ER size; 0 retains official graph sizes')
    p.add_argument('--train-graphs',type=int,default=256)
    p.add_argument('--validation-graphs',type=int,default=32)
    p.add_argument('--test-graphs',type=int,default=32)
    p.add_argument('--confirmation-graphs',type=int,default=32)
    p.add_argument('--ood-graphs',type=int,default=4)
    p.add_argument('--target-train-graphs',type=int,default=32)
    p.add_argument('--target-validation-graphs',type=int,default=8)
    p.add_argument('--target-test-graphs',type=int,default=8)
    p.add_argument('--test-sizes',type=int,nargs='+')
    p.add_argument('--reference-timeout',type=float,default=30.)
    p.add_argument('--reference-cache',type=Path,help='Reuse an existing compatible reference cache across preparation directories')
    p.add_argument('--require-optimal',action='store_true')
    p.add_argument('--train-steps',type=int,default=1000)
    p.add_argument('--transfer-steps',type=int,default=100)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--training-seeds',type=int,nargs='+',default=[42],help='Seeds whose E3/E10 reference cells are prepared')
    p.add_argument('--workers',type=int,default=4,help='Spawn processes for independent graph jobs; may change on resume')
    p.add_argument('--solver-threads',type=int,default=1,help='CPU threads per worker; workers x threads should fit CPU cores')
    p.add_argument('--verify-inputs',action='store_true',help='Rehash original NPZs on resume instead of fast size/mtime checks')
    args=p.parse_args(argv)
    if args.workers<1 or args.solver_threads<1:
        p.error('workers and solver-threads must be positive')
    if (args.source_nodes<0 or 0<args.source_nodes<8 or any(v<1 for v in [args.train_graphs,args.validation_graphs,args.test_graphs,
                args.confirmation_graphs,args.ood_graphs,args.target_train_graphs,args.target_validation_graphs,args.target_test_graphs])):
        p.error('Source nodes must be 0 or >=8; all preparation counts must be positive')
    root=args.data_dir.expanduser().resolve()
    output=args.output.resolve()
    solver=dict(backend='scipy_highs',require_optimal=args.require_optimal)
    cache=str(args.reference_cache.expanduser().resolve() if args.reference_cache else output/'reference-cache')
    cfg=BenchmarkConfig(profile='screening',backend='real',experiments=EXPERIMENTS.copy(),
        strategies=METHODS.copy(),curriculum=[False,True],source_family='er',seeds=args.training_seeds,
        train_graphs=args.train_graphs,validation_graphs=args.validation_graphs,
        test_graphs=args.test_graphs,confirmation_graphs=args.confirmation_graphs,data_seed=args.seed,
        train_steps=args.train_steps,transfer_steps=args.transfer_steps,batch_size=4,
        validation_every=100,target_validation_every=20,checkpoint_every_epochs=.1,
        checkpoint_retention='latest',checkpoint_selection='last',
        model=dict(num_layers=[2,2],embed_dim=64,num_heads=4,dtype='float32'),
        reference_solver=solver,reference_timeout=args.reference_timeout,reference_cache=cache,
        nfe_budgets=[2,4,8],families=['er','ba','ws','regular','sbm'],
        output='results/all-benchmarks')
    counts=dict(train=args.train_graphs,validation=args.validation_graphs,
                test=args.test_graphs,confirmation=args.confirmation_graphs)
    from benchmarks.parallel_preparation import PreparationEngine,preparation_identity,stage_source
    from common.file_lock import file_lock
    graph_path=root/'er_700_800_train_repaired.npz'
    label_path=root/'er_700_800_train_repaired_labels.npz'
    # Includes fingerprint creation: two CLI instances cannot race during bootstrap.
    with file_lock(output/'preparation-state'/'bootstrap.lock',blocking=False):
        identity=preparation_identity(args,graph_path,label_path)
        with PreparationEngine(output,identity,args.workers,args.solver_threads) as engine:
            records=stage_source(args,engine,graph_path,label_path,cfg,counts)
            import numpy as np
            from dataclasses import replace
            n=int(np.median([r['N'] for r in records if r['split']=='train']))
            cfg=replace(cfg,test_sizes=args.test_sizes or [n,2*n])
            _,report=prepare_suite(cfg,records,output,ood_graphs=args.ood_graphs,
                target_train=args.target_train_graphs,target_validation=args.target_validation_graphs,target_test=args.target_test_graphs,engine=engine)
            engine.finish()
    print(f"Ready: {output/'all_benchmarks.json'}\nCoverage: {report['evaluation_instances']}",flush=True)
    print('No model training was started. Keep this directory for references, manifests, and resume.',flush=True)


if __name__=='__main__':
    main()
