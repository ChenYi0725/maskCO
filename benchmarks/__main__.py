"""python -m benchmarks --help"""
import argparse
import json
from pathlib import Path
from .config import BenchmarkConfig,EXPERIMENTS
from .runner import Runner,plan
from .common import read_json,write_json
from .reporting import summarize


def main(argv=None):
    p=argparse.ArgumentParser(description='MaskCO benchmark framework (defaults to bounded real CPU smoke)')
    p.add_argument('--config',help='BenchmarkConfig JSON file')
    p.add_argument('--stage',choices=['run','prepare','train','evaluate','transfer','summarize'],default='run')
    p.add_argument('--experiment',nargs='+',choices=EXPERIMENTS)
    p.add_argument('--strategy',nargs='+')
    p.add_argument('--seed',type=int,nargs='+')
    p.add_argument('--profile',choices=['smoke','screening','full'])
    p.add_argument('--backend',choices=['real','mock'])
    p.add_argument('--checkpoint')
    p.add_argument('--run-id',dest='checkpoint_run_id')
    p.add_argument('--manifest')
    p.add_argument('--save-every-epochs', type=float, dest='checkpoint_every_epochs',
                   help='Save training progress every N effective epochs (validation/final also save)')
    p.add_argument('--output')
    p.add_argument('--curriculum',choices=['off','on','both'])
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--allow-full-training',action='store_true',help='Explicit opt-in for full profile execution')
    p.add_argument('--resume',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--skip-completed',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--fail-fast',action=argparse.BooleanOptionalAction,default=None)
    args=p.parse_args(argv)
    options=read_json(args.config) if args.config else {}
    for name in ('profile','backend','checkpoint','checkpoint_run_id','manifest','output','resume','skip_completed','fail_fast','checkpoint_every_epochs'):
        if getattr(args,name) is not None:
            options[name]=getattr(args,name)
    for name,field in [('experiment','experiments'),('strategy','strategies'),('seed','seeds')]:
        if getattr(args,name) is not None:
            options[field]=getattr(args,name)
    if args.curriculum:
        options['curriculum']={'off':[False],'on':[True],'both':[False,True]}[args.curriculum]
    if args.allow_full_training:
        options['full_training']=True
    c=BenchmarkConfig(**options)
    if args.dry_run:
        print(json.dumps(plan(c),indent=2))
        return 0
    if args.stage=='summarize':
        result=summarize(c.output,c.bootstrap_samples)
        print(json.dumps({k:v for k,v in result.items() if k!='summary'},indent=2))
        return 0
    if c.profile=='full' and not c.full_training:
        p.error('Full execution requires --allow-full-training; use --dry-run to inspect first')
    runner=Runner(c,allow_training=args.stage not in ('evaluate','transfer'))
    if args.stage=='run':
        result=runner.run()
    else:
        runner.prepare()
        if args.stage=='prepare':
            print(f'Dataset manifest: {Path(c.output)/"dataset_manifest.json"}')
            return 0
        if args.stage=='train':
            result=runner.train_cohorts()
        else:
            experiments=['E7'] if args.stage=='transfer' else c.experiments
            result=[runner.execute(e,s,m,seed) for e in experiments for s,m,seed in c.methods()]
        summarize(c.output,c.bootstrap_samples)
    print(json.dumps([dict(experiment=r.get('experiment_id','TRAIN'),status=r.get('status','completed'),
                           reason=r.get('failure_reason'),run_id=r.get('run_id')) for r in result],indent=2))
    return 1 if any(r.get('status') in ('failed','oom','missing_checkpoint','missing_reference') for r in result) else 0


if __name__=='__main__':
    raise SystemExit(main())
