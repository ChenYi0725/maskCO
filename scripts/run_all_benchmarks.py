"""Run every method against every benchmark and preserve every attempt.

python -m scripts.run_all_benchmarks --dry-run
python -m scripts.run_all_benchmarks
python -m scripts.run_all_benchmarks --resume results/batches/<batch>
"""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
# Also support: python scripts/run_all_benchmarks.py (without requiring PYTHONPATH).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.config import BenchmarkConfig, EXPERIMENTS, METHODS
from benchmarks.common import (read_json, write_json, append_jsonl, digest, now, file_hash)
from benchmarks.runner import Runner, plan, failure_status
from benchmarks.reporting import summarize
from benchmarks.archive import export_attempt, write_conclusions
from benchmarks.figures import require_plotting, render_figures


class Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, text):
        self.terminal.write(text)
        if not self.logfile.closed:
            self.logfile.write(text)
            self.logfile.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        if not self.logfile.closed:
            self.logfile.flush()

    def close(self):
        # Logging libraries may retain this proxy until interpreter shutdown.
        # The context owns the file; never close the user's terminal here.
        self.flush()

    def isatty(self):
        return self.terminal.isatty()

    @property
    def encoding(self):
        return getattr(self.terminal, 'encoding', 'utf-8')


def _comparison_config(config):
    return {key: value for key, value in config.to_dict().items()
            if key not in ('output', 'resume', 'skip_completed', 'fail_fast', 'full_training', 'checkpoint_every_epochs')}


def build_config(args):
    if args.resume:
        root = Path(args.resume).resolve()
        options = read_json(root / 'batch_config.json')
    else:
        options = read_json(args.config or ROOT / 'configs/benchmarks/smoke.json')
        token = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        root = Path(args.output).resolve() / f'{token}-{options.get("profile", "smoke")}'
        # The batch entry point deliberately expands a single-method base config.
        methods=METHODS.copy()
        if 'M0_matched' in options.get('strategies',[]):
            methods.append('M0_matched')
        if not options.get('method_curriculum'):
            options.update(strategies=methods, experiments=EXPERIMENTS.copy(), curriculum=[False, True])
    if args.config and args.resume:
        options = read_json(args.config)
    for argument, field in (('strategy', 'strategies'), ('experiment', 'experiments'), ('seed', 'seeds')):
        if getattr(args, argument) is not None:
            options[field] = getattr(args, argument)
    if args.curriculum:
        options['curriculum'] = {'off': [False], 'on': [True], 'both': [False, True]}[args.curriculum]
        options['method_curriculum'] = {}
    if args.strategy is not None and options.get('method_curriculum'):
        options['method_curriculum'] = {s: v for s, v in options['method_curriculum'].items()
                                        if s in options['strategies']}
    if args.backend:
        options['backend'] = args.backend
    if getattr(args, 'save_every_epochs', None) is not None:
        options['checkpoint_every_epochs'] = args.save_every_epochs
    options.update(output=str(root), resume=True, skip_completed=not args.rerun_completed,
                   fail_fast=args.fail_fast)
    if args.allow_full_training:
        options['full_training'] = True
    config = BenchmarkConfig(**options)
    if not config.methods():
        raise ValueError('No valid method groups: M0 is only available with curriculum off.')
    if args.resume:
        saved = BenchmarkConfig(**read_json(root / 'batch_config.json'))
        if digest(_comparison_config(saved)) != digest(_comparison_config(config)):
            raise ValueError('Resume configuration changed. Create a new batch instead of mixing experimental controls.')
    return config


def _snapshot_sources(root):
    directory = root / 'source_snapshot'
    for folder in ('benchmarks', 'masking', 'training', 'models', 'modules', 'data', 'helpers', 'scripts', 'common'):
        for source in sorted((ROOT / folder).rglob('*.py')):
            target = directory / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for name in ('MaskCO_masking_codex_handoff.md', 'MaskCO_benchmark_codex_handoff.md',
                 'requirements-masking-test.txt', 'requirements-benchmark-batch.txt'):
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, directory / name)


def _snapshot_valid(root, entry):
    if entry.get('status') != 'completed' or entry.get('export_status') != 'exported' or not entry.get('snapshot'):
        return False
    snapshot = root / entry['snapshot']
    path = snapshot / 'snapshot_manifest.json'
    if not path.exists():
        return False
    manifest = read_json(path)
    if manifest.get('status') != 'exported' or not manifest.get('files'):
        return False
    return all((snapshot / name).is_file() and file_hash(snapshot / name) == sha
               for name, sha in manifest['files'].items())


def run_batch(config, formats=('png', 'svg', 'pdf'), resume=False):
    if config.profile == 'full' and not config.full_training:
        raise ValueError('Full batch requires --allow-full-training. Use --dry-run first.')
    # Fail before training if figure export dependencies are missing.
    require_plotting()
    root = Path(config.output)
    root.mkdir(parents=True, exist_ok=resume)
    runner = Runner(config)
    from importlib.metadata import version
    plotting_version = version('matplotlib')
    state_path = root / 'batch_state.json'
    previous = read_json(state_path) if resume and state_path.exists() else None
    if resume and (root / 'batch_environment.json').exists():
        saved_environment = read_json(root / 'batch_environment.json')
        if (saved_environment['code_hash'] != runner.env['code_hash'] or
            saved_environment.get('batch_entrypoint_sha256') != file_hash(__file__) or
            saved_environment['packages'] != runner.env['packages'] or saved_environment['devices'] != runner.env['devices'] or
            saved_environment.get('matplotlib_version') != plotting_version):
            raise ValueError('Source code or runtime changed since this batch. Start a new batch to preserve reproducibility.')
    write_json(root / 'batch_config.json', config.to_dict())
    write_json(root / 'batch_plan.json', plan(config))
    write_json(root / 'batch_environment.json', dict(runner.env, batch_entrypoint_sha256=file_hash(__file__),
                                                   matplotlib_version=plotting_version))
    if not resume:
        _snapshot_sources(root)
    cases = [(experiment, strategy, curriculum, seed) for strategy, curriculum, seed in config.methods()
             for experiment in config.experiments]
    state = previous or dict(started=now(), attempts=0, latest={}, status='running')
    state.update(status='running', resumed_at=now() if resume else None, planned_cases=len(cases))
    write_json(state_path, state)
    with (root / 'console.log').open('a', encoding='utf-8') as logfile:
        with redirect_stdout(Tee(sys.stdout, logfile)), redirect_stderr(Tee(sys.stderr, logfile)):
            print(f'Batch output: {root}', flush=True)
            try:
                runner.prepare()
            except Exception as exc:
                state.update(status='preparation_failed', finished=now(), failure_reason=str(exc))
                write_json(state_path, state)
                write_json(root / 'preparation_failure.json', dict(status=failure_status(exc), reason=str(exc),
                    planned_cases=[dict(experiment=e, strategy=s, curriculum=c, seed=seed, status='not_started')
                                   for e, s, c, seed in cases]))
                print(f'Preparation failed: {exc}', flush=True)
                return 1
            stop = False
            for index, (experiment, strategy, curriculum, seed) in enumerate(cases, 1):
                key = f'{strategy}:{curriculum}:{seed}:{experiment}'
                print(f'[{index}/{len(cases)}] {strategy} M18={curriculum} seed={seed} {experiment}', flush=True)
                if config.skip_completed and _snapshot_valid(root, state['latest'].get(key, {})):
                    print('  already exported; verified snapshot retained', flush=True)
                    continue
                entry = dict(experiment_id=experiment, strategy_id=strategy, curriculum=curriculum,
                             training_seed=seed, started=now())
                job = None
                try:
                    job = runner.execute(experiment, strategy, curriculum, seed)
                    entry.update(job_id=job['job_id'], status=job['status'], failure_reason=job.get('failure_reason'))
                except Exception as exc:
                    entry.update(status=failure_status(exc), failure_reason=str(exc), traceback=traceback.format_exc())
                    # fail-fast still writes a durable job before it raises.
                    candidates = [read_json(p) for p in (root / 'jobs').glob('*/job.json')]
                    matching = [r for r in candidates if r['experiment_id'] == experiment and r['strategy_id'] == strategy
                                and r['curriculum'] == curriculum and r['training_seed'] == seed]
                    if matching:
                        job = max(matching, key=lambda r: r.get('finished') or r.get('started') or '')
                    stop = config.fail_fast
                try:
                    if job is not None:
                        snapshot = export_attempt(root, job, formats, config.bootstrap_samples)
                        entry.update(snapshot=str(snapshot.relative_to(root)), export_status='exported')
                    else:
                        entry.update(export_status='no_job_artifacts', snapshot=None)
                except Exception as exc:
                    entry.update(export_status='failed', export_failure_reason=str(exc),
                                 export_traceback=traceback.format_exc())
                    stop = stop or config.fail_fast
                entry['finished'] = now()
                append_jsonl(root / 'batch_results.jsonl', entry)
                state['attempts'] += 1
                state['latest'][key] = entry
                write_json(state_path, state)
                print(f'  status={entry["status"]}; export={entry["export_status"]}; snapshot={entry.get("snapshot")}', flush=True)
                if stop:
                    break
            try:
                summary = summarize(root, config.bootstrap_samples)
                write_conclusions(root, summary)
                render_figures(root, formats)
            except Exception as exc:
                state.update(aggregate_export_failure=str(exc), aggregate_traceback=traceback.format_exc())
            bad = [r for r in state['latest'].values() if r['status'] != 'completed' or r['export_status'] != 'exported']
            state.update(status='partial' if bad or len(state['latest']) < len(cases) or state.get('aggregate_export_failure') else 'completed',
                         finished=now())
            write_json(state_path, state)
            print(f'Batch {state["status"]}: {len(state["latest"])}/{len(cases)} combinations recorded.', flush=True)
    # Partial is visible, while unsupported subcases do not prevent the rest of the matrix.
    hard_failures = [r for r in state['latest'].values() if r['status'] in ('failed', 'oom', 'missing_checkpoint', 'missing_reference')
                     or r['export_status'] != 'exported']
    return 1 if hard_failures or state.get('aggregate_export_failure') else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', help='Base BenchmarkConfig JSON; fresh batches default to smoke.json')
    parser.add_argument('--output', default='results/batches', help='Parent directory; every invocation gets a new timestamped batch')
    parser.add_argument('--resume', metavar='BATCH_DIRECTORY', help='Resume an existing batch with identical source/config')
    parser.add_argument('--strategy', nargs='+', choices=METHODS + ['M0_matched'])
    parser.add_argument('--experiment', nargs='+', choices=EXPERIMENTS)
    parser.add_argument('--seed', nargs='+', type=int)
    parser.add_argument('--save-every-epochs', type=float,
                        help='Save source/target progress every N effective epochs; keep validation/final saves')
    parser.add_argument('--curriculum', choices=['off', 'on', 'both'])
    parser.add_argument('--backend', choices=['real', 'mock'])
    parser.add_argument('--plot-formats', nargs='+', choices=['png', 'svg', 'pdf'], default=['png', 'svg', 'pdf'])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--plan-file', help='Optionally save the dry-run plan JSON')
    parser.add_argument('--allow-full-training', action='store_true')
    parser.add_argument('--rerun-completed', action='store_true', help='Rerun evaluations but keep every previous snapshot')
    parser.add_argument('--fail-fast', action='store_true')
    args = parser.parse_args(argv)
    config = build_config(args)
    if args.dry_run:
        payload = plan(config)
        payload['batch_directory'] = config.output
        if args.plan_file:
            write_json(args.plan_file, payload)
        print(json.dumps(payload, indent=2))
        return 0
    return run_batch(config, formats=tuple(args.plot_formats), resume=bool(args.resume))


if __name__ == '__main__':
    raise SystemExit(main())
