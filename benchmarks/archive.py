"""Immutable per-attempt snapshots, numeric conclusions and figure exports."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import shutil
from .common import read_json, read_jsonl, write_json, file_hash
from .reporting import summarize, csv_file
from .figures import render_figures


def write_conclusions(root, summary, primary_job=None):
    root = Path(root)
    groups = summary['summary']
    payload = dict(primary_job=primary_job, jobs_by_status=summary['jobs_by_status'],
                   unsupported_subcases=summary.get('unsupported_subcases', []), conditions=groups,
                   interpretation='Conditional numerical summaries, not a cross-benchmark winner ranking. Missing results are NA; smoke/mock results do not establish quality gains.')
    write_json(root / 'conclusions.json', payload)
    csv_file(root / 'conclusions.csv', groups)
    lines = ['# Numerical conclusions', '', payload['interpretation'], '',
             f'Job status counts: {summary["jobs_by_status"]}.', '']
    if primary_job:
        lines += [f'Primary job: {primary_job["experiment_id"]}, {primary_job["strategy_id"]}, '
                  f'M18={primary_job["curriculum"]}, seed={primary_job["training_seed"]}, '
                  f'status={primary_job["status"]}, backend={primary_job.get("backend", "unknown")}, '
                  f'profile={primary_job.get("profile", "unknown")}.',
                  f'Reason: {primary_job.get("failure_reason") or "none"}.', '']
    lines += ['| Experiment | Method | M18 | Task | Condition | Feasible coverage | Mean gap (%) | Median | Std | Paired M0 N | Difference / 95% CI |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
    def number(value):
        return 'NA' if value is None else f'{value:.6g}'
    for row in groups:
        paired = row['paired_vs_M0']
        difference = number(paired['mean_difference'])
        if paired['ci95'] is not None:
            difference += f' / [{number(paired["ci95"][0])}, {number(paired["ci95"][1])}]'
        condition = str(row['condition']).replace('|', '\\|')
        lines.append(f'| {row["experiment_id"]} | {row["strategy_id"]} | {row["curriculum"]} | {row["task"]} | '
                     f'{condition} | {row["successful"]}/{row["attempted"]} | {number(row["conditional_mean_gap"])} | '
                     f'{number(row["median_gap"])} | {number(row["std_gap"])} | {paired["common_count"]} | {difference} |')
    if not groups:
        lines += ['', 'No valid numerical observations were produced. Failure/unsupported reasons are retained; no zero-valued results were fabricated.']
    for row in payload['unsupported_subcases']:
        lines += [f'- Unsupported {row.get("task")}: {row.get("reason")}']
    (root / 'conclusions.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return payload


def _copy_metrics(shared_root, snapshot, selected_jobs):
    registry_path = shared_root / 'checkpoints.json'
    entries = read_json(registry_path) if registry_path.exists() else []
    needed = set()
    for job in selected_jobs:
        if job.get('source_checkpoint_hash'):
            needed.add(job['source_checkpoint_hash'])
        for row in read_jsonl(snapshot / 'jobs' / job['job_id'][:12] / 'instance_results.jsonl'):
            if row.get('source_checkpoint_hash'):
                needed.add(row['source_checkpoint_hash'])
            transfer_hash = row.get('transfer', {}).get('checkpoint_sha256')
            if transfer_hash:
                needed.add(transfer_hash)
    references = [entry for entry in entries if entry['sha256'] in needed]
    copied = set()
    for entry in references:
        kind = 'transfer' if entry.get('role') == 'target' else 'training'
        run_id = entry['run_id']
        if (kind, run_id) in copied:
            continue
        copied.add((kind, run_id))
        source = shared_root / kind / run_id
        destination = snapshot / kind / run_id[:12]
        destination.mkdir(parents=True, exist_ok=True)
        for name in ('train_metrics.jsonl', 'transfer_train_metrics.jsonl', 'target.json'):
            if (source / name).exists():
                shutil.copy2(source / name, destination / name)
    write_json(snapshot / 'shared_artifacts.json', dict(shared_root=str(shared_root.resolve()), checkpoints=references,
        dataset_manifest=str((shared_root / 'dataset_manifest.json').resolve()),
        note='Checkpoint binaries and the full dataset are retained once in shared_root; per-attempt raw results and reports are copied here.'))


def export_attempt(shared_root, job, formats=('png', 'svg', 'pdf'), bootstrap_samples=300):
    shared_root = Path(shared_root)
    method = job['strategy_id'] + ('_M18' if job['curriculum'] else '_static')
    parent = shared_root / 'snapshots' / method / job['experiment_id'] / f'seed-{job["training_seed"]}'
    token = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    destination = parent / token
    # Windows scanners may keep a descendant open and deny a directory rename.
    # Commit through a small atomic manifest instead of renaming the entire tree.
    temporary = destination
    temporary.mkdir(parents=True, exist_ok=False)
    marker = temporary / '.incomplete'
    marker.write_text('Export in progress; only status=exported in snapshot_manifest.json is complete.\n', encoding='utf-8')
    write_json(temporary / 'snapshot_manifest.json', dict(primary_job_id=job['job_id'], status='incomplete', files={}))
    # Include a matching M0 baseline for paired statistics, explicitly listed in the manifest.
    selected = [job]
    for path in sorted((shared_root / 'jobs').glob('*/job.json')):
        baseline = read_json(path)
        if (baseline['experiment_id'] == job['experiment_id'] and baseline['strategy_id'] == 'M0'
            and not baseline['curriculum'] and baseline['training_seed'] == job['training_seed']
            and baseline['job_id'] != job['job_id']):
            selected.append(baseline)
    for entry in selected:
        origin = shared_root / 'jobs' / entry['job_id']
        target = temporary / 'jobs' / entry['job_id'][:12]
        if origin.exists():
            shutil.copytree(origin, target)
        else:
            write_json(target / 'job.json', entry)
    if (shared_root / 'run_config.json').exists():
        shutil.copy2(shared_root / 'run_config.json', temporary / 'run_config.json')
    _copy_metrics(shared_root, temporary, selected)
    summary = summarize(temporary, bootstrap_samples)
    write_conclusions(temporary, summary, primary_job=job)
    render_figures(temporary, formats)
    manifest = dict(primary_job_id=job['job_id'], included_job_ids=[r['job_id'] for r in selected],
                    created_at=token, status='exported', files={
                        str(path.relative_to(temporary)): file_hash(path)
                        for path in sorted(temporary.rglob('*')) if path.is_file()
                        and path.name not in ('.incomplete', 'snapshot_manifest.json')})
    marker.unlink()
    write_json(temporary / 'snapshot_manifest.json', manifest)
    return destination
