"""Save auditable standalone experiment figures using the noninteractive Agg backend."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .common import read_jsonl, write_json, read_json


def require_plotting():
    import os
    import tempfile
    # Keep automatic font caches out of the user's protected home directory.
    if not os.environ.get('MPLCONFIGDIR'):
        os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp(prefix='maskco-matplotlib-')
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError('Install plotting dependencies first: python -m pip install -r requirements-benchmark-batch.txt') from exc
    matplotlib.use('Agg')


def method_label(row):
    return f'{row["strategy_id"]}' + ('+M18' if row['curriculum'] else '')


def render_figures(root, formats=('png', 'svg', 'pdf')):
    """No missing metric is converted to zero. Each plot has its underlying CSV/JSON."""
    require_plotting()
    import matplotlib.pyplot as plt
    root = Path(root)
    directory = root / 'figures'
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [read_json(p) for p in sorted((root / 'jobs').glob('*/job.json'))]
    rows = [r for p in sorted((root / 'jobs').glob('*/instance_results.jsonl')) for r in read_jsonl(p)]
    files = []

    def save(figure, name):
        labels = sorted({f'{j.get("profile", "unknown")}/{j.get("backend", "unknown")}' for j in jobs})
        experiments = sorted({j['experiment_id'] for j in jobs if j['experiment_id'] != 'TRAIN'})
        figure.suptitle(', '.join(labels) + ' | ' + ', '.join(experiments), fontsize=9, color='#555555')
        figure.tight_layout()
        for extension in formats:
            path = directory / f'{name}.{extension}'
            figure.savefig(path, dpi=150, bbox_inches='tight')
            files.append(str(path.relative_to(root)))
        plt.close(figure)

    statuses = Counter(j['status'] for j in jobs)
    fig, ax = plt.subplots(figsize=(8, 4))
    if statuses:
        ax.bar(list(statuses), list(statuses.values()), color='#386fa4')
        ax.set_ylabel('Job count')
    else:
        ax.text(.5, .5, 'No jobs were executed', ha='center', transform=ax.transAxes)
    ax.set_title('Execution status (including unsupported and failed jobs)')
    save(fig, 'status')

    tasks = sorted({r['task'] for r in rows})
    for task in tasks:
        valid = [r for r in rows if r['task'] == task and r.get('feasible') and r.get('gap') is not None]
        fig, ax = plt.subplots(figsize=(9, 4))
        if valid:
            groups = defaultdict(list)
            for row in valid:
                groups[method_label(row)].append(row['gap'])
            for label, values in sorted(groups.items()):
                # Distribution visualization only; conditions/budgets are separated in conclusions.csv.
                ax.hist(values, bins=min(20, max(3, len(values))), histtype='step', label=f'{label} (n={len(values)})')
            ax.legend(fontsize=8)
            ax.set_xlabel('Per-instance gap (%)')
            ax.set_ylabel('Observation count')
        else:
            ax.text(.5, .5, 'No valid gap values; see failure reasons and raw results',
                    ha='center', wrap=True, transform=ax.transAxes)
        ax.set_title(f'{task}: gap distribution; descriptive only, see controlled-condition tables')
        save(fig, f'gap-{task}')

    if not tasks:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.axis('off')
        reasons = '\n'.join(f'{j["experiment_id"]}: {j["status"]}: {j.get("failure_reason") or ""}' for j in jobs)
        ax.text(.02, .95, 'No numerical result available\n' + reasons[:1500], va='top', wrap=True,
                fontsize=9, transform=ax.transAxes)
        save(fig, 'no-results')

    by_id = {r.get('result_id'): r for r in rows}
    traces = defaultdict(list)
    for path in sorted((root / 'jobs').glob('*/trace.jsonl')):
        for event in read_jsonl(path):
            if event.get('feasible') and event.get('objective') is not None:
                traces[event['result_id']].append(event)
    for task in tasks:
        subset = [(key, events) for key, events in sorted(traces.items()) if by_id.get(key, {}).get('task') == task]
        if not subset:
            continue
        fig, ax = plt.subplots(figsize=(9, 4))
        for identity, events in subset[:40]:
            events = sorted(events, key=lambda r: r['nfe'])
            row = by_id[identity]
            ax.step([r['nfe'] for r in events], [r['objective'] for r in events], where='post', alpha=.4,
                    label=f'{method_label(row)} {row["graph_id"][:6]}')
        ax.set_xlabel('Actual model forwards (encoder + decoder + probe)')
        ax.set_ylabel('Feasible incumbent objective')
        ax.set_title(f'{task}: first {min(40, len(subset))} saved traces; all raw traces retained')
        if len(subset) <= 8:
            ax.legend(fontsize=7)
        save(fig, f'anytime-{task}')

    for kind, glob, field, title in (
        ('source-validation', 'training/*/train_metrics.jsonl', 'validation_gap', 'Source validation gap'),
        ('target-validation', 'transfer/*/transfer_train_metrics.jsonl', 'validation_gap', 'Target validation gap'),
    ):
        paths = sorted(root.glob(glob))
        if not paths:
            continue
        fig, ax = plt.subplots(figsize=(9, 4))
        observed = False
        for path in paths:
            metrics = [r for r in read_jsonl(path) if r.get(field) is not None]
            if metrics:
                observed = True
                ax.plot([r['step'] for r in metrics], [r[field] for r in metrics], marker='.', label=path.parent.name[:10])
        if observed:
            ax.legend(fontsize=7)
        else:
            ax.text(.5, .5, 'No validation observations available', ha='center', transform=ax.transAxes)
        ax.set_xlabel('Gradient updates')
        ax.set_ylabel('Validation gap (%)')
        ax.set_title(title + ' (test not used)')
        save(fig, kind)
    write_json(root / 'figures_manifest.json', dict(formats=list(formats), files=files,
               note='Descriptive smoke/mock figures are not evidence of model quality; conditions and coverage are in the numeric tables.'))
    return files
