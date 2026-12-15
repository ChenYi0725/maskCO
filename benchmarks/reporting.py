"""Failure-aware tables, paired CIs and auditable reports from saved raw results."""
from collections import defaultdict, Counter
from pathlib import Path
import csv
import json
import numpy as np
from .common import write_json, read_json, read_jsonl, digest
from .metrics import paired_bootstrap


def csv_file(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    keys = sorted({key for row in rows for key in row}) or ['status']
    with path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def summarize(root, bootstrap_samples=300):
    root = Path(root)
    jobs = [read_json(p) for p in sorted((root/'jobs').glob('*/job.json'))]
    rows = [r for p in sorted((root/'jobs').glob('*/instance_results.jsonl')) for r in read_jsonl(p)]
    groups = defaultdict(list)
    for row in rows:
        key = (row['experiment_id'],row['strategy_id'],row['curriculum'],row['task'],row['condition_id'],row['backend'],row.get('comparison_cohort'))
        groups[key].append(row)
    summary = []
    for key, group in groups.items():
        successful = [r for r in group if r.get('feasible') and r.get('objective') is not None]
        values = [r['gap'] for r in successful if r.get('gap') is not None]
        objective = [r['objective'] for r in successful]
        item = dict(experiment_id=key[0],strategy_id=key[1],curriculum=key[2],task=key[3],condition_id=key[4],backend=key[5],
                    comparison_cohort=key[6],
                    condition=group[0]['condition'],attempted=len(group),successful=len(successful),
                    training_seed_count=len({r['training_seed'] for r in group}),
                    feasibility_rate=len(successful)/len(group), failure_rate=sum(r['status'] not in ('completed','timeout') for r in group)/len(group),
                    timeout_count=sum(r['status']=='timeout' for r in group),oom_count=sum(r['status']=='oom' for r in group),
                    conditional_mean_objective=float(np.mean(objective)) if objective else None,
                    conditional_mean_gap=float(np.mean(values)) if values else None,
                    median_gap=float(np.median(values)) if values else None,std_gap=float(np.std(values)) if values else None,
                    p90_gap=float(np.percentile(values,90)) if values else None,p95_gap=float(np.percentile(values,95)) if values else None,
                    mean_runtime_seconds=float(np.mean([r['runtime_seconds'] for r in group if r.get('runtime_seconds') is not None])) if any(r.get('runtime_seconds') is not None for r in group) else None,
                    gap_types=sorted({r.get('gap_type','unavailable') for r in group}))
        baseline = [r for r in rows if r['experiment_id']==key[0] and r['strategy_id']=='M0' and not r['curriculum']
                    and r['condition_id']==key[4] and r['task']==key[3] and r['backend']==key[5]
                    and r.get('comparison_cohort')==key[6]
                    and r.get('feasible') and r.get('objective') is not None]
        # Multiple restarts were already summarized at the graph level by the runner.
        left = {(r['training_seed'],r['graph_id']):r['objective'] * (-1 if key[3]=='mvc' else 1) for r in successful}
        right = {(r['training_seed'],r['graph_id']):r['objective'] * (-1 if key[3]=='mvc' else 1) for r in baseline}
        item['paired_vs_M0'] = paired_bootstrap(left,right,bootstrap_samples)
        summary.append(item)
    statuses = Counter(j['status'] for j in jobs)
    unsupported=[dict(job_id=p.parent.name,**r) for p in (root/'jobs').glob('*/unsupported.jsonl') for r in read_jsonl(p)]
    payload = dict(jobs_by_status=dict(statuses),jobs=len(jobs),instances=len(rows),summary=summary,unsupported_subcases=unsupported,
                   interpretation='Smoke/mock results verify infrastructure; no model-quality claims or automatic test-based method selection.')
    write_json(root/'summary.json',payload)
    csv_file(root/'summary.csv',summary)
    csv_file(root/'jobs.csv',jobs)
    csv_file(root/'instance_results.csv',rows)
    train = [r for p in sorted((root/'training').glob('*/train_metrics.jsonl')) for r in read_jsonl(p)]
    csv_file(root/'train_metrics.csv',train)
    target_train=[dict(target_run_id=p.parent.name,**r) for p in sorted((root/'transfer').glob('*/transfer_train_metrics.jsonl')) for r in read_jsonl(p)]
    csv_file(root/'transfer_train_metrics.csv',target_train)
    lines = ['# MaskCO benchmark report','',payload['interpretation'],'',f'Jobs: {len(jobs)}; status: {dict(statuses)}; instance rows: {len(rows)}.','',
             '| Experiment | Method | M18 | Backend | Coverage | Conditional mean gap | Paired common N |',
             '|---|---|---|---|---|---|---|']
    for r in summary:
        value = 'NA' if r['conditional_mean_gap'] is None else f'{r["conditional_mean_gap"]:.4f}'
        lines.append(f'| {r["experiment_id"]} | {r["strategy_id"]} | {r["curriculum"]} | {r["backend"]} | {r["successful"]}/{r["attempted"]} | {value} | {r["paired_vs_M0"]["common_count"]} |')
    lines.extend(['','## Failures and unsupported jobs',''])
    lines.extend(f'- {j["experiment_id"]} {j["job_id"][:12]}: {j["status"]}: {j.get("failure_reason", "")}' for j in jobs if j['status']!='completed')
    lines.extend(f'- Unsupported {r.get("task")}: {r.get("reason")}' for r in unsupported)
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Dependency-free SVG: plot actual graph-level gap observations, not fabricated missing zeros.
    valid = [r for r in summary if r['conditional_mean_gap'] is not None]
    if valid:
        import html
        height = 70 + 22*len(valid)
        maximum = max(1,max(abs(r['conditional_mean_gap']) for r in valid))
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}"><rect width="100%" height="100%" fill="white"/>',
               '<text x="10" y="22">Conditional mean gap (%) — coverage and CIs in summary.csv</text>']
        for i,r in enumerate(valid):
            y = 50+22*i
            label = html.escape(f'{r["experiment_id"]} {r["strategy_id"]} M18={r["curriculum"]} {r["condition_id"][:5]}')
            x = 620+330*r['conditional_mean_gap']/maximum
            svg += [f'<text x="10" y="{y}">{label}</text>',f'<circle cx="{x}" cy="{y-4}" r="4" fill="#2463a1"/>']
        svg += ['</svg>']
        (root/'quality.svg').write_text('\n'.join(svg),encoding='utf-8')
    from .analysis import analyze
    analyze(root,rows,summary)
    return payload
