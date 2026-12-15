"""Derived comparisons keep separate research axes and never select on test."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import write_json,read_jsonl
from .metrics import anytime


def analyze(root,rows,summary):
    root=Path(root)
    result=dict(transfer_gains=[],refinement=[],scale_distribution_degradation=[],pareto=[],validation_candidates=[])
    e7=[r for r in rows if r['experiment_id']=='E7' and r.get('gap') is not None]
    scratch={(r['task'],r['training_seed'],r['graph_id'],r['condition'].get('data_fraction'),r['strategy_id'],r['curriculum']):r for r in e7 if r['condition'].get('policy')=='scratch'}
    for row in e7:
        policy=row['condition'].get('policy')
        if policy in ('scratch','direct_reduction_baseline'):
            continue
        key=(row['task'],row['training_seed'],row['graph_id'],row['condition'].get('data_fraction'),row['strategy_id'],row['curriculum'])
        if key in scratch:
            result['transfer_gains'].append(dict(result_id=row['result_id'],task=row['task'],policy=policy,
                transfer_gain=scratch[key]['gap']-row['gap'],negative_transfer=row['gap']>scratch[key]['gap'],
                backend=row['backend']))
    for row in rows:
        if row['experiment_id'] in ('E3','E9') and row.get('absolute_gain') is not None:
            result['refinement'].append({k:row.get(k) for k in ('result_id','absolute_gain','relative_gain','gap_closure','solution_jaccard_change')})
    for row in summary:
        if row['experiment_id'] not in ('E5','E6') or row['conditional_mean_gap'] is None:
            continue
        condition=row['condition']
        anchors=[r for r in summary if r['experiment_id']==row['experiment_id'] and r['strategy_id']==row['strategy_id']
                 and r['curriculum']==row['curriculum'] and r['comparison_cohort']==row['comparison_cohort']
                 and r['backend']==row['backend'] and r['conditional_mean_gap'] is not None
                 and (r['condition'].get('family')=='er')]
        if row['experiment_id']=='E5':
            anchors=[r for r in anchors if r['condition'].get('regime')==condition.get('regime')]
            minimum=min([r['condition']['N'] for r in anchors],default=None)
            anchors=[r for r in anchors if r['condition']['N']==minimum]
        if anchors and len({tuple(r['gap_types']) for r in anchors+[row]})==1:
            anchor=float(np.mean([r['conditional_mean_gap'] for r in anchors]))
            result['scale_distribution_degradation'].append(dict(condition=condition,strategy=row['strategy_id'],curriculum=row['curriculum'],
                degradation_percentage_points=row['conditional_mean_gap']-anchor,anchor='minimum evaluated N for E5 / ER for E6',
                reference_comparability='same gap type; reference solver quality still requires study-level review'))
    groups=defaultdict(list)
    for r in summary:
        if r['conditional_mean_objective'] is not None and r['mean_runtime_seconds'] is not None:
            groups[(r['experiment_id'],r['condition_id'],r['comparison_cohort'],r['task'],r['backend'])].append(r)
    for key,group in groups.items():
        for r in group:
            direction=-1 if r['task']=='mvc' else 1
            dominated=any(direction*other['conditional_mean_objective']>=direction*r['conditional_mean_objective'] and
                          other['mean_runtime_seconds']<=r['mean_runtime_seconds'] and
                          (other['conditional_mean_objective']!=r['conditional_mean_objective'] or other['mean_runtime_seconds']!=r['mean_runtime_seconds']) for other in group)
            result['pareto'].append(dict(experiment_id=r['experiment_id'],condition_id=r['condition_id'],strategy=r['strategy_id'],
                curriculum=r['curriculum'],pareto_candidate=not dominated,coverage=r['successful']/r['attempted']))
    # Candidate method selection is restricted to validation rows (E2 qualifies).
    validation=[r for r in rows if r['split']=='validation' and r.get('gap') is not None]
    by_method=defaultdict(list)
    for row in validation:
        by_method[(row['strategy_id'],row['curriculum'])].append(row['gap'])
    result['validation_candidates']=[dict(strategy=k[0],curriculum=k[1],mean_validation_gap=float(np.mean(v)),
                                         observations=len(v),confirmation_required=True) for k,v in by_method.items()]
    write_json(root/'analysis.json',result)
    # Curves aligned on a common NFE grid using last feasible incumbent holding.
    aligned=[]
    for p in (root/'jobs').glob('*/trace.jsonl'):
        traces=defaultdict(list)
        for event in read_jsonl(p):
            traces[event['result_id']].append(event)
        for identity,trace in traces.items():
            grid=sorted({0,1,2,4,8,16,32,64})
            for budget,objective in zip(grid,anytime(trace,grid,clock='nfe')):
                aligned.append(dict(result_id=identity,nfe=budget,objective=objective))
    from .reporting import csv_file
    csv_file(root/'anytime_nfe.csv',aligned)
    csv_file(root/'method_benchmark_matrix.csv',[dict(experiment_id=r['experiment_id'],strategy_id=r['strategy_id'],
        curriculum=r['curriculum'],condition=r['condition'],effect=r['paired_vs_M0'],failure_rate=r['failure_rate'],
        coverage=r['successful']/r['attempted'],runtime_seconds=r['mean_runtime_seconds']) for r in summary])
    return result
