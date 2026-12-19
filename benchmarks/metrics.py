"""Metrics are computed per instance; failed/infeasible rows never earn quality."""
from itertools import combinations
import numpy as np


def feasible(adjacency, solution, task='mis'):
    a, x = np.asarray(adjacency, bool), np.asarray(solution)
    if x.shape != (len(a),) or not np.isin(x, [0, 1]).all():
        return False
    x = x.astype(bool)
    if task == 'maxcut':
        return True  # Every binary assignment is a valid bipartition.
    if task == 'mis':
        return not bool(a[np.ix_(x, x)].any())
    if task == 'mvc':
        return not bool(a[np.ix_(~x, ~x)].any())
    if task == 'maxclique':
        sub = a[np.ix_(x, x)]
        return bool((sub | np.eye(len(sub), dtype=bool)).all())
    return False


def objective(adjacency, solution, task='mis'):
    """Cut edges for MaxCut; selected vertices for the existing vertex tasks."""
    a, x = np.asarray(adjacency, bool), np.asarray(solution, bool)
    if task == 'maxcut':
        return int(np.count_nonzero(np.triu(a, 1) & (x[:, None] != x[None, :])))
    return int(x.sum())


def gap(objective, reference, maximize=True, proven_optimal=False):
    if objective is None or reference is None:
        return dict(gap=None, absolute_difference=None, gap_type='unavailable')
    difference = reference - objective if maximize else objective - reference
    value = (0. if difference == 0 else None) if reference == 0 else 100 * difference / abs(reference)
    return dict(gap=value, absolute_difference=float(difference),
                gap_type='optimality_gap' if proven_optimal else 'reference_gap')


def jaccard(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = (a | b).sum()
    return float((a ^ b).sum() / union) if union else 0.


def refinement(initial, final, reference):
    gain = final - initial
    return dict(absolute_gain=float(gain), relative_gain=float(gain / abs(initial)) if initial else None,
                gap_closure=float(gain / (reference - initial)) if reference is not None and reference > initial else None)


def time_to_target(trace, target, horizon, maximize=True, field='objective', clock='seconds'):
    for event in trace:
        value = event.get(field)
        if event.get('feasible', True) and value is not None and event[clock] <= horizon and (value >= target if maximize else value <= target):
            return dict(reached=True, censored=False, time=float(event[clock]))
    return dict(reached=False, censored=True, time=float(horizon))


def anytime(trace, grid, clock='seconds'):
    events = sorted([e for e in trace if e.get('feasible', False) and e.get('objective') is not None], key=lambda e: e[clock])
    return [max((e['objective'] for e in events if e[clock] <= t), default=None) for t in grid]


def gap_integral(trace, reference, horizon, missing_penalty=None):
    points = sorted({0., float(horizon), *(float(e['seconds']) for e in trace if 0 <= e['seconds'] <= horizon)})
    values = anytime(trace, points[:-1])
    total, missing = 0., 0.
    for start, end, objective in zip(points, points[1:], values):
        value = gap(objective, reference)['gap']
        if value is None:
            missing += end - start
            if missing_penalty is None:
                continue
            value = missing_penalty
        total += value * (end - start)
    return dict(gap_time_integral=total if missing == 0 or missing_penalty is not None else None,
                missing_seconds=missing, horizon=horizon)


def diversity(solutions, adjacency, reference=None, threshold=5.):
    valid = [np.asarray(x, bool) for x in solutions if x is not None and feasible(adjacency, x)]
    unique = {tuple(np.flatnonzero(x)): x for x in valid}
    high = [x for x in unique.values() if gap(int(x.sum()), reference)['gap'] is not None and gap(int(x.sum()), reference)['gap'] <= threshold]
    def mean_distance(xs, fn):
        values = [fn(a, b) for a, b in combinations(xs, 2)]
        return float(np.mean(values)) if values else None
    return dict(candidate_count=len(solutions), feasible_count=len(valid), unique_feasible_count=len(unique),
                uniqueness_ratio=len(unique) / len(solutions) if solutions else None,
                feasibility_rate=len(valid) / len(solutions) if solutions else None,
                best_of_b=int(max(x.sum() for x in valid)) if valid else None,
                mean_objective=float(np.mean([x.sum() for x in valid])) if valid else None,
                pairwise_jaccard=mean_distance(valid, jaccard),
                normalized_hamming=mean_distance(valid, lambda a, b: float(np.mean(a != b))),
                high_quality_unique_count=len(high), high_quality_jaccard=mean_distance(high, jaccard))


def paired_bootstrap(left, right, samples=1000, seed=0):
    """Input maps (training_seed, graph_id) -> per-graph value, not restart samples."""
    keys = sorted(set(left) & set(right))
    if not keys:
        return dict(common_count=0, mean_difference=None, ci95=None, wins=0, ties=0, losses=0)
    values = np.array([left[k] - right[k] for k in keys])
    rng = np.random.default_rng(seed)
    # Resample training seeds then graphs inside each seed when multiple seeds exist.
    groups = sorted({k[0] for k in keys})
    by_seed = {s: np.array([values[i] for i, k in enumerate(keys) if k[0] == s]) for s in groups}
    draws = []
    for _ in range(samples):
        selected = rng.choice(groups, len(groups), replace=True)
        draws.append(np.mean([rng.choice(by_seed[s], len(by_seed[s]), replace=True).mean() for s in selected]))
    return dict(common_count=len(keys), training_seed_count=len(groups), mean_difference=float(values.mean()),
                ci95=[float(x) for x in np.percentile(draws, [2.5, 97.5])],
                wins=int((values > 0).sum()), ties=int((values == 0).sum()), losses=int((values < 0).sum()))


REGISTRY = dict(feasibility=feasible, gap=gap, time_to_target=time_to_target, anytime=anytime,
                diversity=diversity, refinement=refinement, paired_bootstrap=paired_bootstrap)
