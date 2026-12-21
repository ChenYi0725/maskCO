"""Time-bounded MIS MILP references, with validated content-addressed persistence."""
from pathlib import Path
import time
import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from .common import digest, read_json, write_json, MissingReference
from .metrics import feasible, objective

PREPARATION_THREADS = None


def run_milp(*args, **kwargs):
    """Limit HiGHS threads inside preparation workers, avoiding oversubscription."""
    import warnings
    if PREPARATION_THREADS is not None:
        kwargs['options']={**kwargs.get('options',{}),'threads':PREPARATION_THREADS}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected:.*threads',category=RuntimeWarning)
        return milp(*args,**kwargs)


def improve_cut(a, initial=None):
    """Deterministic strict-gain local search; always returns a valid partition."""
    a=np.asarray(a,bool)
    x=np.zeros(len(a),bool) if initial is None else np.asarray(initial,bool).copy()
    for _ in range(max(1,len(a))):
        changed=False
        for v in range(len(a)):
            cross=np.count_nonzero(a[v] & (x!=x[v]))
            if int(a[v].sum())-2*cross>0:
                x[v]=~x[v]
                changed=True
        if not changed:
            break
    if len(x) and x[0]:
        x=~x
    return x


def solve_maxcut(a, timeout, *, require_optimal=False):
    """MILP XOR edge variables; partition symmetry fixed by x[0]=0."""
    a=np.asarray(a,bool)
    started=time.perf_counter()
    n=len(a)
    edges=np.argwhere(np.triu(a,1))
    m=len(edges)
    best=improve_cut(a)
    if not m:
        return dict(solution=best.astype(int).tolist(),status='optimal',proven_optimal=True,
                    provenance=f'SciPy {scipy.__version__} HiGHS MaxCut; edgeless exact',
                    seconds=time.perf_counter()-started,upper_bound=0,mip_gap=0.)
    # y_uv <= x_u+x_v and y_uv <= 2-x_u-x_v. Maximizing y enforces XOR.
    rows=np.repeat(np.arange(2*m),3)
    cols=np.empty((2*m,3),int)
    cols[:m,:2]=edges; cols[m:,:2]=edges
    cols[:m,2]=cols[m:,2]=np.arange(m)+n
    values=np.tile([-1.,-1.,1.],(2*m,1)); values[m:,:2]=1.
    matrix=coo_matrix((values.ravel(),(rows,cols.ravel())),shape=(2*m,n+m)).tocsc()
    upper=np.ones(n+m); upper[0]=0
    result=run_milp(np.r_[np.zeros(n),-np.ones(m)], integrality=np.r_[np.ones(n),np.zeros(m)],
                bounds=Bounds(0,upper), constraints=LinearConstraint(matrix,-np.inf,np.r_[np.zeros(m),np.full(m,2.)]),
                options=dict(time_limit=float(timeout),mip_rel_gap=0.,presolve=True))
    if result.status not in (0,1):
        raise RuntimeError(f'HiGHS MaxCut failed: {result.message}')
    if result.x is not None:
        candidate=np.rint(result.x[:n]).astype(int)
        if not np.allclose(result.x[:n],candidate,atol=1e-5) or not feasible(a,candidate,'maxcut'):
            if result.status==0:
                raise ValueError('Invalid optimal cut assignment')
        elif objective(a,candidate,'maxcut')>=objective(a,best,'maxcut'):
            best=candidate.astype(bool)
    elif result.status==0:
        raise ValueError('Optimal cut missing assignment')
    optimal=result.status==0
    if require_optimal and not optimal:
        raise MissingReference('MaxCut time limit without proof of optimality')
    bound=getattr(result,'mip_dual_bound',None)
    mgap=getattr(result,'mip_gap',None)
    return dict(solution=best.astype(int).tolist(),status='optimal' if optimal else 'timeout_with_incumbent',
                proven_optimal=optimal,provenance=f'SciPy {scipy.__version__} HiGHS MaxCut MILP; local-search fallback',
                seconds=time.perf_counter()-started,upper_bound=float(-bound) if bound is not None and np.isfinite(bound) else None,
                mip_gap=float(mgap) if mgap is not None and np.isfinite(mgap) else None)


def solve_highs(a, timeout, *, require_optimal=False):
    from .datasets import greedy
    a = np.asarray(a, bool)
    started = time.perf_counter()
    n = len(a)
    best = greedy(a)
    if not n or not a.any():
        return dict(solution=np.ones(n, int).tolist(), status='optimal', proven_optimal=True,
                    provenance=f'SciPy {scipy.__version__} HiGHS MILP; edgeless exact',
                    seconds=time.perf_counter()-started, upper_bound=n, mip_gap=0.)
    edges = np.argwhere(np.triu(a, 1))
    matrix = coo_matrix((np.ones(2*len(edges)),
                         (np.repeat(np.arange(len(edges)), 2), edges.ravel())),
                        shape=(len(edges), n)).tocsc()
    result = run_milp(-np.ones(n), integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, -np.inf, 1),
                  options=dict(time_limit=float(timeout), mip_rel_gap=0., presolve=True))
    if result.status not in (0, 1):
        raise RuntimeError(f'HiGHS failed: {result.message}')
    if result.x is not None:
        candidate = np.rint(result.x).astype(int)
        if result.status == 0 and (not np.allclose(result.x, candidate, atol=1e-5) or not feasible(a, candidate)):
            raise ValueError('HiGHS returned invalid optimal integer solution')
        if feasible(a, candidate) and candidate.sum() >= best.sum():
            best = candidate
    elif result.status == 0:
        raise ValueError('HiGHS reported optimality without a solution')
    optimal = result.status == 0
    if require_optimal and not optimal:
        raise MissingReference('HiGHS time limit reached without proof of optimality')
    bound = getattr(result, 'mip_dual_bound', None)
    mip_gap = getattr(result, 'mip_gap', None)
    return dict(solution=np.asarray(best, int).tolist(), status='optimal' if optimal else 'timeout_with_incumbent',
                proven_optimal=optimal, provenance=f'SciPy {scipy.__version__} HiGHS MIS MILP; greedy incumbent fallback',
                seconds=time.perf_counter()-started,
                upper_bound=float(-bound) if bound is not None and np.isfinite(bound) else None,
                mip_gap=float(mip_gap) if mip_gap is not None and np.isfinite(mip_gap) else None)


def cached_highs(a, solver, timeout, cache_dir=None, task='mis'):
    from .datasets import edges_of
    a = np.asarray(a, bool)
    key = digest(dict(n=len(a), edges=edges_of(a), solver=solver, scipy=scipy.__version__,
                      timeout=timeout, task=task, implementation='highs-vertex-cut-v2'))
    path = Path(cache_dir or '.artifacts/reference-cache') / f'{key}.json'
    from common.file_lock import file_lock
    with file_lock(path.with_suffix('.lock')):
        if path.exists():
            result = read_json(path)
            if result.get('cache_key') != key:
                raise ValueError('Reference cache identity mismatch')
        else:
            solve=solve_highs if task=='mis' else solve_maxcut if task=='maxcut' else None
            if solve is None:
                raise ValueError(f'Unsupported reference task: {task}')
            result = solve(a, timeout, require_optimal=solver.get('require_optimal', False))
            result['cache_key'] = key
            write_json(path, result)
    if (not feasible(a, result['solution'],task) or
            result['status'] not in ('optimal', 'timeout_with_incumbent') or
            result['proven_optimal'] != (result['status'] == 'optimal')):
        raise ValueError('Invalid cached reference')
    if solver.get('require_optimal') and not result['proven_optimal']:
        raise MissingReference('Cached reference is not proven optimal')
    return np.asarray(result['solution'], bool), dict(status=result['status'],
        proven_optimal=result['proven_optimal'], provenance=result['provenance'], seconds=result['seconds'],
        upper_bound=result.get('upper_bound'), mip_gap=result.get('mip_gap'), cache_key=key)


def conditional_reference(a, retained, config):
    """OPT(G | R) = |R| + OPT(G[V \\ (R union N(R))])."""
    from .datasets import exact_mis, external_reference
    a, retained = np.asarray(a, bool), np.asarray(retained, bool)
    if not feasible(a, retained):
        raise ValueError('Conditional reference requires feasible retained nodes')
    available = ~(retained | a[retained].any(axis=0))
    nodes = np.flatnonzero(available)
    sub = a[np.ix_(nodes, nodes)]
    if len(sub) <= config.exact_limit:
        completion, seconds = exact_mis(sub, timeout=config.reference_timeout, max_nodes=config.exact_limit)
        info = dict(status='optimal', proven_optimal=True, provenance='exact residual MIS', seconds=seconds)
    elif config.reference_solver:
        completion, info = external_reference(sub, config.reference_solver, config.reference_timeout,
                                              config.reference_cache or Path(config.output)/'references')
    else:
        return None
    solution = retained.copy()
    solution[nodes] = completion
    if not feasible(a, solution) or not np.all(solution[retained]):
        raise ValueError('Invalid conditional solution')
    result = dict(value=int(solution.sum()), solution=solution.astype(int).tolist(),
                  retained_count=int(retained.sum()), residual_nodes=len(nodes), **info)
    if info.get('upper_bound') is not None:
        result['residual_upper_bound'] = info['upper_bound']
        result['upper_bound'] = info['upper_bound'] + int(retained.sum())
    return result
