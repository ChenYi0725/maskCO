"""Budget-matched solution masking; all graph operations exclude padding/self loops.

Host-side sparse graph algorithms deliberately live outside JAX jit. Randomness is
supplied explicitly by the caller; no process-global RNG or trainable state.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import math
import time
import warnings

import numpy as np
from scipy import sparse


STRATEGIES = dict(M0='original', M1='degree', M2='random_khop', M3='degree_khop',
                  M4='random_heat', M5='degree_heat', M6='centrality',
                  M12='mis_dependency', M14='uncertainty', M16='uncertainty_heat')


@dataclass
class MaskingConfig:
    strategy: str = 'original'
    budget_mode: str = 'original_count'
    selection: str = 'weighted'
    alpha: float = 1.0
    epsilon: float = 1e-6
    uniform_mix: float = 0.9  # Fraction assigned to the strategy; the remainder is uniform.
    uniform_alpha_schedule: tuple[float, float] | None = None  # Uniform fraction at progress 0 and 1.
    degree_mode: str = 'high'
    degree_alpha: float = 1.0
    seed_alpha: float = 1.0
    k: int = 1
    num_seeds: int = 1
    max_seeds: int | None = None
    tau: float = 1.0
    tau_log_uniform: bool = False
    tau_min: float = 0.1
    tau_max: float = 3.0
    laplacian: str = 'random_walk_column'
    dt_max: float = 0.1
    heat_alpha: float = 1.0
    centrality: str = 'pagerank'
    centrality_alpha: float = 1.0
    damping: float = 0.85
    tol: float = 1e-6
    max_iter: int = 100
    exact_threshold: int = 128
    sampled_sources: int = 32
    cache_size: int = 128
    dependency_variant: str = 'unique'
    dependency_normalized: bool = False
    dependency_alpha: float = 1.0
    probe_count: int = 1
    probe_retention: float = 0.5
    uncertainty_alpha: float = 1.0
    warmup_fraction: float = 0.2
    uncertainty_seed_scope: str = 'solution'
    soft_source: bool = False
    eta: float = 1.0
    curriculum: bool = False
    warmup: float = 0.2
    full_strategy_at: float = 0.8
    parameter_ramp: bool = False
    ramp_parameter: str = 'tau'
    ramp_start: float = 0.25
    ramp_end: float = 2.0

    def __post_init__(self):
        self.strategy = STRATEGIES.get(self.strategy.upper(), self.strategy)
        if self.uniform_alpha_schedule is not None:
            endpoints = self.uniform_alpha_schedule
            if (not isinstance(endpoints, (list, tuple)) or len(endpoints) != 2
                    or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in endpoints)):
                raise ValueError('uniform_alpha_schedule requires two fractions in [0, 1]')
            self.uniform_alpha_schedule = tuple(endpoints)
        if self.strategy not in {*STRATEGIES.values(), 'random'}:
            raise ValueError(f'Unsupported masking strategy: {self.strategy}')
        for name, choices in dict(budget_mode=('original_count', 'fixed_budget'),
                                  selection=('weighted', 'topk'), degree_mode=('high', 'low', 'uniform'),
                                  laplacian=('random_walk_column', 'combinatorial', 'symmetric'),
                                  centrality=('pagerank', 'betweenness'),
                                  dependency_variant=('unique', 'dependency'),
                                  uncertainty_seed_scope=('solution', 'valid')).items():
            if getattr(self, name) not in choices:
                raise ValueError(f'{name} must be one of {choices}')
        for name in ('alpha', 'degree_alpha', 'seed_alpha', 'heat_alpha', 'centrality_alpha',
                     'dependency_alpha', 'uncertainty_alpha', 'tau'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        for name in ('uniform_mix', 'probe_retention', 'eta', 'warmup_fraction'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in [0,1]')
        if not 0 <= self.warmup < self.full_strategy_at <= 1:
            raise ValueError('Require 0 <= warmup < full_strategy_at <= 1')
        if self.k < 0 or int(self.k) != self.k or self.num_seeds < 1 or (self.max_seeds is not None and self.max_seeds < self.num_seeds):
            raise ValueError('Invalid k/seed count')
        if self.probe_count not in (1, 2, 4):
            raise ValueError('probe_count must be 1, 2 or 4')
        if self.epsilon <= 0 or self.dt_max <= 0 or self.tol <= 0 or self.max_iter < 1:
            raise ValueError('epsilon/dt_max/tol/max_iter must be positive')
        if not 0 < self.damping < 1 or self.sampled_sources < 1 or self.cache_size < 0:
            raise ValueError('Invalid centrality parameters')
        if not 0 < self.tau_min <= self.tau_max:
            raise ValueError('Invalid log-uniform tau range')
        if self.ramp_parameter not in ('alpha', 'degree_alpha', 'seed_alpha', 'heat_alpha',
                                       'centrality_alpha', 'dependency_alpha', 'uncertainty_alpha', 'k', 'tau'):
            raise ValueError('Unsupported ramp parameter')
        for name in ('epsilon', 'dt_max', 'tol', 'ramp_start', 'ramp_end', 'tau_min', 'tau_max'):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f'{name} must be finite')
        for name in ('k', 'num_seeds', 'max_seeds', 'max_iter', 'exact_threshold', 'sampled_sources', 'cache_size'):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, np.integer)) or value < 0):
                raise ValueError(f'{name} must be a nonnegative integer')
        if min(self.ramp_start, self.ramp_end) < 0:
            raise ValueError('Ramp endpoints must be nonnegative')
        # M0 + M18 is a degenerate control: retain the original Bernoulli path.
        if self.strategy == 'original' and (self.parameter_ramp or self.uniform_alpha_schedule is not None or self.budget_mode != 'original_count'):
            raise ValueError('M0 preserves the original path; use random for matched-budget ablations')

    @classmethod
    def from_json(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls(**json.load(f))

    def to_dict(self):
        return asdict(self)


def clean_graph(adjacency, valid):
    a = sparse.csr_matrix(adjacency, dtype=np.float64, copy=True)
    if a.shape != (len(valid), len(valid)) or not np.isfinite(a.data).all() or (a.data < 0).any():
        raise ValueError('Adjacency must be square, finite and nonnegative')
    a = a.maximum(a.T)  # MIS is undirected; model input itself is never changed.
    a.setdiag(0)
    a = a.multiply(valid[:, None]).multiply(valid[None, :]).tocsr()
    a.eliminate_zeros()
    return a


def normalized(scores, rank=False):
    s = np.asarray(scores, dtype=float)
    if not np.isfinite(s).all():
        raise ValueError('Nonfinite masking score')
    if not len(s) or np.ptp(s) == 0:
        return np.ones_like(s)
    if rank:
        # Average rank for ties; constant scores remain exactly uniform.
        from scipy.stats import rankdata
        return (rankdata(s, method='average') - 1) / max(1, len(s) - 1)
    return (s - s.min()) / np.ptp(s)


def use_uniform_selection(rng, cfg):
    """Choose the uniform branch for selectors based on a ranking."""
    return cfg.uniform_mix == 0 or (cfg.uniform_mix < 1 and rng.random() >= cfg.uniform_mix)


def choose(candidates, scores, count, rng, cfg, alpha=None):
    ids = np.asarray(candidates, dtype=int)
    count = min(int(count), len(ids))
    if count == 0:
        return ids[:0]
    s = np.asarray(scores, dtype=float)
    if s.shape != ids.shape or not np.isfinite(s).all() or (s < 0).any():
        raise ValueError('Selection scores must be finite, nonnegative and match candidates')
    exponent = cfg.alpha if alpha is None else alpha
    if exponent == 0 or np.ptp(s) == 0 or cfg.uniform_mix == 0:
        return rng.choice(ids, size=count, replace=False)
    # Normalize before exponentiating to avoid overflow for high alpha.
    logw = exponent * np.log(s + cfg.epsilon)
    w = np.exp(logw - logw.max())
    w = (1 - cfg.uniform_mix) / len(ids) + cfg.uniform_mix * w / w.sum()
    if cfg.selection == 'topk':
        if use_uniform_selection(rng, cfg):
            return rng.choice(ids, size=count, replace=False)
        order = rng.permutation(len(ids))
        return ids[order[np.argsort(-w[order], kind='stable')[:count]]]
    # Gumbel ranking is weighted sampling without replacement, including tiny weights.
    return ids[np.argsort(-(np.log(np.maximum(w, np.finfo(float).tiny)) + rng.gumbel(size=len(ids))))[:count]]


def diffuse(a, h0, tau=1.0, laplacian='random_walk_column', dt_max=0.1):
    """Sparse forward Euler; no dense exponential. dt shrinks to meet stability bound."""
    if tau < 0 or dt_max <= 0 or not np.isfinite(tau + dt_max):
        raise ValueError('Invalid diffusion time/step')
    a = sparse.csr_matrix(a, dtype=float)
    h = np.asarray(h0, dtype=float).copy()
    degree = np.asarray(a.sum(axis=1)).ravel()
    if not np.isfinite(h).all() or (h < 0).any():
        raise ValueError('Invalid heat source')
    if tau == 0 or degree.max(initial=0) == 0:
        return h
    nonzero = degree > 0
    if laplacian == 'combinatorial':
        limit = 1 / degree.max()
        action = lambda v: degree * v - a @ v
    elif laplacian == 'random_walk_column':
        inv = np.divide(1., degree, out=np.zeros_like(degree), where=nonzero)
        limit = 1.
        action = lambda v: nonzero * v - a.T @ (inv * v)
    elif laplacian == 'symmetric':
        inv = np.divide(1., np.sqrt(degree), out=np.zeros_like(degree), where=nonzero)
        limit = 1.
        action = lambda v: nonzero * v - inv * (a @ (inv * v))
    else:
        raise ValueError('Unsupported Laplacian')
    steps = max(1, math.ceil(tau / min(dt_max, limit)))
    dt = tau / steps
    for _ in range(steps):
        h -= dt * action(h)
    if not np.isfinite(h).all() or h.min(initial=0) < -1e-8:
        raise ValueError('Diffusion produced nonfinite or negative heat')
    return np.maximum(h, 0)


def dependency_scores(a, solution, variant='unique', by_degree=False):
    selected = np.asarray(solution, dtype=bool)
    b = np.asarray(a @ selected.astype(float)).ravel()
    if variant == 'unique':
        relief = (~selected) & (b == 1)
    elif variant == 'dependency':
        relief = (~selected) / np.maximum(b, 1)
    else:
        raise ValueError('Unsupported dependency variant')
    score = np.asarray(a @ relief.astype(float)).ravel()
    if by_degree:
        score /= np.maximum(np.asarray(a.sum(axis=1)).ravel(), 1)
    return score


def centrality_scores(a, cfg, rng):
    """Scores on a compact valid graph. Exact/sampled unweighted Brandes on CPU."""
    n = a.shape[0]
    if n == 0:
        return np.zeros(0), True
    degree = np.asarray(a.sum(axis=1)).ravel()
    if cfg.centrality == 'pagerank':
        p = np.full(n, 1 / n)
        inv = np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)
        for _ in range(cfg.max_iter):
            new = (1 - cfg.damping) / n + cfg.damping * (a.T @ (p * inv) + p[degree == 0].sum() / n)
            if np.abs(new - p).sum() < cfg.tol:
                return new, True
            p = new
        warnings.warn('PageRank did not converge; using last finite iterate', RuntimeWarning)
        if not np.isfinite(p).all():
            raise ValueError('Nonfinite PageRank')
        return p, False
    scores = np.zeros(n)
    sources = np.arange(n) if n <= cfg.exact_threshold else rng.choice(n, min(n, cfg.sampled_sources), replace=False)
    for source in sources:
        predecessors = [[] for _ in range(n)]
        sigma, distance = np.zeros(n), np.full(n, -1)
        sigma[source], distance[source] = 1, 0
        queue, stack = deque([source]), []
        while queue:
            v = queue.popleft()
            stack.append(v)
            for w in a.indices[a.indptr[v]:a.indptr[v + 1]]:
                if distance[w] < 0:
                    queue.append(w)
                    distance[w] = distance[v] + 1
                if distance[w] == distance[v] + 1:
                    sigma[w] += sigma[v]
                    predecessors[w].append(v)
        delta = np.zeros(n)
        for w in reversed(stack):
            for v in predecessors[w]:
                delta[v] += sigma[v] / sigma[w] * (1 + delta[w])
            if w != source:
                scores[w] += delta[w]
    return scores * n / len(sources) / 2, True


def curriculum_probabilities(cfg, progress):
    p = float(np.clip(progress, 0, 1))
    if cfg.curriculum:
        lam = float(np.clip((p - cfg.warmup) / (cfg.full_strategy_at - cfg.warmup), 0, 1))
        if cfg.strategy == 'uncertainty_heat':
            middle = (cfg.warmup + cfg.full_strategy_at) / 2
            if p < middle:
                q = float(np.clip((p - cfg.warmup) / (middle - cfg.warmup), 0, 1))
                return {'random': 1 - q, 'random_heat': q}
            q = float(np.clip((p - middle) / (cfg.full_strategy_at - middle), 0, 1))
            return {'random_heat': 1 - q, 'uncertainty_heat': q}
        return {'random': 1 - lam, cfg.strategy: lam} if cfg.strategy != 'random' else {'random': 1.}
    if cfg.strategy in ('uncertainty', 'uncertainty_heat') and p < cfg.warmup_fraction:
        return {'random': 1.}
    return {cfg.strategy: 1.}


class Masker:
    def __init__(self, config=None, task='mis'):
        self.config = config or MaskingConfig()
        if task != 'mis':
            raise ValueError('Node solution masking is currently supported only for MIS; edge tasks use their original flow')
        self.cache = OrderedDict()

    def sample(self, adjacency, solution, valid_nodes, t, rng, progress=1., model_scores=None, probe=None, budget_rng=None):
        """Return (boolean removal mask, partial solution, per-graph diagnostics).

        probe(current, retention, rng) -> dict(scores=..., reliable=..., forced=...).
        Callback must use an independent inference-only model; scores are host values.
        For externally provided model_scores the same dict contract is required.
        """
        start = time.perf_counter()
        if self.config.strategy == 'original':
            raise ValueError('M0 uses training.mis_masking.mask_mis_labels_bernoulli with its original JAX key')
        if not np.isfinite(progress):
            raise ValueError('progress must be finite')
        x, valid = np.asarray(solution), np.asarray(valid_nodes, dtype=bool)
        single = x.ndim == 1
        if single:
            x, valid = x[None], valid[None]
            adjacency = [adjacency]
        if x.ndim != 2 or x.shape != valid.shape or not np.isin(x, [0, 1]).all():
            raise ValueError('Expected binary solution and matching valid-node mask')
        ts = np.broadcast_to(np.asarray(t, dtype=float), (len(x),))
        if not np.isfinite(ts).all() or ((ts < 0) | (ts > 1)).any():
            raise ValueError('t must be a finite retention probability')
        removal = np.zeros_like(x, dtype=bool)
        diagnostics = []
        for b in range(len(x)):
            cfg = self.config
            a = clean_graph(adjacency[b], valid[b])
            s = np.flatnonzero((x[b] == 1) & valid[b])
            if np.any((a @ x[b].astype(float))[s] > 0):
                raise ValueError('Reference solution must be an independent set')
            count_rng = rng if budget_rng is None else budget_rng
            k = int(count_rng.binomial(len(s), 1 - ts[b])) if cfg.budget_mode == 'original_count' else int(np.floor((1 - ts[b]) * len(s) + .5))
            choices = curriculum_probabilities(cfg, progress)
            names, probs = list(choices), list(choices.values())
            strategy = names[int(rng.choice(len(names), p=probs))]
            if cfg.uniform_alpha_schedule is not None:
                start_alpha, end_alpha = cfg.uniform_alpha_schedule
                progress_fraction = float(np.clip(progress, 0, 1))
                uniform_alpha = (1 - progress_fraction) * start_alpha + progress_fraction * end_alpha
                cfg = replace(cfg, uniform_mix=1 - uniform_alpha)
            if cfg.parameter_ramp and cfg.strategy != 'original':
                q = np.clip((progress - cfg.warmup) / (cfg.full_strategy_at - cfg.warmup), 0, 1)
                value = (1 - q) * cfg.ramp_start + q * cfg.ramp_end
                if cfg.ramp_parameter == 'k':
                    value = int(np.floor(value + .5))
                cfg = replace(cfg, **{cfg.ramp_parameter: value})
            d = dict(strategy=cfg.strategy, actual_strategy=strategy, progress=float(np.clip(progress, 0, 1)),
                     t=float(ts[b]), K=k, fallback=0, cropped=0, seed_count=0, k=cfg.k, tau=cfg.tau,
                     alpha=cfg.alpha, probe_count=0, forced_count=0, cache_hit=False)
            d['strategy_id'] = next((name for name, value in STRATEGIES.items() if value == cfg.strategy), 'matched_random')
            d['actual_strategy_id'] = next((name for name, value in STRATEGIES.items() if value == strategy), 'M0_matched_budget')
            d['budget_mode'] = cfg.budget_mode
            d['uniform_fraction'] = 1 - cfg.uniform_mix
            d['khop_uniform'] = False
            d['seed_alpha'] = cfg.seed_alpha
            d['probe_seconds'] = 0.
            scores = np.ones(x.shape[1])
            degree = np.asarray(a.sum(axis=1)).ravel()
            ids = np.flatnonzero(valid[b])
            seeds = np.empty(0, dtype=int)
            alpha = cfg.alpha
            uncertainty, reliable = np.ones(x.shape[1]), np.zeros(x.shape[1], dtype=bool)
            if strategy in ('uncertainty', 'uncertainty_heat') and k:
                sums, counts = np.zeros(x.shape[1]), np.zeros(x.shape[1])
                for _ in range(cfg.probe_count):
                    if model_scores is not None:
                        result = model_scores if single else {name: np.asarray(v)[b] for name, v in model_scores.items()}
                        hidden = np.ones(x.shape[1], dtype=bool)
                    elif probe is not None:
                        keep = rng.random(x.shape[1]) < cfg.probe_retention
                        current = x[b] * keep * valid[b]
                        hidden = ~keep
                        probe_start = time.perf_counter()
                        result = probe(b, current.astype(np.float32), cfg.probe_retention, rng)
                        d['probe_seconds'] += time.perf_counter() - probe_start
                        d['probe_count'] += 1
                    else:
                        break
                    values = np.asarray(result['scores'], dtype=float)
                    forced = np.asarray(result.get('forced', np.zeros_like(valid[b])), dtype=bool)
                    ok = np.asarray(result['reliable'], dtype=bool) & hidden & valid[b] & ~forced & np.isfinite(values)
                    if values.shape != x[b].shape or np.any(values[ok] < 0):
                        raise ValueError('Invalid uncertainty score shape/range')
                    sums[ok] += values[ok]
                    counts[ok] += 1
                    d['forced_count'] += int(forced.sum())
                reliable = counts > 0
                uncertainty[reliable] = sums[reliable] / counts[reliable]
                relevant = reliable & (x[b] == 1)
                neutral = float(np.median(uncertainty[relevant])) if relevant.any() else 1.
                uncertainty[~reliable] = neutral
                d['reliable_count'] = int(relevant.sum())
            if k:
                if strategy == 'original':
                    raise ValueError('M0 must use the original JAX masking function, not matched-budget sampling')
                if strategy == 'degree':
                    scores = degree if cfg.degree_mode == 'high' else 1 / (degree + 1) if cfg.degree_mode == 'low' else np.ones_like(degree)
                    alpha = cfg.degree_alpha * cfg.alpha
                elif strategy == 'centrality':
                    compact = a[ids][:, ids]
                    payload = compact.indptr.tobytes() + compact.indices.tobytes() + compact.data.tobytes()
                    settings = (cfg.centrality, cfg.damping, cfg.tol, cfg.max_iter, cfg.exact_threshold, cfg.sampled_sources)
                    # Approximation has graph-derived RNG, so cache population order cannot alter results.
                    digest = hashlib.sha256(payload + repr(settings).encode()).hexdigest()
                    if digest in self.cache:
                        values, converged = self.cache.pop(digest)
                        d['cache_hit'] = True
                    else:
                        values, converged = centrality_scores(compact, cfg, np.random.default_rng(int(digest[:16], 16)))
                    if cfg.cache_size:
                        self.cache[digest] = (values, converged)
                        while len(self.cache) > cfg.cache_size:
                            self.cache.popitem(last=False)
                    scores[ids] = normalized(values, rank=True)
                    d['centrality_converged'] = converged
                    alpha = cfg.centrality_alpha * cfg.alpha
                elif strategy == 'mis_dependency':
                    scores = dependency_scores(a, x[b], cfg.dependency_variant, cfg.dependency_normalized)
                    alpha = cfg.dependency_alpha * cfg.alpha
                elif strategy == 'uncertainty':
                    scores = uncertainty
                    d['fallback'] = int((~reliable[s]).sum())
                    alpha = cfg.uncertainty_alpha * cfg.alpha
                elif strategy in ('random_khop', 'degree_khop', 'random_heat', 'degree_heat', 'uncertainty_heat'):
                    seed_scores = degree[ids] if strategy.startswith('degree') else np.ones(len(ids))
                    seed_cfg = replace(cfg, selection='weighted')
                    if strategy == 'uncertainty_heat':
                        candidates = ids[reliable[ids]] if cfg.uncertainty_seed_scope == 'valid' else s[reliable[s]]
                        if len(candidates):
                            ids = candidates
                            seed_scores = uncertainty[ids]
                        else:
                            d['fallback'] = k
                            seed_scores = np.ones(len(ids))
                    seed_alpha = cfg.uncertainty_alpha if strategy == 'uncertainty_heat' else cfg.seed_alpha
                    if strategy.endswith('khop') and use_uniform_selection(rng, cfg):
                        # Mix whole K-node masks so the distance rule and budget stay intact.
                        removal[b, rng.choice(s, k, replace=False)] = True
                        d['khop_uniform'] = True
                    elif strategy.endswith('khop'):
                        order = choose(ids, seed_scores, len(ids), rng, seed_cfg, seed_alpha)
                        limit = min(len(order), cfg.max_seeds if cfg.max_seeds is not None else len(order))
                        distances = np.full(x.shape[1], np.inf)
                        used = 0
                        for seed in order[:limit]:
                            used += 1
                            local = np.full(x.shape[1], np.inf)
                            local[seed] = 0
                            queue = deque([seed])
                            while queue:
                                v = queue.popleft()
                                if local[v] >= cfg.k:
                                    continue
                                for w in a.indices[a.indptr[v]:a.indptr[v + 1]]:
                                    if np.isinf(local[w]):
                                        local[w] = local[v] + 1
                                        queue.append(w)
                            distances = np.minimum(distances, local)
                            if used >= cfg.num_seeds and np.isfinite(distances[s]).sum() >= k:
                                break
                        region = s[np.isfinite(distances[s])]
                        order = rng.permutation(region)
                        chosen = order[np.argsort(distances[order], kind='stable')[:k]]
                        d.update(seed_count=used, cropped=max(0, len(region) - k), fallback=max(0, k - len(chosen)))
                        if len(chosen) < k:
                            chosen = np.concatenate([chosen, rng.choice(np.setdiff1d(s, chosen), k - len(chosen), replace=False)])
                        scores = np.where(np.isfinite(distances), 1 / (1 + distances), 0)
                        removal[b, chosen] = True
                    else:
                        h0 = np.zeros(x.shape[1])
                        if strategy == 'uncertainty_heat' and cfg.soft_source and reliable[ids].any():
                            h0[ids] = np.where(reliable[ids], uncertainty[ids], 0)
                            if h0.sum() == 0:
                                h0[ids[reliable[ids]]] = 1
                            h0 /= h0.sum()
                            source_ids = ids[reliable[ids]]
                            h0 *= cfg.uniform_mix
                            h0[source_ids] += (1 - cfg.uniform_mix) / len(source_ids)
                            d['seed_count'] = int((h0 > 0).sum())
                        else:
                            seeds = choose(ids, seed_scores, min(cfg.num_seeds, len(ids)), rng, seed_cfg, seed_alpha)
                            h0[seeds] = 1 / len(seeds)
                            d['seed_count'] = len(seeds)
                        tau = float(np.exp(rng.uniform(np.log(cfg.tau_min), np.log(cfg.tau_max)))) if cfg.tau_log_uniform else cfg.tau
                        scores = diffuse(a, h0, tau, cfg.laplacian, cfg.dt_max)
                        d['tau'] = tau
                        if strategy == 'uncertainty_heat' and cfg.eta < 1:
                            mixed = np.zeros_like(scores)
                            valid_ids = np.flatnonzero(valid[b])
                            mixed[valid_ids] = (cfg.eta * normalized(scores[valid_ids])
                                                + (1 - cfg.eta) * normalized(uncertainty[valid_ids]))
                            scores = mixed
                        if cfg.selection == 'topk':
                            d['fallback'] = max(d['fallback'], max(0, k - int((scores[s] > 0).sum())))
                        alpha = cfg.heat_alpha * cfg.alpha
                if not strategy.endswith('khop'):
                    if not np.any(scores[s] > 0):
                        d['fallback'] = max(d['fallback'], k)
                    removal[b, choose(s, scores[s], k, rng, cfg, alpha)] = True
            d['alpha'] = alpha
            d['score_min'] = float(scores[s].min()) if len(s) else 0.
            d['score_max'] = float(scores[s].max()) if len(s) else 0.
            d['score_mean'] = float(scores[s].mean()) if len(s) else 0.
            d['actual_retention'] = (len(s) - k) / len(s) if len(s) else 1.
            diagnostics.append(d)
        partial = x * ~removal
        elapsed = time.perf_counter() - start
        for d in diagnostics:
            d['mask_seconds_per_graph'] = elapsed / len(x)
        return (removal[0], partial[0], diagnostics[0]) if single else (removal, partial, diagnostics)
