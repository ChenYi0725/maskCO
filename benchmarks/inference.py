"""Reference-free solver adapters with audited NFE and feasible event traces.

python_maskco is a portable adapter, not claimed bit-identical to native decoding.
original_native uses the repository's MISPartialInsertion when available.
"""
from functools import partial
import time
import numpy as np
from .common import Unsupported, stream_seed
from .datasets import greedy, repair, edges_of
from .metrics import feasible


@partial(__import__('jax').jit, static_argnums=0)
def _encode(graphdef, params, a, key):
    from flax import nnx
    model = nnx.merge(graphdef, params)
    model.eval()
    return model.encode(a, key, attn_options={})


@partial(__import__('jax').jit, static_argnums=0)
def _decode(graphdef, params, features, current, timestep, a, nodes):
    from flax import nnx
    model = nnx.merge(graphdef, params)
    model.eval()
    return model.decode(features, current, timestep, a, nodes, attn_options={})


class ModelSolver:
    def __init__(self, graphdef, params, policy='python_maskco'):
        self.graphdef, self.params, self.policy = graphdef, params, policy

    def warmup(self, n, seed=0):
        # Separate call: not included in measured NFE/latency; no test references.
        return self.solve(np.zeros((n,n), bool), seed, nfe_budget=2)

    def solve(self, graph, seed, nfe_budget=3, seconds_budget=None, initial=None, keep_rate=.5,
              inference_mask='original', temperature=0., preserve_context=False):
        import jax
        import jax.numpy as jnp
        a = np.asarray(graph, bool)
        n = len(a)
        initial = np.zeros(n, bool) if initial is None else np.asarray(initial, bool).copy()
        if not feasible(a, initial):
            raise ValueError('Solver requires feasible initial state')
        if self.policy not in ('python_maskco', 'original_native'):
            raise Unsupported(f'Unknown inference policy {self.policy}')
        insertion = None
        if self.policy == 'original_native':
            if initial.any() or inference_mask != 'original' or temperature:
                raise Unsupported('Native adapter supports original cold-start policy only; use explicit python adapter for warm starts/ablations')
            try:
                from lib import MISPartialInsertion, mis_edges2neighbors
                pairs = edges_of(a) + [[j,i] for i,j in edges_of(a)]
                es = np.asarray(pairs or [[0,0]], np.int32)[None]
                neighbors = mis_edges2neighbors(es, np.array([n]), np.array([len(pairs)]), tolist=False)
                insertion = MISPartialInsertion(neighbors, np.array([n]), n, seed=seed, num_workers=1)
            except (ImportError, OSError) as exc:
                raise Unsupported(f'Native MIS decoding library unavailable: {exc}') from exc
        rng = np.random.default_rng(seed)
        start, model_seconds, mask_seconds = time.perf_counter(), 0., 0.
        current, best = initial.copy(), initial.copy()
        fixed = initial.copy() if preserve_context else np.zeros(n, bool)
        trace = [dict(seconds=0., nfe=0, objective=int(best.sum()), feasible=True,
                      current=current.astype(int).tolist(), candidate=current.astype(int).tolist(), best=best.astype(int).tolist())]
        encoder_nfe, decoder_nfe, probe_nfe = 0, 0, 0
        def expired():
            return seconds_budget is not None and time.perf_counter()-start >= seconds_budget
        if expired():
            return self._result(best, trace, start, 0., 0., 0, 0, 0, 'timeout')
        moment = time.perf_counter()
        device_a = jnp.asarray(a[None], dtype=jnp.float16)
        features = _encode(self.graphdef, self.params, device_a, jax.random.key(seed))
        jax.block_until_ready(features)
        model_seconds += time.perf_counter()-moment
        encoder_nfe = 1
        # CUDA work must have completed within the budget before its solution is usable.
        reason = 'nfe_budget'
        last_size = float(n)
        while encoder_nfe + decoder_nfe + probe_nfe < nfe_budget:
            if expired():
                reason = 'timeout'
                break
            previous = current.copy()
            if decoder_nfe and not preserve_context:
                moment = time.perf_counter()
                if insertion is not None:
                    insertion.partially_mask(keep_rate)
                    current = np.asarray(insertion.solution)[0].astype(bool)
                elif inference_mask in ('original', 'M0'):
                    current &= rng.random(n) < keep_rate
                else:
                    from masking import Masker, MaskingConfig
                    if inference_mask in ('M14', 'M16', 'uncertainty', 'uncertainty_heat'):
                        raise Unsupported('Inference uncertainty masks require separately budgeted probe adapter; not silently using labels')
                    _, current, _ = Masker(MaskingConfig(strategy=inference_mask)).sample(
                        a, current, np.ones(n,bool), keep_rate, rng)
                    current = current.astype(bool)
                mask_seconds += time.perf_counter()-moment
            t = float(current.sum() / max(last_size, 1e-6)) if current.any() else 0.
            moment = time.perf_counter()
            sig, cat = _decode(self.graphdef, self.params, features, jnp.asarray(current[None], dtype=jnp.float32),
                               jnp.array([t], jnp.float32), device_a, jnp.array([n]))
            jax.block_until_ready((sig, cat))
            model_seconds += time.perf_counter()-moment
            decoder_nfe += 1
            if expired():
                reason = 'timeout'
                break
            score = np.asarray(cat if cat is not None else sig)[0].astype(float)
            if sig is not None:
                last_size = float(np.asarray(jax.nn.sigmoid(sig)).sum())
            if temperature:
                score += temperature * rng.gumbel(size=n)
            order = np.argsort(-score, kind='stable')
            if insertion is not None:
                insertion.insert(order[None].astype(np.int32), np.array([-1],np.int32))
                current = np.asarray(insertion.solution)[0].astype(bool).copy()
            else:
                current |= fixed
                for v in order:
                    if not current[v] and not np.any(a[v] & current):
                        current[v] = True
            if not feasible(a, current):
                raise RuntimeError('Adapter produced infeasible candidate')
            if expired():
                reason='timeout'
                break
            if current.sum() > best.sum():
                best = current.copy()
            trace.append(dict(seconds=time.perf_counter()-start, nfe=encoder_nfe+decoder_nfe,
                              objective=int(best.sum()), feasible=True, current=previous.astype(int).tolist(),
                              candidate=current.astype(int).tolist(), best=best.astype(int).tolist()))
        if expired():
            reason = 'timeout'
        return self._result(best, trace, start, model_seconds, mask_seconds, encoder_nfe, decoder_nfe, probe_nfe, reason)

    @staticmethod
    def _result(best, trace, start, model_seconds, mask_seconds, encoder, decoder, probe, reason):
        return dict(solution=best.astype(int).tolist(), objective=int(best.sum()), feasible=True, trace=trace,
                    nfe=encoder+decoder+probe, encoder_nfe=encoder, decoder_nfe=decoder, probe_nfe=probe,
                    runtime_seconds=time.perf_counter()-start, model_seconds=model_seconds, mask_seconds=mask_seconds,
                    termination=reason, status='timeout' if reason == 'timeout' else 'completed')


class MockSolver:
    """Explicit infrastructure-only fake model; never labeled as neural results."""
    policy = 'mock_greedy'
    def warmup(self, *args, **kwargs):
        pass

    def solve(self, graph, seed, nfe_budget=3, seconds_budget=None, initial=None, **kwargs):
        start = time.perf_counter()
        x = greedy(graph, np.random.default_rng(seed), initial, min_degree=False)
        elapsed = time.perf_counter()-start
        timed_out = seconds_budget is not None and elapsed > seconds_budget
        if timed_out:
            x = np.zeros(len(graph), bool) if initial is None else np.asarray(initial, bool)
        return dict(solution=x.astype(int).tolist(), objective=int(x.sum()), feasible=True, nfe=0,
                    encoder_nfe=0, decoder_nfe=0, probe_nfe=0, model_seconds=0., mask_seconds=0.,
                    runtime_seconds=elapsed, termination='timeout' if timed_out else 'mock_complete',
                    status='timeout' if timed_out else 'completed',
                    trace=[dict(seconds=elapsed, nfe=0, objective=int(x.sum()), feasible=True, best=x.astype(int).tolist())])
