"""Bridge between CPU masking and the existing JAX MIS decoder/loss."""
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
from scipy import sparse


def mask_mis_labels_bernoulli(labels, timestep, key):
    """M0 baseline: preserve the original full-label Bernoulli draw and dtype."""
    mask = jax.random.bernoulli(key, timestep.reshape(labels.shape[0], 1), shape=labels.shape)
    return jnp.where(mask, labels.astype(jnp.float32), 0)


def uncertainty_from_logits(sigmoid_logits, softmax_logits, valid):
    """Binary entropy when available; categorical entropy contribution otherwise.

    Softmax-only scores are -p_i log(p_i)/log(n_valid), NOT binary entropy.
    These are contributions to one categorical distribution's entropy, so binary
    and categorical experiments should be reported separately.
    """
    valid = jnp.asarray(valid)
    if sigmoid_logits is not None:
        p = jnp.clip(jax.nn.sigmoid(sigmoid_logits), 1e-6, 1 - 1e-6)
        score = -(p * jnp.log(p) + (1 - p) * jnp.log1p(-p)) / jnp.log(2.)
    elif softmax_logits is not None:
        p = jax.nn.softmax(jnp.where(valid, softmax_logits, -jnp.inf))
        score = -p * jnp.log(jnp.maximum(p, 1e-6)) / jnp.log(jnp.maximum(valid.sum(), 2))
    else:
        raise ValueError('Uncertainty requires an existing decoder head')
    return jax.lax.stop_gradient(jnp.where(valid, score, 0))


@partial(jax.jit, static_argnums=0)
def probe_scores(graphdef, params, adjacency, current, retention, num_nodes, key):
    # A fresh module owns any mode/running-state changes; training module untouched.
    model = nnx.merge(graphdef, params)
    model.eval()
    features = jax.lax.stop_gradient(model.encode(adjacency, key, attn_options={}))
    sig, cat = model.decode(features, current, retention, adjacency, num_nodes, attn_options={})
    valid = jnp.arange(current.shape[-1])[None] < num_nodes[:, None]
    return uncertainty_from_logits(sig, cat, valid)


def prepare_mask_batch(masker, graphdef, params, num_nodes, edges, labels, timestep, rng, progress, budget_rng=None):
    """Host orchestration; sparse graph per instance, probe invoked lazily by masker."""
    width = labels.shape[-1]
    valid = np.arange(width)[None] < np.asarray(num_nodes)[:, None]
    adjacency = []
    for e, n in zip(np.asarray(edges), num_nodes):
        good = (e[:, 0] >= 0) & (e[:, 1] >= 0) & (e[:, 0] < n) & (e[:, 1] < n) & (e[:, 0] != e[:, 1])
        e = e[good]
        a = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(width, width))
        a.data[:] = 1
        adjacency.append(a)

    def probe(b, current, retention, generator):
        # Match existing directed adjacency passed to the model, not cleaned scoring graph.
        a = adjacency[b].toarray().astype(np.float16)
        scores = probe_scores(graphdef, params, jnp.asarray(a[None]), jnp.asarray(current[None]),
                              jnp.asarray([retention], dtype=jnp.float32), jnp.asarray(num_nodes[b:b+1]),
                              jax.random.wrap_key_data(generator.integers(0, 2**32, 2, dtype=np.uint32)))
        forced = np.asarray((adjacency[b].maximum(adjacency[b].T) @ current) > 0)
        return dict(scores=np.asarray(scores)[0], reliable=valid[b], forced=forced)

    return masker.sample(adjacency, labels, valid, timestep, rng, progress, probe=probe, budget_rng=budget_rng)
