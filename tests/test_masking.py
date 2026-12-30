from dataclasses import replace
import json
import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm

from masking import Masker, MaskingConfig, STRATEGIES, diffuse, dependency_scores, centrality_scores
from masking.strategies import clean_graph, choose, curriculum_probabilities


def graph(n, edges):
    a = np.zeros((n, n))
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    return a


@pytest.mark.parametrize('strategy', [v for v in STRATEGIES.values() if v != 'original'] + ['random'])
@pytest.mark.parametrize('t', [0., .4, 1.])
@pytest.mark.parametrize('budget', ['original_count', 'fixed_budget'])
def test_invariants(strategy, t, budget):
    a = graph(8, [(0, 1), (1, 2), (2, 3), (4, 5)])
    a[7, :] = a[:, 7] = 1  # invalid edges must have no effect
    x = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    valid = np.arange(8) < 7
    before, adj_before = x.copy(), a.copy()
    cfg = MaskingConfig(strategy=strategy, budget_mode=budget)
    scores = dict(scores=np.linspace(.1, 1, 8), reliable=valid)
    m, partial, d = Masker(cfg).sample(a, x, valid, t, np.random.default_rng(42), model_scores=scores)
    assert m.dtype == bool and m.sum() == d['K']
    assert not m[~valid].any() and not m[x == 0].any()
    assert np.all(partial <= x) and np.array_equal(x, before) and np.array_equal(a, adj_before)
    assert not np.any((a[:7, :7] @ partial[:7])[partial[:7] == 1])
    if budget == 'fixed_budget':
        assert m.sum() == int(np.floor((1 - t) * 4 + .5))
    same = Masker(cfg).sample(a, x, valid, t, np.random.default_rng(42), model_scores=scores)
    np.testing.assert_array_equal(m, same[0])


@pytest.mark.parametrize('strategy', list(STRATEGIES.values())[1:])
def test_empty_and_mixed_batch(strategy):
    a = np.zeros((2, 4, 4))
    x = np.array([[0, 0, 0, 0], [1, 0, 1, 0]])
    valid = np.array([[0, 0, 0, 0], [1, 1, 1, 0]], dtype=bool)
    m, partial, d = Masker(MaskingConfig(strategy=strategy)).sample(a, x, valid, [0, 0], np.random.default_rng(1))
    assert m.sum() == 2 and d[0]['K'] == 0 and d[1]['K'] == 2
    assert np.array_equal(partial, np.zeros_like(x))


def test_count_distribution():
    cfg = MaskingConfig(strategy='random')
    rng = np.random.default_rng(1)
    values = [Masker(cfg).sample(np.zeros((5, 5)), np.ones(5), np.ones(5, bool), .6, rng)[2]['K'] for _ in range(1500)]
    assert abs(np.mean(values) - 2.) < .1
    assert abs(np.var(values) - 1.2) < .15


def test_degree_preference_and_no_selected_hub():
    a = graph(6, [(0, 2), (0, 3), (0, 4), (1, 5)])
    x = np.array([1, 1, 0, 0, 0, 0])
    counts = {}
    for mode in ['high', 'low', 'uniform']:
        masker = Masker(MaskingConfig(strategy='degree', degree_mode=mode, budget_mode='fixed_budget'))
        rng = np.random.default_rng(12)
        counts[mode] = sum(masker.sample(a, x, np.ones(6, bool), .5, rng)[0][0] for _ in range(500))
    assert counts['high'] > counts['uniform'] > counts['low']
    # A star center outside S must never be a removal candidate.
    a = graph(5, [(0, i) for i in range(1, 5)])
    m, _, _ = Masker(MaskingConfig(strategy='M1')).sample(a, [0, 1, 1, 1, 1], np.ones(5, bool), 0, np.random.default_rng(0))
    assert not m[0]


@pytest.mark.parametrize('strategy', ['M2', 'M3'])
@pytest.mark.parametrize('k', [0, 1, 2])
def test_khop_manual(strategy, k):
    a = graph(5, [(i, i + 1) for i in range(4)])
    cfg = MaskingConfig(strategy=strategy, k=k, max_seeds=1, budget_mode='fixed_budget', uniform_mix=1)
    x = np.array([1, 0, 1, 0, 1])
    for seed in range(12):
        # Force first seed independently from actual candidate selection.
        from unittest.mock import patch
        def first_seed(ids, scores, count, rng, cfg, alpha=None):
            order = np.roll(np.arange(5), seed % 5)
            return order[:count]
        with patch('masking.strategies.choose', side_effect=first_seed):
            m, _, d = Masker(cfg).sample(a, x, np.ones(5, bool), 1/3, np.random.default_rng(seed))
        distances = np.abs(np.arange(5) - np.roll(np.arange(5), seed % 5)[0])
        region = (distances <= k) & (x == 1)
        assert m.sum() == 2
        if region.sum() <= 2:
            assert np.all(m[region])
        else:
            assert distances[m].max() <= np.sort(distances[region])[1]
        assert d['fallback'] == max(0, 2 - region.sum())


@pytest.mark.parametrize('strategy', ['M2', 'M3'])
def test_default_khop_mix_keeps_budget_and_can_select_outside_neighborhood(strategy, monkeypatch):
    a = np.zeros((5, 5))
    labels = np.array([1, 1, 0, 1, 0])
    cfg = MaskingConfig(strategy=strategy, k=0, max_seeds=1, budget_mode='fixed_budget')
    monkeypatch.setattr('masking.strategies.choose', lambda *args: np.arange(5))
    masker = Masker(cfg)
    rng = np.random.default_rng(12)
    uniform_count = 0
    outside_count = 0
    for _ in range(400):
        removal, _, data = masker.sample(a, labels, np.ones(5, bool), 2/3, rng)
        assert removal.sum() == data['K'] == 1
        assert not removal[labels == 0].any()
        if data['khop_uniform']:
            uniform_count += 1
            outside_count += int(not removal[0])
        else:
            assert removal[0]
    assert 20 < uniform_count < 65
    assert outside_count > 0


@pytest.mark.parametrize('selection', ['weighted', 'topk'])
def test_default_mix_gives_zero_score_nodes_a_chance(selection):
    cfg = MaskingConfig(selection=selection)
    ids = np.arange(2)
    rng = np.random.default_rng(33)
    # With scores [1, 0], uniform mixing supplies about 5% to the second node.
    picked_low_score = sum(choose(ids, [1., 0.], 1, rng, cfg)[0] == 1 for _ in range(2000))
    assert 65 < picked_low_score < 140


@pytest.mark.parametrize('laplacian', ['combinatorial', 'random_walk_column', 'symmetric'])
def test_diffusion_oracle(laplacian):
    a = sparse.csr_matrix(graph(5, [(0, 1), (1, 2), (1, 3)]))
    h = np.array([1., 0, 0, 0, 0])
    degree = np.asarray(a.sum(1)).ravel()
    if laplacian == 'combinatorial':
        L = np.diag(degree) - a.toarray()
    elif laplacian == 'random_walk_column':
        inv = np.divide(1., degree, out=np.zeros(5), where=degree > 0)
        L = np.diag(degree > 0) - a.T.toarray() @ np.diag(inv)
    else:
        inv = np.divide(1., np.sqrt(degree), out=np.zeros(5), where=degree > 0)
        L = np.diag(degree > 0) - np.diag(inv) @ a.toarray() @ np.diag(inv)
    expected = expm(-L) @ h
    coarse = diffuse(a, h, 1., laplacian, .1)
    fine = diffuse(a, h, 1., laplacian, .005)
    assert np.linalg.norm(fine - expected) < np.linalg.norm(coarse - expected)
    np.testing.assert_allclose(fine, expected, atol=.003)
    assert np.all(fine >= 0) and fine[4] == 0
    if laplacian != 'symmetric':
        assert abs(fine.sum() - 1) < 1e-12
    np.testing.assert_array_equal(diffuse(a, h, 0, laplacian), h)
    isolated = np.array([0., 0, 0, 0, 1])
    np.testing.assert_array_equal(diffuse(a, isolated, 2, laplacian), isolated)


def test_dependency_manual():
    a = sparse.csr_matrix(graph(5, [(0, 2), (1, 2), (0, 3), (1, 4)]))
    x = np.array([1, 1, 0, 0, 0])
    np.testing.assert_allclose(dependency_scores(a, x, 'unique')[:2], [1, 1])
    np.testing.assert_allclose(dependency_scores(a, x, 'dependency')[:2], [1.5, 1.5])
    with pytest.raises(ValueError, match='only for MIS'):
        Masker(MaskingConfig(strategy='M12'), task='mvc')
    with pytest.raises(ValueError):
        Masker(MaskingConfig(strategy='M1'), task='tsp')


@pytest.mark.parametrize('method', ['pagerank', 'betweenness'])
def test_centrality_and_cache(method):
    a = sparse.csr_matrix(graph(5, [(0, i) for i in range(1, 5)]))
    cfg = MaskingConfig(strategy='M6', centrality=method)
    values, converged = centrality_scores(a, cfg, np.random.default_rng(1))
    assert converged and np.isfinite(values).all() and values[0] > max(values[1:])
    path = sparse.csr_matrix(graph(5, [(i, i + 1) for i in range(4)]))
    values, _ = centrality_scores(path, cfg, np.random.default_rng(1))
    assert values[2] > values[0]
    masker = Masker(cfg)
    args = (a, np.array([0, 1, 1, 1, 1]), np.ones(5, bool), 0.)
    assert not masker.sample(*args, np.random.default_rng(1))[2]['cache_hit']
    assert masker.sample(*args, np.random.default_rng(2))[2]['cache_hit']
    other = sparse.csr_matrix(np.zeros((5, 5)))
    assert not masker.sample(other, args[1], args[2], 0, np.random.default_rng(1))[2]['cache_hit']
    disconnected = sparse.block_diag([a, np.zeros((2, 2))]).tocsr()
    values, _ = centrality_scores(disconnected, cfg, np.random.default_rng(1))
    assert np.isfinite(values).all()


def test_sampled_brandes_and_nonconvergence():
    a = sparse.csr_matrix(graph(7, [(i, i+1) for i in range(6)]))
    cfg = MaskingConfig(strategy='M6', centrality='betweenness', exact_threshold=2, sampled_sources=3)
    one = centrality_scores(a, cfg, np.random.default_rng(2))[0]
    two = centrality_scores(a, cfg, np.random.default_rng(2))[0]
    np.testing.assert_array_equal(one, two)
    with pytest.warns(RuntimeWarning):
        _, converged = centrality_scores(a, replace(cfg, centrality='pagerank', max_iter=1), np.random.default_rng(2))
    assert not converged


@pytest.mark.parametrize('p', [0., .2, .5, .8, 1.])
def test_curriculum(p):
    cfg = MaskingConfig(strategy='M1', curriculum=True)
    probs = curriculum_probabilities(cfg, p)
    assert probs['degree'] == pytest.approx(np.clip((p - .2) / .6, 0, 1))
    m16 = curriculum_probabilities(replace(cfg, strategy='uncertainty_heat'), p)
    if p <= .2:
        assert m16['random'] == 1
    elif p == .5:
        assert m16['random_heat'] == 1
    elif p >= .8:
        assert m16['uncertainty_heat'] == 1


def test_curriculum_budget_once_and_lazy_probe():
    x, a, valid = np.ones((2, 5)), np.zeros((2, 5, 5)), np.ones((2, 5), bool)
    calls = []
    def probe(b, current, retention, rng):
        calls.append(b)
        return dict(scores=np.ones(5), reliable=np.ones(5, bool))
    for strategy in ['M1', 'M16']:
        cfg = MaskingConfig(strategy=strategy, curriculum=True)
        mask, _, d = Masker(cfg).sample(a, x, valid, .5, np.random.default_rng(1), 0, probe=probe)
        baseline = Masker(replace(cfg, strategy='random', curriculum=False)).sample(a, x, valid, .5, np.random.default_rng(1), 0)
        np.testing.assert_array_equal(mask, baseline[0])
        assert [v['K'] for v in d] == [v['K'] for v in baseline[2]]
    assert calls == []


def test_uncertainty_filter_neutral_fallback():
    cfg = MaskingConfig(strategy='M14', probe_retention=1, budget_mode='fixed_budget')
    def probe(b, current, retention, rng):
        return dict(scores=np.array([1., 10., .2]), reliable=np.ones(3, bool))
    _, _, d = Masker(cfg).sample(np.zeros((3, 3)), np.ones(3), np.ones(3, bool), .5,
                                  np.random.default_rng(1), probe=probe)
    assert d['reliable_count'] == 0 and d['score_min'] == d['score_max'] == 1
    cfg = replace(cfg, probe_retention=0)
    def forced(b, current, retention, rng):
        return dict(scores=np.array([.2, 100., .8]), reliable=np.ones(3, bool), forced=np.array([0, 1, 0], bool))
    _, _, d = Masker(cfg).sample(np.zeros((3, 3)), np.ones(3), np.ones(3, bool), .5,
                                  np.random.default_rng(1), probe=forced)
    assert d['forced_count'] == 1 and d['reliable_count'] == 2 and d['score_mean'] == pytest.approx(.5)


def test_heat_shared_core_and_seed_preference():
    cfg = MaskingConfig(strategy='M4', tau=0, budget_mode='fixed_budget', selection='topk', uniform_mix=1)
    a, x, valid = np.zeros((3, 3)), np.ones(3), np.ones(3, bool)
    # Equal, reliable entropy makes M16 seed selection identical to random M4.
    scores = dict(scores=np.ones(3), reliable=valid)
    for seed in range(20):
        m4 = Masker(cfg).sample(a, x, valid, 2/3, np.random.default_rng(seed))
        m16 = Masker(replace(cfg, strategy='uncertainty_heat')).sample(a, x, valid, 2/3, np.random.default_rng(seed), model_scores=scores)
        np.testing.assert_array_equal(m4[0], m16[0])
    scores['scores'] = np.array([100., .01, .01])
    rng = np.random.default_rng(1)
    masker = Masker(replace(cfg, strategy='uncertainty_heat'))
    assert sum(masker.sample(a, x, valid, 2/3, rng, model_scores=scores)[0][0] for _ in range(100)) > 90


def test_config_roundtrip_and_errors(tmp_path):
    cfg = MaskingConfig(strategy='M4', curriculum=True, parameter_ramp=True)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg.to_dict()))
    assert MaskingConfig.from_json(path) == cfg
    for kw in [dict(centrality='eigenvector'), dict(dt_max=0), dict(strategy='M18'), dict(alpha=-1), dict(k=-1)]:
        with pytest.raises(ValueError):
            MaskingConfig(**kw)
    masker = Masker(MaskingConfig(strategy='M1'))
    with pytest.raises(ValueError, match='independent'):
        masker.sample(graph(2, [(0, 1)]), [1, 1], [1, 1], .5, np.random.default_rng(0))


def test_alpha_zero_and_ramp():
    cfg = MaskingConfig(strategy='M1', degree_alpha=0, budget_mode='fixed_budget', curriculum=True,
                        parameter_ramp=True, ramp_parameter='degree_alpha', ramp_start=0, ramp_end=2)
    a = graph(4, [(0, 2), (0, 3), (1, 2)])
    _, _, d = Masker(cfg).sample(a, [1, 1, 0, 0], [1]*4, .5, np.random.default_rng(1), 1.)
    assert d['alpha'] == 2


def test_curriculum_draws_budget_once_per_graph():
    class CountingRNG:
        def __init__(self):
            self.base, self.calls = np.random.default_rng(8), 0
        def binomial(self, *args, **kwargs):
            self.calls += 1
            return self.base.binomial(*args, **kwargs)
        def __getattr__(self, name):
            return getattr(self.base, name)
    for strategy in ['M1', 'M16']:
        rng = CountingRNG()
        cfg = MaskingConfig(strategy=strategy, curriculum=True)
        x = np.ones((3, 4))
        Masker(cfg).sample(np.zeros((3, 4, 4)), x, np.ones_like(x, bool), .5, rng, .65)
        assert rng.calls == 3


def test_heat_degree_seed_shared_implementation():
    from unittest.mock import patch
    from masking.strategies import choose as original_choose
    a = graph(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
    x = np.array([1, 0, 1, 0, 1])
    cfg = MaskingConfig(strategy='M4', budget_mode='fixed_budget')
    def fixed_seed(ids, scores, count, rng, config, alpha=None):
        return np.array([1]) if count == 1 and len(ids) == 5 else original_choose(ids, scores, count, rng, config, alpha)
    with patch('masking.strategies.choose', side_effect=fixed_seed):
        m4 = Masker(cfg).sample(a, x, np.ones(5, bool), 1/3, np.random.default_rng(4))
        m5 = Masker(replace(cfg, strategy='degree_heat')).sample(a, x, np.ones(5, bool), 1/3, np.random.default_rng(4))
    np.testing.assert_array_equal(m4[0], m5[0])
    assert m4[2]['score_mean'] == m5[2]['score_mean']


def test_invalid_config_finite_and_integer_validation():
    for kw in [dict(dt_max=float('nan')), dict(tau_max=float('inf')), dict(num_seeds=1.5), dict(max_seeds=2.5)]:
        with pytest.raises(ValueError):
            MaskingConfig(**kw)


def test_zero_dependency_falls_back_uniform():
    masker = Masker(MaskingConfig(strategy='M12', budget_mode='fixed_budget'))
    m, _, d = masker.sample(np.zeros((4, 4)), np.ones(4), np.ones(4, bool), .5, np.random.default_rng(2))
    assert m.sum() == d['fallback'] == 2
