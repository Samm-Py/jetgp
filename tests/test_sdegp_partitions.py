"""SDEGP partitions: tree-structured sliced likelihood, balanced k-means, slicing, callables."""
import numpy as np
import pytest

from jetgp.sdegp import sliced_partition as sp


def _data(N=37, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((N, d))
    w = np.linspace(1.0, 3.0, d)
    y = np.sin(X @ w)
    G = np.cos(X @ w)[:, None] * w
    return X, y, G


def _is_spanning_tree(edges, m):
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            return False
        parent[ri] = rj
    return len(edges) == m - 1


def test_slice_partition_is_the_papers_chain():
    X, y, G = _data()
    m = 6
    out = sp.build_sliced_submodels(X, y, G, m, partition="slice")
    weights, slice_dim, groups, edges = out[4], out[5], out[6], out[7]
    assert edges == [(i, i + 1) for i in range(m - 1)]
    np.testing.assert_array_equal(weights, [1.0] * (m - 1) + [-1.0] * (m - 2))
    assert slice_dim == int(np.argmax(np.mean(G ** 2, axis=0)))
    # pair blocks are adjacent slices, corrections are the interior slices
    func_locs = out[3]
    for i in range(m - 1):
        assert func_locs[i] == sorted(groups[i] + groups[i + 1])
    for k, i in enumerate(range(1, m - 1)):
        assert func_locs[m - 1 + k] == sorted(groups[i])


def test_tree_weights_follow_degrees():
    """A star: three edge blocks (+1) and one correction for the centre (-(3 - 1))."""
    X, y, G = _data(N=20)
    groups = [list(range(0, 5)), list(range(5, 10)), list(range(10, 15)), list(range(15, 20))]
    edges = [(0, 1), (0, 2), (0, 3)]
    out = sp.build_sliced_submodels(X, y, G, 4, partition=lambda X_, G_, m_: (groups, edges))
    np.testing.assert_array_equal(out[4], [1.0, 1.0, 1.0, -2.0])
    assert out[3][-1] == groups[0]
    assert out[3][0] == groups[0] + groups[1]


def test_balanced_kmeans_sizes_cover_and_tree():
    X, y, G = _data(N=37)
    m = 6
    groups, edges = sp.balanced_kmeans_indices(X, G, m)
    assert sorted(len(g) for g in groups) == sorted(sp.balanced_sizes(37, m))
    assert sorted(i for g in groups for i in g) == list(range(37))
    assert _is_spanning_tree(edges, m)


def test_balanced_kmeans_is_deterministic():
    X, y, G = _data()
    assert sp.balanced_kmeans_indices(X, G, 5, seed=3) == sp.balanced_kmeans_indices(X, G, 5, seed=3)


def test_balanced_kmeans_in_1d_gives_contiguous_chain():
    rng = np.random.default_rng(1)
    for N, m in [(10, 5), (23, 4), (40, 7)]:
        X = rng.random((N, 1))
        G = 6 * np.cos(6 * X)
        groups, edges = sp.balanced_kmeans_indices(X, G, m)
        rank = np.empty(N, dtype=int)
        rank[np.argsort(X[:, 0])] = np.arange(N)
        assert all(np.ptp(rank[g]) == len(g) - 1 for g in groups)
        assert edges == [(i, i + 1) for i in range(m - 1)]
        if N % m == 0:
            slices, _ = sp.partition_indices(X, G, m)
            assert groups == [sorted(s) for s in slices]


def test_callable_partition_without_edges_gets_a_tree():
    X, y, G = _data(N=24)
    groups = [list(range(i, 24, 4)) for i in range(4)]
    out = sp.build_sliced_submodels(X, y, G, 4, partition=lambda X_, G_, m_: groups)
    assert out[6] == groups
    assert _is_spanning_tree(out[7], 4)


@pytest.mark.parametrize("groups, edges, match", [
    ([[0, 1, 2], [3, 4]], [(0, 1)], "exactly once"),                        # point 5 missing
    ([[0, 1, 2], [2, 3, 4, 5]], [(0, 1)], "exactly once"),                  # point 2 twice
    ([[0, 1], [2, 3], [4, 5]], [(0, 1)], "edges"),                          # too few edges
    ([[0, 1], [2, 3], [4, 5]], [(0, 1), (1, 0)], "cycle"),                  # not a tree
    ([[0, 1], [], [2, 3, 4, 5]], [(0, 1), (1, 2)], "non-empty"),
])
def test_invalid_partitions_raise(groups, edges, match):
    X, y, G = _data(N=6)
    with pytest.raises(ValueError, match=match):
        sp.build_sliced_submodels(X, y, G, len(groups), partition=lambda *a: (groups, edges))


def test_unknown_partition_name_raises():
    X, y, G = _data()
    with pytest.raises(ValueError, match="partition must be"):
        sp.build_sliced_submodels(X, y, G, 4, partition="kmeans")


def test_sdegp_default_partition_and_normalization():
    """Default is balanced k-means; output normalization counts each point once,
    even when distinct points share a function value."""
    from jetgp.sdegp.sdegp import sdegp
    from sdegp_lists import as_list
    X, _, G = _data(N=24, d=2)
    y = np.round(np.sin(3 * X[:, 0]), 1)          # repeated values at distinct points
    assert len(np.unique(y)) < len(y)
    model = sdegp(X, as_list(y, G), n_order=1, m=4, kernel="SE", kernel_type="anisotropic")
    assert model.partition == "balanced_kmeans" and model.slice_dim is None
    deg = np.bincount(np.ravel(model.partition_edges), minlength=4)
    assert model.num_submodels == len(model.partition_edges) + int((deg > 1).sum())
    np.testing.assert_allclose(np.ravel(model.mu_y)[0], y.mean(), rtol=1e-12)
    np.testing.assert_allclose(np.ravel(model.sigma_y)[0], y.std(), rtol=1e-12)
    nll = model.optimizer.nll_wrapper(np.array([-0.3, -0.3, 0.2, -3.0]))
    assert np.isfinite(nll)


def test_default_restarts_drop_to_one_above_large_n():
    assert sp._default_restarts(100) == 10
    assert sp._default_restarts(sp.LARGE_N) == 10
    assert sp._default_restarts(sp.LARGE_N + 1) == 1


def test_explicit_restart_count_overrides_default():
    X, y, G = _data(N=30)
    a = sp.balanced_kmeans_indices(X, G, 5, n_init=10)
    b = sp.balanced_kmeans_indices(X, G, 5)          # N = 30: default is also 10
    assert a == b
