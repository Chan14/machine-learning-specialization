"""Tests for kmeans.py: k-means++ seeding and Lloyd's algorithm.

Run from this folder with:  pytest -v test_kmeans.py

What the tests rely on:
    - Data comes from make_blobs with fixed seeds, so every run is reproducible.
    - The "blobs" fixture has three well-separated clusters. On data like this
      any sensible start ends at the same clustering, which is what lets us
      demand an exact match against scikit-learn even when it seeds itself.
      On overlapping clusters that would not hold, and those tests would
      have to compare costs or scores instead of exact results.

Tolerances:
    - Same start, same algorithm: results differ only by floating-point
      rounding (sums done in a different order), so rtol=1e-9 is tight
      but safe.
    - Our cost is the MEAN squared distance; scikit-learn's inertia_ is the
      SUM, so we compare cost * m with inertia_.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, silhouette_score

from mlspec.clustering.kmeans import (
    assign,
    centroids_from_labels,
    kpp,
    lloyd,
    mean_sq_distance,
)

K = 3
SEED = 42
RTOL = 1e-9


# ---------------------------------------------------------------------------
# Fixtures: shared inputs, built fresh for every test that asks for them
# ---------------------------------------------------------------------------


@pytest.fixture
def blobs():
    """Three well-separated 2D blobs, 15 points each, plus their true labels."""
    X, y = make_blobs(
        n_samples=[15, 15, 15],
        centers=np.array([[2.0, 4.0], [10.0, -2.0], [12.0, 6.0]]),
        cluster_std=[1.1, 1.1, 0.5],
        random_state=SEED,
    )
    return X, y


@pytest.fixture
def seeds(blobs):
    X, _ = blobs
    return kpp(X, K, np.random.default_rng(SEED))


@pytest.fixture
def ours(blobs, seeds):
    """Our full run: (mus, labels, cost, n_iters)."""
    X, _ = blobs
    return lloyd(X, seeds, K)


def sort_rows(c):
    """Rows ordered by column 0, ties broken by column 1."""
    return c[np.lexsort(c.T[::-1])]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def test_assign_picks_nearest_centroid():
    X = np.array([[0.0, 0.0], [10.0, 0.0], [4.0, 0.0], [6.0, 0.0]])
    mus = np.array([[0.0, 0.0], [10.0, 0.0]])
    np.testing.assert_array_equal(assign(X, mus), [0, 1, 0, 1])


def test_assign_tie_goes_to_lower_index():
    X = np.array([[5.0, 0.0]])  # exactly halfway
    mus = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert assign(X, mus)[0] == 0


def test_centroids_from_labels_are_cluster_means():
    X = np.array([[0.0, 0.0], [2.0, 2.0], [10.0, 10.0]])
    labels = np.array([0, 0, 1])
    np.testing.assert_allclose(
        centroids_from_labels(X, labels, 2), [[1.0, 1.0], [10.0, 10.0]]
    )


def test_empty_cluster_keeps_fallback_centroid():
    X = np.array([[0.0, 0.0], [2.0, 2.0]])
    labels = np.array([0, 0])  # cluster 1 gets no points
    fallback = np.array([[9.0, 9.0], [7.0, 7.0]])
    mus = centroids_from_labels(X, labels, 2, fallback=fallback)
    np.testing.assert_allclose(mus, [[1.0, 1.0], [7.0, 7.0]])
    assert np.isfinite(mus).all()


def test_mean_sq_distance_by_hand():
    X = np.array([[0.0, 0.0], [2.0, 0.0]])
    mus = np.array([[1.0, 0.0]])
    labels = np.array([0, 0])
    assert mean_sq_distance(X, mus, labels) == pytest.approx(1.0)  # (1 + 1) / 2


# ---------------------------------------------------------------------------
# k-means++ seeding
# ---------------------------------------------------------------------------


def test_kpp_returns_K_distinct_data_points(blobs, seeds):
    X, _ = blobs
    assert seeds.shape == (K, X.shape[1])
    is_data_point = (seeds[:, None, :] == X[None, :, :]).all(axis=-1).any(axis=1)
    assert is_data_point.all()
    assert len(np.unique(seeds, axis=0)) == K


def test_kpp_is_reproducible_with_same_seed(blobs):
    X, _ = blobs
    a = kpp(X, K, np.random.default_rng(SEED))
    b = kpp(X, K, np.random.default_rng(SEED))
    np.testing.assert_array_equal(a, b)


def test_kpp_returns_a_copy_not_a_view(blobs, seeds):
    X, _ = blobs
    X_before = X.copy()
    seeds[0] = 999.0  # must not write into X
    np.testing.assert_array_equal(X, X_before)


def test_kpp_rejects_too_few_distinct_points():
    X = np.zeros((5, 2))  # 5 points, 1 distinct
    with pytest.raises(ValueError, match="distinct"):
        kpp(X, 2, np.random.default_rng(0))


# ---------------------------------------------------------------------------
# Lloyd's algorithm: properties of a converged result
# ---------------------------------------------------------------------------


def test_converged_labels_are_nearest_centroid(blobs, ours):
    X, _ = blobs
    mus, labels, _, _ = ours
    np.testing.assert_array_equal(labels, assign(X, mus))


def test_converged_centroids_are_cluster_means(blobs, ours):
    X, _ = blobs
    mus, labels, _, _ = ours
    np.testing.assert_allclose(mus, centroids_from_labels(X, labels, K), rtol=RTOL)


def test_restart_from_result_is_a_fixed_point(blobs, ours):
    """Starting from a converged answer must return the same answer at once."""
    X, _ = blobs
    mus, labels, cost, _ = ours
    mus2, labels2, cost2, n_iters2 = lloyd(X, mus, K)
    np.testing.assert_allclose(mus2, mus, rtol=RTOL)
    np.testing.assert_array_equal(labels2, labels)
    assert math.isclose(cost2, cost, rel_tol=RTOL)
    assert n_iters2 == 2  # one pass to assign + update, one to confirm


def test_lloyd_does_not_modify_initial_centroids(blobs, seeds):
    X, _ = blobs
    seeds_before = seeds.copy()
    lloyd(X, seeds, K)
    np.testing.assert_array_equal(seeds, seeds_before)


def test_empty_cluster_stays_finite(blobs, seeds):
    X, _ = blobs
    bad = seeds.copy()
    bad[2] = [100.0, 100.0]  # no point is closest to it
    mus, labels, cost, _ = lloyd(X, bad, K)
    assert np.isfinite(mus).all() and math.isfinite(cost)
    np.testing.assert_allclose(mus[2], [100.0, 100.0])
    assert np.bincount(labels, minlength=K)[2] == 0


def test_bad_start_costs_more_than_good_start(blobs, seeds, ours):
    X, _ = blobs
    bad = seeds.copy()
    bad[2] = [100.0, 100.0]
    _, _, cost_bad, _ = lloyd(X, bad, K)
    assert cost_bad > ours[2]


# ---------------------------------------------------------------------------
# Lloyd's algorithm: input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "X, mu, k, max_iters, match",
    [
        (np.zeros(5), np.zeros((1, 1)), 1, 10, "2D"),
        (np.empty((0, 2)), np.zeros((1, 2)), 1, 10, "non-empty"),
        (np.array([[np.nan, 0.0]]), np.zeros((1, 2)), 1, 10, "finite"),
        (np.zeros((4, 2)), np.zeros((1, 2)), True, 10, "integer"),
        (np.zeros((4, 2)), np.zeros((5, 2)), 5, 10, "K"),
        (np.zeros((4, 2)), np.zeros((2, 2)), 3, 10, "shape"),
        (np.zeros((4, 2)), np.zeros((2, 2)), 2, 0, "max_iters"),
    ],
    ids=["1D X", "empty X", "nan in X", "bool K", "K > m", "mu shape", "max_iters 0"],
)
def test_lloyd_rejects_bad_input(X, mu, k, max_iters, match):
    with pytest.raises(ValueError, match=match):
        lloyd(X, mu, k, max_iters)


# ---------------------------------------------------------------------------
# Agreement with scikit-learn
# ---------------------------------------------------------------------------


def test_matches_sklearn_from_same_start(blobs, seeds, ours):
    """Same starting centroids -> same fixed point, cluster for cluster."""
    X, _ = blobs
    mus, labels, cost, _ = ours
    km = KMeans(n_clusters=K, init=seeds, n_init=1).fit(X)
    np.testing.assert_allclose(mus, km.cluster_centers_, rtol=RTOL)  # no sorting
    np.testing.assert_array_equal(labels, km.labels_)
    assert math.isclose(cost * len(X), km.inertia_, rel_tol=RTOL)  # mean vs sum


def test_matches_sklearn_own_seeding_on_separated_blobs(blobs, ours):
    """Different starts; equal only because the blobs are well separated."""
    X, _ = blobs
    mus, labels, cost, _ = ours
    km = KMeans(n_clusters=K, init="k-means++", n_init=1, random_state=SEED).fit(X)
    np.testing.assert_allclose(
        sort_rows(mus), sort_rows(km.cluster_centers_), rtol=RTOL
    )
    assert adjusted_rand_score(labels, km.labels_) == 1.0  # same groups, any numbering
    assert math.isclose(cost * len(X), km.inertia_, rel_tol=RTOL)


def test_recovers_true_blobs(blobs, ours):
    _, y = blobs
    assert adjusted_rand_score(y, ours[1]) == 1.0


# ---------------------------------------------------------------------------
# Silhouette: properties, not one magic number
# ---------------------------------------------------------------------------


def test_silhouette_ignores_label_numbering(blobs, ours):
    """Silhouette depends only on which points are together, not on the names."""
    X, _ = blobs
    labels = ours[1]
    renamed = np.array([2, 0, 1])[labels]  # 0->2, 1->0, 2->1
    assert silhouette_score(X, renamed) == pytest.approx(silhouette_score(X, labels))


def test_good_clustering_has_higher_silhouette_than_bad(blobs, seeds, ours):
    X, _ = blobs
    bad = seeds.copy()
    bad[2] = [100.0, 100.0]  # two blobs end up merged
    _, labels_bad, _, _ = lloyd(X, bad, K)
    assert silhouette_score(X, ours[1]) > silhouette_score(X, labels_bad)
