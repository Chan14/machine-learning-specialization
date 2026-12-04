"""K-means clustering with k-means++ seeding and Lloyd's algorithm (NumPy only).

Shapes used throughout:
    m : number of samples
    n : number of features
    K : number of clusters

Design choices:
    - K is passed explicitly and enforced: the initial centroids must have
      exactly K rows.
    - Distances are squared distances. sqrt is monotonic, so the nearest
      centroid is the same with or without it, and the cost uses squares anyway.
    - An empty cluster keeps its previous centroid (it never becomes nan).
    - The cost is the MEAN squared distance. scikit-learn's `inertia_` is the
      SUM, so inertia_ == cost * m for the same clustering.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _check_int_in_range(name: str, value, upper: int | None = None) -> int:
    """Return `value` as an int if it is an integer with 1 <= value <= upper.

    bool is rejected explicitly because bool is a subclass of int in Python.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer. Got {name}={value!r}.")
    if value < 1 or (upper is not None and value > upper):
        bound = f"1 <= {name} <= {upper}" if upper is not None else f"{name} >= 1"
        raise ValueError(f"{name} must satisfy {bound}. Got {name}={value!r}.")
    return int(value)


def _check_data(X: ArrayLike) -> NDArray[np.float64]:
    """Return X as a float array after checking it is 2D, non-empty and finite."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"X must be a non-empty 2D array. Got shape={X.shape}.")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values (no nan or inf).")
    return X


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def assign(X: NDArray, mus: NDArray) -> NDArray[np.intp]:
    """Return the index of the nearest centroid for every sample, shape (m,).

    Builds an (m, K, n) intermediate array, so memory grows as m * K * n.
    Fine for teaching-sized data; large-scale code expands
    ||x - mu||^2 = ||x||^2 - 2 x.mu + ||mu||^2 to avoid it.
    """
    # (m, 1, n) - (1, K, n) -> (m, K, n); sum over features -> (m, K)
    d2 = ((X[:, None, :] - mus[None, :, :]) ** 2).sum(axis=-1)
    return d2.argmin(axis=1)


def centroids_from_labels(
    X: NDArray, labels: NDArray, K: int, fallback: NDArray | None = None
) -> NDArray[np.float64]:
    """Return the mean of each cluster's points, shape (K, n).

    Parameters
    ----------
    X : ndarray of shape (m, n)
    labels : ndarray of shape (m,)
        Cluster index of each sample, values in 0..K-1.
    K : int
        Number of clusters.
    fallback : ndarray of shape (K, n), optional
        Centroids to use for clusters with no points. If None, an empty
        cluster's row is all zeros, so pass a fallback whenever a cluster
        can be empty.
    """
    onehot = (labels[:, None] == np.arange(K)).astype(float)  # (m, K)
    counts = onehot.sum(axis=0)  # (K,)
    sums = onehot.T @ X  # (K, n)
    mus = sums / np.maximum(counts, 1)[:, None]  # no 0/0
    if fallback is not None:
        mus = np.where(counts[:, None] > 0, mus, fallback)  # empty keeps old
    return mus


def mean_sq_distance(X: NDArray, mus: NDArray, labels: NDArray) -> float:
    """Return the k-means cost: mean squared distance from each point to its centroid."""
    return float(((X - mus[labels]) ** 2).sum(axis=1).mean())


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def kpp(X: ArrayLike, K: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Choose K initial centroids from the data with k-means++.

    The first centroid is a uniformly random point. Each next centroid is a
    point sampled with probability proportional to D2[i], the squared distance
    from point i to its nearest centroid chosen so far.

    Invariant: D2[i] always holds point i's squared distance to its NEAREST
    chosen centroid. Adding a centroid only needs one np.minimum, because
    min(c_1, ..., c_t, c_new) = min(min(c_1, ..., c_t), c_new).

    Raises
    ------
    ValueError
        If X is invalid, if K is not an integer in 1 <= K <= m, or if the
        data has fewer than K distinct points.
    """
    X = _check_data(X)
    m = X.shape[0]
    K = _check_int_in_range("K", K, upper=m)

    idx = [int(rng.integers(m))]
    D2 = ((X - X[idx[0]]) ** 2).sum(axis=1)  # (m,)
    for _ in range(K - 1):
        total = D2.sum()
        if total == 0:
            raise ValueError(
                f"Fewer than K={K} distinct points: every point already "
                f"coincides with one of the {len(idx)} centroids chosen."
            )
        j = int(rng.choice(m, p=D2 / total))
        idx.append(j)
        D2 = np.minimum(D2, ((X - X[j]) ** 2).sum(axis=1))
    return X[idx].copy()


# ---------------------------------------------------------------------------
# Lloyd's algorithm
# ---------------------------------------------------------------------------


def lloyd(
    X: ArrayLike, mu: ArrayLike, K: int, max_iters: int = 100
) -> tuple[NDArray[np.float64], NDArray[np.intp], float, int]:
    """Run Lloyd's algorithm from the given initial centroids.

    Each iteration assigns every point to its nearest centroid, stops if no
    assignment changed, and otherwise moves each centroid to the mean of its
    points.

    Empty clusters: if a cluster gets no points, its centroid stays where it
    was, and the cluster may stay empty.

    If the loop stops because it reached `max_iters`, the last step was an
    update, so a returned label may not be the index of the nearest returned
    centroid. When it stops by convergence, both hold: each centroid is the
    mean of its points, and each point's label is its nearest centroid.

    Parameters
    ----------
    X : array_like of shape (m, n)
        Data, finite.
    mu : array_like of shape (K, n)
        Initial centroids, finite.
    K : int
        Number of clusters, 1 <= K <= m. Must match mu.shape[0].
    max_iters : int, default=100
        Maximum number of iterations, >= 1.

    Returns
    -------
    mus : ndarray of shape (K, n)
        Final centroids.
    labels : ndarray of shape (m,)
        Cluster index of each sample.
    cost : float
        Mean squared distance from each point to its assigned centroid.
    n_iters : int
        Iterations run, counting the final pass that confirmed convergence.

    Raises
    ------
    ValueError
        If X is not a non-empty finite 2D array, if K is not an integer in
        1 <= K <= m, if mu does not have shape (K, n) or is not finite, or if
        max_iters is not an integer >= 1. bool is rejected for K and max_iters.
    """
    X = _check_data(X)
    m, n = X.shape
    K = _check_int_in_range("K", K, upper=m)
    max_iters = _check_int_in_range("max_iters", max_iters)

    mus = np.array(mu, dtype=float)  # always a copy; caller's array is untouched
    if mus.shape != (K, n) or not np.isfinite(mus).all():
        raise ValueError(
            f"mu must have shape {(K, n)} and finite values. Got shape={mus.shape}."
        )

    labels_old = None
    n_iters = 0
    # n_iters is read after the loop (it's returned), so B007 is a false positive here.
    for n_iters in range(1, max_iters + 1):  # noqa: B007
        labels = assign(X, mus)
        if labels_old is not None and np.array_equal(labels, labels_old):
            break  # fixed point: mus already = means of labels
        labels_old = labels
        mus = centroids_from_labels(X, labels, K, fallback=mus)

    return mus, labels, mean_sq_distance(X, mus, labels), n_iters


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_clusters(
    X: NDArray,
    labels: NDArray,
    true_mus: NDArray | None = None,
    mus: NDArray | None = None,
    ax: plt.Axes | None = None,
    title: str = "Clusters",
) -> plt.Axes:
    """Scatter the data colored by label, with optional true means and centroids.

    Pass `ax` to draw into an existing panel (e.g. one cell of a subplot grid).
    Returns the Axes so the caller can add to it, save it or show it.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(X[:, 0], X[:, 1], s=12, alpha=0.7, c=labels, label="data points")
    if true_mus is not None:
        ax.scatter(
            true_mus[:, 0], true_mus[:, 1], marker="x", s=80, c="r", label="true means"
        )
    if mus is not None:
        ax.scatter(
            mus[:, 0],
            mus[:, 1],
            marker="o",
            s=80,
            facecolors="none",
            edgecolors="g",
            linewidths=2,
            label="centroids",
        )
    ax.set_aspect("equal")  # both axes are data: keep units honest
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(title)
    ax.legend()
    return ax


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def main() -> None:
    from sklearn.datasets import make_blobs  # demo-only; keeps the library import light

    K = 3
    centers = np.array([[2.0, 4.0], [10.0, -2.0], [12.0, 6.0]])
    X, true_labels = make_blobs(
        n_samples=[15, 15, 15],
        centers=centers,
        cluster_std=[1.1, 1.1, 0.5],
        random_state=42,
    )
    true_mus = centroids_from_labels(X, true_labels, K)
    rng = np.random.default_rng(0)

    seeds = kpp(X, K, rng)
    mus, labels, cost, n_iters = lloyd(X, seeds, K)

    bad_seeds = seeds.copy()
    bad_seeds[2] = [100.0, 100.0]  # far from all points: cluster 2 starts empty
    mus_bad, labels_bad, cost_bad, _ = lloyd(X, bad_seeds, K)

    with np.printoptions(precision=3, suppress=True):
        print(
            f"k-means++ : cost={cost:.4f}, iters={n_iters}, "
            f"counts={np.bincount(labels, minlength=K)}"
        )
        print(mus)
        print(
            f"bad seeds : cost={cost_bad:.4f}, "
            f"counts={np.bincount(labels_bad, minlength=K)}"
        )
        print(mus_bad)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
    plot_clusters(X, labels, true_mus, mus, ax=ax1, title="k-means++ seeds")
    plot_clusters(
        X,
        labels_bad,
        true_mus,
        mus_bad,
        ax=ax2,
        title="One seed far away (empty cluster)",
    )
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
