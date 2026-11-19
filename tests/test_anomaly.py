import numpy as np

from ml.anomaly import class_scores, eq4_weights, keep_lowest


def test_eq4_weights_formula() -> None:
    a = np.array([1.0, 2.0, 3.0, 10.0])
    assert np.allclose(eq4_weights(a, "none"), 1 / np.exp(np.abs(np.median(a) - a)))
    z = a / a.std()
    assert np.allclose(eq4_weights(a, "std"), 1 / np.exp(np.abs(np.median(z) - z)))


def test_keep_lowest_floor_and_nested() -> None:
    rng = np.random.default_rng(0)
    labels = np.repeat([1, 2], [7, 10])
    scores = rng.random(17)
    prev: set[int] = set()
    for g in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        k = keep_lowest(scores, labels, g)
        for c, n in ((1, 7), (2, 10)):
            kc = k[labels[k] == c]
            assert len(kc) == int(np.floor(g * n + 1e-9))
            rest = np.setdiff1d(np.flatnonzero(labels == c), kc)
            assert len(kc) == 0 or len(rest) == 0 or scores[kc].max() <= scores[rest].min()
        assert prev <= set(k)  # nested subsets
        prev = set(k)


def test_class_scores_outlier_higher() -> None:
    rng = np.random.default_rng(0)
    fit = rng.normal(size=(200, 4))
    y = np.zeros(200, int)
    s = class_scores(fit, y, np.array([[0.0] * 4, [8.0] * 4]), np.array([0, 0]))
    assert s[1] > s[0]
