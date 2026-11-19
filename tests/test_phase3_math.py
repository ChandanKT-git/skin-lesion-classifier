"""Mathematical tests require no image model, weights or ISIC2019 data."""

import numpy as np
import pandas as pd
import pytest

from ml.phase3.aid import aid_table, class_weights
from ml.phase3.density import Gaussian, covariance_factor, normalize_features


def test_exact_aid_formula_and_raw_preservation(tmp_path):
    scores = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    original = scores.copy()
    median, raw, p = class_weights(scores)
    assert median == 2
    np.testing.assert_array_equal(raw, np.exp(-np.array([1.0, 0.0, 0.0, 1.0, 2.0])))
    np.testing.assert_array_equal(scores, original)
    np.testing.assert_allclose(p, raw / raw.sum())
    assert not np.shares_memory(p, raw)
    np.save(tmp_path / "raw.npy", raw)
    np.testing.assert_array_equal(raw, np.load(tmp_path / "raw.npy"))


@pytest.mark.parametrize(
    "scores,median", [([1, 3], 2), ([2], 2), ([1, 2, 5], 2), ([1e308, 1e308], 1e308), ([0, 1e-300], 5e-301)]
)
def test_median_cases(scores, median):
    assert class_weights(np.array(scores))[0] == median


@pytest.mark.parametrize(
    "scores", [[], [np.nan], [np.inf], [-np.inf], [0, 0, 1000], [0, 0, 0, 745], [-1e308, 1e308, 1e308]]
)
def test_aid_invalid_and_underflow(scores):
    with pytest.raises(ValueError):
        class_weights(np.array(scores))


def test_class_median_isolation_and_alignment():
    expected = pd.DataFrame({"image": ["a", "b", "c", "d"], "class": ["MEL", "MEL", "DF", "DF"]})
    scores = expected.assign(raw_score=[1.0, 3.0, 100.0, 100.0])
    weights, stats = aid_table(scores.iloc[::-1], expected)
    assert stats["MEL"]["median"] == 2 and stats["DF"]["median"] == 100
    np.testing.assert_array_equal(weights.raw_AID_weight, [np.exp(-1), np.exp(-1), 1, 1])
    for invalid in (scores.iloc[:-1], pd.concat([scores, scores.iloc[:1]]), scores.assign(**{"class": "NV"})):
        with pytest.raises(ValueError):
            aid_table(invalid, expected)


def test_independent_l2_normalization():
    x = np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32)
    y = normalize_features(x)
    assert y.dtype == np.float64
    np.testing.assert_array_equal(y, [[0.6, 0.8], [0, 1]])
    np.testing.assert_allclose(normalize_features(x * np.array([[2], [7]])), y)


@pytest.mark.parametrize("values", [[[0.0, 0.0]], [[np.nan, 1]], [[np.inf, 1]], [[1e308, 1e308]], []])
def test_invalid_feature_norm(values):
    with pytest.raises(ValueError):
        normalize_features(np.asarray(values))


@pytest.mark.parametrize(
    "cov",
    [np.zeros((2, 2)), np.diag([1.0, -1.0]), np.array([[1.0, 0.2], [0.0, 1.0]]), np.array([[np.nan]]), np.ones((2, 3))],
)
def test_non_spd_rejected(cov):
    with pytest.raises(ValueError):
        covariance_factor(cov)


def test_score_direction_on_normalized_queries():
    cov = np.diag([1.0, 4.0])
    mean = np.array([1.0, 0.0])
    gaussian = Gaussian(mean, cov, covariance_factor(cov), 0.5, 3)
    queries = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    scores = gaussian.score(queries, chunk=1)
    np.testing.assert_allclose(scores, [0, np.sqrt(1.25), 2])
    assert scores[0] < scores[1] < scores[2]
    for i, query in enumerate(queries):
        diff = query - mean
        assert scores[i] == pytest.approx(np.sqrt(diff @ np.linalg.inv(cov) @ diff))


def test_high_dimension_low_count_density_and_roundtrip(tmp_path):
    values = np.random.default_rng(1).normal(size=(5, 30))
    density = Gaussian.fit(values)
    assert 0 <= density.shrinkage <= 1
    assert np.linalg.eigvalsh(density.covariance).min() > 0
    np.testing.assert_allclose(density.cholesky @ density.cholesky.T, density.covariance, rtol=1e-10, atol=1e-12)
    expected = density.score(values)
    density.save(tmp_path / "density.npz")
    loaded = Gaussian.load(tmp_path / "density.npz")
    np.testing.assert_array_equal(loaded.score(values), expected)
    np.testing.assert_allclose(expected, np.concatenate([loaded.score(row[None]) for row in values]))
    with pytest.raises(ValueError):
        loaded.score(np.ones((1, 3)))


@pytest.mark.parametrize("x", [np.ones((1, 3)), np.ones((3, 3)), np.zeros((3, 3))])
def test_degenerate_density_rejected(x):
    with pytest.raises(ValueError):
        Gaussian.fit(x)
