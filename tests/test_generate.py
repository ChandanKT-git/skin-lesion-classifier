import numpy as np

from ml.generate import plan, syn_counts


def test_count_formula() -> None:
    labels = np.repeat(np.arange(8), [50, 20, 10, 5, 5, 3, 2, 1])
    assert list(syn_counts(labels, None)) == [0, 30, 40, 45, 45, 47, 48, 49]
    assert list(syn_counts(labels, 40)) == [0, 30, 40, 40, 40, 40, 40, 40]


def test_plan_uses_same_class_backgrounds_cycled() -> None:
    labels = np.repeat(np.arange(8), [6, 2, 1, 1, 1, 1, 1, 1])
    idx = np.arange(100, 100 + len(labels))
    src, ys = plan(idx, labels, syn_counts(labels, None))
    assert len(src) == len(ys) == 4 + 5 * 6
    assert np.all(labels[src - 100] == ys)
    assert list(src[ys == 1]) == [106, 107, 106, 107]
