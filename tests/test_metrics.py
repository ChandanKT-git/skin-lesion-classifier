import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from ml.config import CLASSES
from ml.metrics import M, paired_bootstrap, summary


def _preds(seed: int = 0, n: int = 400, acc: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, M, n)
    p = np.where(rng.random(n) < acc, y, rng.integers(0, M, n))
    return y, p


def test_bma_matches_sklearn() -> None:
    y, p = _preds()
    s = summary(y, p)
    assert np.isclose(s["bma"], balanced_accuracy_score(y, p))
    assert np.isclose(s["f1"], f1_score(y, p, average="macro"))
    rec = recall_score(y, p, average=None)
    assert np.allclose([s[f"recall_{c}"] for c in CLASSES], rec)


def test_specificity_known() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])  # class0: tn=2 fp=0 -> 1; class1: tn=1 fp=1 -> .5; others: 1
    assert np.isclose(summary(y, p)["specificity"], (1 + 0.5 + 6) / 8)


def test_bootstrap_verdicts() -> None:
    y, p = _preds()
    same = paired_bootstrap(y, p, p, iters=200)
    assert all(v["verdict"] == "NOT_RESOLVED" and v["delta"] == 0 for v in same.values())
    better = paired_bootstrap(y, p, y, iters=200)
    assert better["BMA"]["verdict"] == "IMPROVED"
    assert paired_bootstrap(y, y, p, iters=200)["BMA"]["verdict"] == "DEGRADED"
