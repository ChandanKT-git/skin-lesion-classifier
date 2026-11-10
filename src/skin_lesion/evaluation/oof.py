from typing import Any, Callable, Dict

import pandas as pd


class OOFEvaluator:
    def compute_metrics(self, labels, probs):
        raise NotImplementedError

    def compute_bootstrap_ci(
        self, df: pd.DataFrame, metric_func: Callable, n_iter: int = 1000
    ) -> Dict[str, Any]:
        raise NotImplementedError
