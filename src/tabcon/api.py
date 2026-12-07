"""Small inference interface for the paper-selected TabCon model."""

from pathlib import Path
import numpy as np
from tabcon.models.epihead import EpiRegressorBatch
from tabcon.inference import TabConPredictor, SystemSpec


class TabConRegressor:
    """Confidence intervals for E[Y|X], with task-level routing over a query set.

    Call fit() to store the context, then predict_interval() on a complete query
    set. The paper evaluator fits the frozen backbone when predictions begin.
    Changing the query set may change the shared routing weights.
    """

    def __init__(
        self,
        checkpoint_dir="checkpoints",
        *,
        device="cuda",
        n_estimators=8,
        random_state=0,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._context = None
        self._evaluator = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if X.ndim != 2 or y.shape != (len(X),) or len(X) < 2:
            raise ValueError(
                "X must be a two-dimensional context and y a matching vector (at least two rows)."
            )
        if not np.isfinite(y).all():
            raise ValueError("Context targets must be finite.")
        self._context = (X.copy(), y.copy())
        self._evaluator = None
        return self

    def predict_interval(self, X, *, coverage=0.95):
        """Return (n_queries, 2) lower/upper confidence bounds."""
        if self._context is None:
            raise RuntimeError("Call fit(X, y) first.")
        if not 0 < coverage < 1:
            raise ValueError("coverage must be between 0 and 1.")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or not len(X) or X.shape[1] != self._context[0].shape[1]:
            raise ValueError(
                "Query features must match context features and contain at least one row."
            )
        if self._evaluator is None:
            root = self.checkpoint_dir.resolve()
            for name in [
                "global/epi_head.pt",
                "specialists/shrink/epi_head.pt",
                "specialists/expand/epi_head.pt",
                "router/router.pt",
            ]:
                if not (root / name).is_file():
                    raise FileNotFoundError(
                        f"Missing {root / name}. Pretrained weights are not yet public; they will be released on Hugging Face. See README.md."
                    )
            spec = SystemSpec(
                "TabCon",
                "tabcon",
                checkpoint=str(root / "router"),
                source_checkpoint=str(root / "global"),
                expert_checkpoint=str(root / "specialists"),
                target_mode="residual_mean",
            )
            self._evaluator = TabConPredictor(
                spec,
                device=self.device,
                n_estimators=self.n_estimators,
                seed=self.random_state,
            )
        batch = EpiRegressorBatch(*self._context, X, np.zeros(len(X), dtype=np.float32))
        lower = (1.0 - coverage) / 2.0
        upper = 1.0 - lower
        quantiles = self._evaluator.quantiles(batch, [lower, upper])
        return np.column_stack([quantiles[lower], quantiles[upper]])
