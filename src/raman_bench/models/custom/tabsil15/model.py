"""TabSil 1.5 -- pretrained tabular foundation model (github.com/Aiden-Jeon/tabsil, PyPI ``tabsil>=0.2.2``, Apache-2.0).

One network serves classification and regression; it is trained only on synthetic tables and predicts the test rows
in context, with no training on the task. The weights are read from the Hugging Face Hub repo ``aiden-jeon/tabsil-1-5``
at a fixed commit (``HUB_REVISION``, the commit the tag ``v1.5`` points to), so a later upload to the repo cannot change
results. Inference uses the settings stored with the weights, which are the package defaults: 8 preprocessing members
cycling through four numeric transforms, at most 768 original columns per member spread evenly over the members (a
spectrum with thousands of wavenumbers is split across the members), no tuning. ``random_state`` seeds the draws that
make the members differ (each member's class order and, on a table wider than 768 columns, its share of the columns);
the bridge sets it to each bagged child's AutoGluon seed, as for the other GPU-tier estimators (issue #171).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator

from raman_bench.preprocessing.bridge_bases import (
    SklearnAutoGluonBridge,
    _GPURequiredBridge,
    _NoAugBase,
)

HUB_REPO = "aiden-jeon/tabsil-1-5"
HUB_REVISION = "dc1cdfafecbb6e0483309c3e7cf05f4b39777778"  # the commit the tag v1.5 points to

# (repo, revision) -> (model, regression borders), loaded once per process: every bagged child of every fold uses the
# same weights, and inference does not change them.
_PRETRAINED: dict[tuple[str, str], tuple] = {}


def _to_numpy(X) -> np.ndarray:
    return X.values if hasattr(X, "values") else np.asarray(X)


def _pretrained(repo: str, revision: str) -> tuple:
    if (repo, revision) not in _PRETRAINED:
        from tabsil import from_pretrained

        _PRETRAINED[(repo, revision)] = from_pretrained(repo, revision=revision, from_hub=True)
    return _PRETRAINED[(repo, revision)]


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class TabSil15Model(BaseEstimator):
    """TabSil 1.5 for tabular data -- sklearn-compatible, classification + regression.

    Dispatches to ``tabsil.TabSilClassifier`` or ``tabsil.TabSilRegressor`` by the target dtype (a float target is
    regression), like the other dual-task wrappers in this codebase.

    Reference:
        https://github.com/Aiden-Jeon/tabsil (model card: https://huggingface.co/aiden-jeon/tabsil-1-5)
    """

    def __init__(
        self,
        hub_repo: str = HUB_REPO,
        hub_revision: str = HUB_REVISION,
        device: str | None = None,
        random_state: int = 0,
    ):
        self.hub_repo = hub_repo
        self.hub_revision = hub_revision
        self.device = device
        # 0 is tabsil's own default; through the bridge it is the bagged child's seed
        self.random_state = random_state

    def fit(self, X, y):
        try:
            import tabsil  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "TabSil15Model requires tabsil>=0.2.2. Install with: pip install 'tabsil>=0.2.2'"
            ) from e
        from tabsil import TabSilClassifier, TabSilRegressor

        X_arr = np.asarray(_to_numpy(X), dtype=np.float32)
        y_arr = np.asarray(y)
        model, borders = _pretrained(self.hub_repo, self.hub_revision)
        device = _resolve_device(self.device)
        self.problem_type_ = (
            "regression" if np.issubdtype(y_arr.dtype, np.floating) else "classification"
        )
        if self.problem_type_ == "regression":
            self.model_ = TabSilRegressor(
                model, borders, device=device, random_state=self.random_state
            )
        else:
            self.model_ = TabSilClassifier(model, device=device, random_state=self.random_state)
        self.model_.fit(X_arr, y_arr)
        if self.problem_type_ == "classification":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(_to_numpy(X), dtype=np.float32))

    def predict_proba(self, X):
        if self.problem_type_ == "regression":
            raise AttributeError("predict_proba is not available for regression.")
        return self.model_.predict_proba(np.asarray(_to_numpy(X), dtype=np.float32))


class _TabSil15Bridge(_GPURequiredBridge, SklearnAutoGluonBridge):
    _sklearn_cls = TabSil15Model
    ag_key = "TABSIL-V1.5"
    ag_name = "TABSIL-V1.5"


class Prep_TABSIL15(_NoAugBase, _TabSil15Bridge):  # noqa: N801
    """TabSil 1.5 -- pretrained tabular foundation model, classification + regression."""

    pass
