"""Thinkcat-Small -- pretrained tabular foundation model (github.com/Thinkcat-Labs/Thinkcat, PyPI ``thinkcat==1.0.2``).

Synthetic-pretrained in-context tabular foundation model with separate classification (27.8M) and regression (28.8M)
checkpoints. Code is licensed under Apache-2.0; weights are licensed under Thinkcat Non-Commercial Model License v1.0.
Weights are loaded from ``Thinkcat-Labs/Thinkcat`` on the Hugging Face Hub at a fixed commit (``HUB_REVISION``, the
40-character commit that tag ``v1.0.0`` points to) so later uploads cannot change benchmark results.

Classification supports ``> 10`` classes natively via error-correcting output codes (ECOC), so no external many-class
wrapper is needed. Regression predicts 999 quantiles and returns the calibrated predictive mean. Default inference runs
``mode="default"`` (16 ensemble members, no tuning) with the library's default ``use_kv_cache=True`` (which automatically
tiers between GPU-resident, CPU-offloaded, and uncached streaming based on available memory). ``random_state`` seeds
member permutation and preprocessing draws and is forwarded from AutoGluon's bagged child seed by the bridge.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from sklearn.base import BaseEstimator

from raman_bench.preprocessing.bridge_bases import (
    SklearnAutoGluonBridge,
    _GPURequiredBridge,
    _NoAugBase,
)

HUB_REPO = "Thinkcat-Labs/Thinkcat"
HUB_REVISION = "4c3453c7486e9428a4e7a8ab4f9db71c59a2a890"  # commit that tag v1.0.0 points to

# (task, size, repo, revision, device) -> loaded ThinkcatModel in eval mode.
# Weights are read-only across folds; caching avoids reloading from disk for every bagged child.
_PRETRAINED: dict[tuple[str, str, str, str, str], object] = {}


def _to_model_input(X):
    """Convert purely numeric tables to float32 numpy arrays; keep mixed DataFrames intact (e.g. warmup probe)."""
    if hasattr(X, "select_dtypes"):
        non_num = X.select_dtypes(exclude=["number", "bool"]).shape[1]
        if non_num > 0:
            return X
        return X.to_numpy(dtype=np.float32, copy=False)
    arr = np.asarray(X)
    if np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_:
        return arr.astype(np.float32, copy=False)
    return arr


def _resolve_device(device: str | None) -> str:
    if device is not None and device != "auto":
        return str(device)
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _pretrained(task: str, size: str, repo: str, revision: str, device: str):
    key = (task, size, repo, revision, device)
    if key not in _PRETRAINED:
        from thinkcat import load_pretrained_model

        _PRETRAINED[key] = load_pretrained_model(
            task,
            size=size,
            device=device,
            repo_id=repo,
            revision=revision,
        )
    return _PRETRAINED[key]


class ThinkcatSmallModel(BaseEstimator):
    """Thinkcat-Small for tabular data -- sklearn-compatible, classification + regression.

    Dispatches to ``thinkcat.ThinkcatClassifier`` or ``thinkcat.ThinkcatRegressor`` by target dtype
    (floating-point targets run regression; discrete targets run classification).

    Reference:
        https://github.com/Thinkcat-Labs/Thinkcat
        https://huggingface.co/Thinkcat-Labs/Thinkcat
    """

    def __init__(
        self,
        *,
        mode: str | None = "default",
        n_estimators: int | None = None,
        max_context: int = 200_000,
        use_kv_cache: bool = True,
        hub_repo: str = HUB_REPO,
        hub_revision: str = HUB_REVISION,
        device: str = "auto",
        random_state: int = 0,
    ):
        self.mode = mode
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.use_kv_cache = use_kv_cache
        self.hub_repo = hub_repo
        self.hub_revision = hub_revision
        self.device = device
        self.random_state = random_state

    def fit(self, X, y):
        try:
            from thinkcat import ThinkcatClassifier, ThinkcatRegressor
        except ImportError as e:
            raise ImportError(
                "ThinkcatSmallModel requires thinkcat==1.0.2. Install with: pip install 'thinkcat==1.0.2'"
            ) from e

        X_in = _to_model_input(X)
        y_arr = np.asarray(y)
        device = _resolve_device(self.device)
        is_regression = bool(np.issubdtype(y_arr.dtype, np.floating))
        task = "regression" if is_regression else "classification"
        self.problem_type_ = task

        network = _pretrained(task, "small", self.hub_repo, self.hub_revision, device)
        init_kwargs: dict = {
            "size": "small",
            "max_context": self.max_context,
            "use_kv_cache": self.use_kv_cache,
            "device": device,
            "random_state": self.random_state,
            "repo_id": self.hub_repo,
            "revision": self.hub_revision,
            "model": network,
        }
        if self.n_estimators is not None:
            init_kwargs["mode"] = None
            init_kwargs["n_estimators"] = self.n_estimators
        else:
            init_kwargs["mode"] = self.mode

        estimator_cls = ThinkcatRegressor if is_regression else ThinkcatClassifier
        self.model_ = estimator_cls(**init_kwargs)
        self.model_.fit(X_in, y_arr)
        if not is_regression:
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(_to_model_input(X))

    def predict_proba(self, X):
        if self.problem_type_ == "regression":
            raise AttributeError("predict_proba is not available for regression.")
        return self.model_.predict_proba(_to_model_input(X))


class _ThinkcatSmallBridge(_GPURequiredBridge, SklearnAutoGluonBridge):
    _sklearn_cls = ThinkcatSmallModel
    ag_key = "THINKCAT-SMALL"
    ag_name = "THINKCAT-SMALL"
    # Match TabArena's in-context foundation-model ensemble contract (Kumo, EXAONE-1.5, TabPFN):
    # inner bag folds compute OOF validation scores (with use_kv_cache=False via hpo.py), and a single
    # refit model trained on 100% of X_train predicts X_test (with use_kv_cache=True).
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}


class Prep_THINKCAT_SMALL(_NoAugBase, _ThinkcatSmallBridge):  # noqa: N801
    """Thinkcat-Small -- pretrained tabular foundation model, classification + regression."""

    pass
