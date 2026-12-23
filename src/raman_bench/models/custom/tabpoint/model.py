"""TabPOINT -- pretrained tabular foundation model, classification + regression.

RamanBench-only integration (TabPOINT is not in TabArena upstream yet). TabPOINT is an in-context tabular foundation model: the
pretrained network reads the training rows as its context at prediction time (no gradient training). The ``tabpoint`` package
exposes a scikit-learn pair, ``TabPOINTClassifier`` / ``TabPOINTRegressor``; classification with more than 10 classes is handled
inside the package (error-correcting output codes), so no many-class wrapper is needed here.

Weights: the released checkpoint, read from the Hugging Face Hub at a fixed commit (``HF_CHECKPOINT``; the repository is gated).
The hyperparameter ``checkpoint`` or the environment variable ``TABPOINT_CHECKPOINT`` names a local folder (``config.json`` +
``model.safetensors``) in its place, which is how the weights are handed over before the public release.

Speed: the wrapper switches on the package's two execution options, ``torch.compile`` and FlashAttention-4 (``pip install --pre
flash-attn-4``). They change predictions by half-precision rounding only. FlashAttention-4 is required on a GPU: a fit in an
environment where it is missing or fails stops with an error that names the fix. ``TABPOINT_ALLOW_PLAIN_ATTENTION=1`` runs such a
fit on PyTorch's own attention kernel, which is slower on long tables.

Very wide tables with few rows: a table wider than 500 columns is read by the package in 8 subsets of 500 columns when it holds more
than 2,000,000 cells; with ``column_subsets_below_rows=50`` (this integration's fixed configuration) also when it has fewer than 50
training rows. It is a fixed rule triggered by the table's shape; nothing is tuned or validated on the training rows.
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.base import BaseEstimator

from raman_bench.preprocessing.bridge_bases import (
    SklearnAutoGluonBridge,
    _GPURequiredBridge,
    _NoAugBase,
)

#: The released checkpoint: a fixed commit of the gated Hugging Face repository (``config.json`` + ``model.safetensors``).
HF_CHECKPOINT = "kingofabs/tabpoint@a1086a03f8cad284b420938a80de3176525696c0"
#: Set to ``1`` to let a GPU fit run without FlashAttention-4 (PyTorch's own attention kernel: the same predictions up to
#: half-precision rounding, slower on long tables). Unset, such a fit stops with an error.
ALLOW_PLAIN_ATTENTION_ENV = "TABPOINT_ALLOW_PLAIN_ATTENTION"


def _to_numpy(X) -> np.ndarray:
    return X.values if hasattr(X, "values") else np.asarray(X)


def _require_flash_attention() -> None:
    """Stop a GPU fit that would run without FlashAttention-4, unless the environment allows the plain kernel.

    The check reads the package's own status: ``"on"``, ``"not installed"`` (the package does not import) or ``"failed"`` (a call
    failed on this GPU and the package fell back).
    """
    import tabpoint
    import torch

    if not torch.cuda.is_available() or os.environ.get(ALLOW_PLAIN_ATTENTION_ENV) == "1":
        return
    state = tabpoint.speed_status()["flash_attention"]
    if state != "on":
        raise RuntimeError(
            f"TabPOINT: FlashAttention-4 is {state} in this environment, and the model's speed on long tables relies on it. "
            "Install it (`pip install --pre flash-attn-4`), or set "
            f"{ALLOW_PLAIN_ATTENTION_ENV}=1 to run on PyTorch's own attention kernel (the same predictions up to half-precision "
            "rounding, slower on long tables)."
        )


def _infer_problem_type(y) -> str:
    arr = np.asarray(y)
    if np.issubdtype(arr.dtype, np.floating):
        return "regression"
    return "binary" if len(np.unique(arr)) == 2 else "multiclass"


class TabPOINTModel(BaseEstimator):
    """TabPOINT for tabular data -- sklearn-compatible, classification + regression.

    Dispatches to ``tabpoint.TabPOINTClassifier`` or ``tabpoint.TabPOINTRegressor`` based on the target dtype, as the other
    dual-task wrappers of this codebase do. Requires the ``tabpoint`` package and a GPU.
    """

    def __init__(
        self,
        checkpoint: str | None = None,
        column_subsets_below_rows: int = 50,
        batch_rows: int = 16_000,
    ):
        self.checkpoint = checkpoint
        self.column_subsets_below_rows = column_subsets_below_rows
        self.batch_rows = batch_rows

    def fit(self, X, y, **kwargs):
        try:
            import tabpoint
            from tabpoint import TabPOINTClassifier, TabPOINTRegressor
        except ImportError as e:
            raise ImportError("TabPOINTModel requires the tabpoint package.") from e
        # The package's execution options (half-precision rounding only): torch.compile for the network's round on tables of at
        # least 150,000 cells, and FlashAttention-4 for long attention calls.
        tabpoint.set_speed_options(compile=True, flash_attention_from=2048)
        _require_flash_attention()

        X_arr, y_arr = _to_numpy(X), np.asarray(y)
        self.problem_type_ = _infer_problem_type(y)
        estimator_kwargs = dict(
            checkpoint=self.checkpoint or os.environ.get("TABPOINT_CHECKPOINT") or HF_CHECKPOINT,
            column_subsets_below_rows=self.column_subsets_below_rows,
            batch_rows=self.batch_rows,
        )
        if self.problem_type_ == "regression":
            self.model_ = TabPOINTRegressor(**estimator_kwargs)
        else:
            self.classes_ = np.unique(y_arr)
            self.model_ = TabPOINTClassifier(**estimator_kwargs)
        self.model_.fit(X_arr, y_arr)
        return self

    def predict(self, X):
        return self.model_.predict(_to_numpy(X))

    def predict_proba(self, X):
        if self.problem_type_ == "regression":
            raise AttributeError("predict_proba is not available for regression.")
        proba = self.model_.predict_proba(_to_numpy(X))
        return proba[:, 1] if self.problem_type_ == "binary" else proba


class _TabPOINTBridge(_GPURequiredBridge, SklearnAutoGluonBridge):
    _sklearn_cls = TabPOINTModel
    ag_key = "TABPOINT"
    ag_name = "TABPOINT"


class Prep_TABPOINT(_NoAugBase, _TabPOINTBridge):  # noqa: N801
    """TabPOINT -- pretrained tabular foundation model, classification + regression."""

    pass
