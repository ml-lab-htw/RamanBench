"""FlexTab -- flexible encoder-decoder tabular foundation model (github.com/SAP-samples/flextab, Apache-2.0).

A task-agnostic encoder with task-specific decoders for in-context learning on tables (Polewczyk et al., NeurIPS 2026,
arXiv:2606.30336); classification and regression are used here. It is pretrained, takes the training rows as context and
predicts the test rows in one pass, with no training on the task. The package defaults are used: a context of at most 8192
rows and 8-fold bagging (a table with fewer rows than the context is not bagged), at most 500 columns per bag (a wider
table, such as a spectrum, gets a random subset of 499 columns per bag), constant columns dropped.

The checkpoint ``flextab_v1_0_0.pt`` is read from the Hugging Face repo ``SAP/FlexTab`` at the commit ``HUB_REVISION``, and
the sentence embedder FlexTab uses for column names and categories (``sentence-transformers/all-MiniLM-L6-v2``) at its commit
``EMBEDDER_REVISION``, so a later upload cannot change results. The package asks the Hub for both without a revision;
``_pinned_hub`` gives it the pinned ones while the estimator is built. ``random_state`` seeds the bags (the package's own
default is 42); the AutoGluon bridge passes each bagged child its own seed.

The package needs Python 3.12 and ``torch==2.10.0``, which the main image does not have: it runs in the image of
``Dockerfile.firepfn`` (torch 2.10, Python 3.12) with the package installed on top, see ``requirements-git-flextab.txt``.
"""

from __future__ import annotations

import contextlib
import functools

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from raman_bench.preprocessing.bridge_bases import (
    SklearnAutoGluonBridge,
    _GPURequiredBridge,
    _NoAugBase,
)

HUB_REVISION = "8d1b85c3b83330861c1fb41aaa86e4d4e2b28c2b"  # SAP/FlexTab
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def _to_numpy(X) -> np.ndarray:
    return X.values if hasattr(X, "values") else np.asarray(X)


def _frame(X, columns=None) -> pd.DataFrame:
    X = np.asarray(_to_numpy(X), dtype=np.float32)
    return pd.DataFrame(X, columns=columns if columns is not None else [f"x{i}" for i in range(X.shape[1])])


@contextlib.contextmanager
def _pinned_hub():
    """While the FlexTab estimator is built, its Hub downloads (checkpoint and sentence embedder) use the pinned revisions."""
    import flextab.data.sentence_embedder as embedder_module
    import flextab.flextab as flextab_module

    def with_revision(fn, revision, only=None):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            if only is None or (args and args[0] == only) or kwargs.get("pretrained_model_name_or_path") == only:
                kwargs.setdefault("revision", revision)
            return fn(*args, **kwargs)

        return call

    class _Pinned:
        def __init__(self, auto):
            self._auto = auto

        def from_pretrained(self, *args, **kwargs):
            return with_revision(self._auto.from_pretrained, EMBEDDER_REVISION, EMBEDDER)(*args, **kwargs)

    originals = (flextab_module.hf_hub_download, embedder_module.AutoModel, embedder_module.AutoTokenizer)
    flextab_module.hf_hub_download = with_revision(originals[0], HUB_REVISION)
    embedder_module.AutoModel, embedder_module.AutoTokenizer = _Pinned(originals[1]), _Pinned(originals[2])
    try:
        yield
    finally:
        flextab_module.hf_hub_download, embedder_module.AutoModel, embedder_module.AutoTokenizer = originals


class FlexTabModel(BaseEstimator):
    """FlexTab for tabular data -- sklearn-compatible, classification + regression.

    Dispatches to ``flextab.FlexTabClassifier`` or ``flextab.FlexTabRegressor`` by the target dtype (a float target is
    regression), like the other dual-task wrappers in this codebase.

    Reference:
        https://github.com/SAP-samples/flextab (weights: https://huggingface.co/SAP/FlexTab), arXiv:2606.30336
    """

    def __init__(
        self,
        bagging: int = 8,
        max_context_size: int = 8192,
        device: str | None = None,
        random_state: int = 42,
    ):
        self.bagging = bagging
        self.max_context_size = max_context_size
        self.device = device
        # 42 is the package's own default; through the bridge it is the bagged child's seed
        self.random_state = random_state

    def fit(self, X, y):
        try:
            from flextab import FlexTabClassifier, FlexTabRegressor
        except ImportError as e:
            raise ImportError(
                "FlexTabModel requires flextab. Install with: pip install -r requirements-git-flextab.txt"
            ) from e

        y_arr = np.asarray(y)
        self.problem_type_ = "regression" if np.issubdtype(y_arr.dtype, np.floating) else "classification"
        frame = _frame(X)
        self.columns_ = list(frame.columns)
        estimator_cls = FlexTabRegressor if self.problem_type_ == "regression" else FlexTabClassifier
        with _pinned_hub():
            self.model_ = estimator_cls(
                bagging=self.bagging, max_context_size=self.max_context_size, device=self.device
            )
        self.model_.seed = int(self.random_state)
        self.model_.fit(frame, pd.Series(y_arr, index=frame.index, name="TARGET"))
        if self.problem_type_ == "classification":
            self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(_frame(X, self.columns_)))

    def predict_proba(self, X):
        if self.problem_type_ == "regression":
            raise AttributeError("predict_proba is not available for regression.")
        return np.asarray(self.model_.predict_proba(_frame(X, self.columns_)))


class _FlexTabBridge(_GPURequiredBridge, SklearnAutoGluonBridge):
    _sklearn_cls = FlexTabModel
    ag_key = "FLEXTAB"
    ag_name = "FLEXTAB"


class Prep_FLEXTAB(_NoAugBase, _FlexTabBridge):  # noqa: N801
    """FlexTab -- flexible encoder-decoder tabular foundation model, classification + regression."""

    pass
