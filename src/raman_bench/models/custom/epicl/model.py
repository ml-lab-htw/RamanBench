"""EpICL -- epistemic tabular in-context regression (github.com/ElSacho/EpICL, PyPI ``epicl``, BSD-3-Clause).

Regression only. EpICL keeps NVIDIA's Kumo-Tabular trunk frozen and retrains its last two in-context layers to give a
Student-t process over the test rows, conditioned exactly on the training rows (O(n^3) time, O(n^2) memory, fine up to
about 10 000 rows; the v1 regression tasks have at most 7 840). It is trained only on synthetic tables and predicts in one
forward pass, with no training on the task. The benchmark scores the predictive mean (``predict``); the posterior,
the joint law and the epistemic / aleatoric split are not used.

The package defaults are used (``EpICLRegressor()``: large model, not latent, 16 estimators, the paper's main model).
The weights are read from the Hugging Face Hub repo ``PotoSacho/epicl`` at the commit the package's own pin, the tag
``v1.0.0``, points to (``HUB_REVISION``), so a later upload cannot change results. The weights contain NVIDIA's Kumo-Tabular
weights (OpenMDW License 1.1). ``random_state`` seeds the estimators' views of the table; the bridge sets it to each bagged
child's AutoGluon seed, as for the other GPU-tier estimators.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator

from raman_bench.preprocessing.bridge_bases import (
    SklearnAutoGluonBridge,
    _GPURequiredBridge,
    _NoAugBase,
)

HUB_REPO = "PotoSacho/epicl"
HUB_REVISION = "b418110a745c716fd9cec3f54c917f63fb24881c"  # the commit the tag v1.0.0 points to
_FILES = {"large": ["kumo-large.safetensors", "epicl-large/*"], "small": ["kumo-small.safetensors", "epicl-small/*"]}


def _to_numpy(X) -> np.ndarray:
    return X.values if hasattr(X, "values") else np.asarray(X)


def weights_folder(size: str = "large", repo: str = HUB_REPO, revision: str = HUB_REVISION) -> str:
    """The local folder with the files of the ``size`` model at ``revision`` (downloaded once to the Hub cache)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision, allow_patterns=_FILES[size])


class EpICLModel(BaseEstimator):
    """EpICL for tabular regression -- sklearn-compatible, regression only.

    Reference:
        https://github.com/ElSacho/EpICL (weights: https://huggingface.co/PotoSacho/epicl),
        arXiv:2612.04473
    """

    def __init__(
        self, size: str = "large", n_estimators: int | None = None, device: str | None = None, random_state: int = 0
    ):
        self.size = size
        self.n_estimators = n_estimators  # None: the package default (16 for large, 8 for small)
        self.device = device
        # 0 is the package's own default (the paper's models); through the bridge it is the bagged child's seed
        self.random_state = random_state

    def fit(self, X, y):
        y_arr = np.asarray(y)
        if not np.issubdtype(y_arr.dtype, np.floating):
            raise ValueError("EpICL does not support classification.")
        try:
            from epicl import EpICLRegressor
        except ImportError as e:
            raise ImportError("EpICLModel requires epicl. Install with: pip install 'epicl>=0.1.0'") from e

        self.model_ = EpICLRegressor(
            size=self.size,
            n_estimators=self.n_estimators,
            weights=weights_folder(self.size),
            device=self.device,
            random_state=self.random_state,
        )
        self.model_.fit(np.asarray(_to_numpy(X), dtype=np.float32), y_arr)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(_to_numpy(X), dtype=np.float32))


class _EpICLBridge(_GPURequiredBridge, SklearnAutoGluonBridge):
    _sklearn_cls = EpICLModel
    ag_key = "EPICL"
    ag_name = "EPICL"


class Prep_EPICL(_NoAugBase, _EpICLBridge):  # noqa: N801
    """EpICL -- epistemic tabular in-context regression, regression only."""

    pass
