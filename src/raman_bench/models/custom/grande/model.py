from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator

from raman_bench.preprocessing.bridge_bases import (
    SklearnAutoGluonBridge,
    _GPURequiredBridge,
    _NoAugBase,
)


def _to_numpy(X) -> np.ndarray:
    return X.values if hasattr(X, "values") else np.asarray(X)


class GrandeModel(BaseEstimator):
    """GRANDE: gradient-based decision tree ensembles (classification and regression).

    Hard, axis-aligned trees trained jointly by gradient descent, with instance-wise leaf weights
    (Marton et al., ICLR 2024). The constructor arguments are the TabArena default configuration (c1) of the
    published package; the model holds out its own stratified validation split for early stopping.

    Requires the ``GRANDE`` package (``requirements-git.txt``).

    Reference:
        https://github.com/s-marton/GRANDE (MIT), https://openreview.net/forum?id=XEFWBxi075
    """

    def __init__(
        self,
        depth: int = 5,
        n_estimators: int = 1024,
        selected_variables: float = 0.8,
        data_subset_fraction: float = 1.0,
        bootstrap: bool = False,
        dropout: float = 0.2,
        learning_rate_weights: float = 0.005,
        learning_rate_index: float = 0.01,
        learning_rate_values: float = 0.01,
        learning_rate_leaf: float = 0.01,
        learning_rate_embedding: float = 0.001,
        optimizer: str = "adam",
        cosine_decay_restarts: bool = False,
        reduce_on_plateau_scheduler: bool = False,
        epochs: int = 200,
        batch_size: int = 256,
        early_stopping_epochs: int = 10,
        es_metric: bool = False,
        swa: bool = False,
        use_class_weights: bool = False,
        focal_loss: bool = False,
        label_smoothing: float = 0.0,
        use_numeric_embeddings: bool = True,
        embedding_dim_num: int = 4,
        num_emb_n_bins: int = 8,
        use_category_embeddings: bool = False,
        embedding_dim_cat: int = 8,
        embedding_threshold: int = 1,
        loo_cardinality: int = 10,
        use_robust_scale_smoothing: bool = True,
        missing_values: bool = False,
        device: str | None = None,
        compile_model: bool | str = "auto",
        random_state: int | None = 42,
    ):
        self.depth = depth
        self.n_estimators = n_estimators
        self.selected_variables = selected_variables
        self.data_subset_fraction = data_subset_fraction
        self.bootstrap = bootstrap
        self.dropout = dropout
        self.learning_rate_weights = learning_rate_weights
        self.learning_rate_index = learning_rate_index
        self.learning_rate_values = learning_rate_values
        self.learning_rate_leaf = learning_rate_leaf
        self.learning_rate_embedding = learning_rate_embedding
        self.optimizer = optimizer
        self.cosine_decay_restarts = cosine_decay_restarts
        self.reduce_on_plateau_scheduler = reduce_on_plateau_scheduler
        self.epochs = epochs
        self.batch_size = batch_size
        self.early_stopping_epochs = early_stopping_epochs
        self.es_metric = es_metric
        self.swa = swa
        self.use_class_weights = use_class_weights
        self.focal_loss = focal_loss
        self.label_smoothing = label_smoothing
        self.use_numeric_embeddings = use_numeric_embeddings
        self.embedding_dim_num = embedding_dim_num
        self.num_emb_n_bins = num_emb_n_bins
        self.use_category_embeddings = use_category_embeddings
        self.embedding_dim_cat = embedding_dim_cat
        self.embedding_threshold = embedding_threshold
        self.loo_cardinality = loo_cardinality
        self.use_robust_scale_smoothing = use_robust_scale_smoothing
        self.missing_values = missing_values
        self.device = device
        self.compile_model = compile_model
        self.random_state = random_state

    def fit(self, X, y, time_limit: float | None = None):
        try:
            from GRANDE import GRANDEClassifier, GRANDERegressor
        except ImportError as e:
            raise ImportError("GrandeModel requires GRANDE. Install with: pip install -r requirements-git.txt") from e

        X_arr = _to_numpy(X)
        # GRANDE's numeric embeddings (rtdl) bin every column and raise on a constant one, which small
        # training splits of the spectra produce: fit on the columns that vary, and predict on the same.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # nanmax of an all-NaN column
            self.keep_columns_ = np.nanmax(X_arr, axis=0) > np.nanmin(X_arr, axis=0)
        if not self.keep_columns_.any():
            raise ValueError("GRANDE: every column of the training data is constant.")
        y_arr = np.asarray(y)
        self.is_regression_ = bool(np.issubdtype(y_arr.dtype, np.floating))
        estimator_cls = GRANDERegressor if self.is_regression_ else GRANDEClassifier
        self.model_ = estimator_cls(**self.get_params())
        self.model_.fit(X_arr[:, self.keep_columns_], y_arr, time_limit=time_limit)
        if not self.is_regression_:
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(_to_numpy(X)[:, self.keep_columns_])

    def predict_proba(self, X):
        proba = self.model_.predict_proba(_to_numpy(X)[:, self.keep_columns_])
        return proba[:, 1] if len(self.classes_) == 2 else proba


class _GrandeBridge(_GPURequiredBridge, SklearnAutoGluonBridge):
    _sklearn_cls = GrandeModel
    ag_key = "GRANDE"
    ag_name = "GRANDE"


class Prep_GRANDE(_NoAugBase, _GrandeBridge):  # noqa: N801
    """GRANDE: gradient-based decision tree ensembles, TabArena default configuration."""

    pass
