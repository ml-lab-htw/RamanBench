"""Hyperbox -- Rust gradient-boosted decision trees with zero-HPO auto-ensembling
(github.com/wakamex/hyperbox, PyPI ``hyperbox-gbdt``, MIT).

Hyperbox builds an ensemble of GBDTs across several presets and fits it with its own internal cross-validation
(``n_folds``, 8 by default). ``mode`` picks the preset (``fast`` < ``standard`` < ``best``); the benchmark runs the
package default, ``standard`` (the ``Hyperbox_c1_default`` config of the TabArena pull request autogluon/tabarena#795).
Binary tasks use the ``roc_auc`` metric of the package default and multiclass tasks ``log_loss``, the metrics the
TabArena protocol scores them with. ``n_jobs`` is the fold's CPU count, set by the bridge and capped at the container's CPU limit (``cpu_limit``); ``random_state`` is the bagged
child's seed. The internal cross-validation is plain k-fold: the estimator gets no group labels, so replicate spectra of
one sample can fall into both sides of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator

from raman_bench.preprocessing.bridge_bases import SklearnAutoGluonBridge, _NoAugBase
from raman_bench.seeding import model_seed


CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


def cpu_limit(path: Path = CGROUP_CPU_MAX) -> int | None:
    """The CPUs the container may use (its cgroup v2 quota), or None without a quota.

    The benchmark gives every fit ``num_cpus = os.cpu_count()``, the node's 128 cores, while a pod is limited to 16. Hyperbox sizes its
    thread pool from ``n_jobs``, and 128 threads on 16 CPUs made it miss the time limit on the wide tables.
    """
    if not path.exists():
        return None
    quota, period = path.read_text().split()
    return None if quota == "max" else max(1, int(quota) // int(period))


class HyperboxModel(BaseEstimator):
    """Hyperbox for tabular classification and regression -- sklearn-compatible.

    Reference:
        https://github.com/wakamex/hyperbox (PyPI ``hyperbox-gbdt``)
    """

    def __init__(self, mode: str = "standard", n_folds: int = 8, n_jobs: int | None = None, random_state: int = 42):
        self.mode = mode
        self.n_folds = n_folds
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        try:
            from hyperbox_gbdt import HyperboxClassifier, HyperboxRegressor
        except ImportError as e:
            raise ImportError("HyperboxModel requires hyperbox-gbdt. Install with: pip install 'hyperbox-gbdt==0.1.0'") from e

        y_arr = np.asarray(y)
        X_arr = np.asarray(X.values if hasattr(X, "values") else X, dtype=np.float32)
        common = dict(mode=self.mode, n_folds=self.n_folds, random_state=self.random_state, n_jobs=self.n_jobs)
        if np.issubdtype(y_arr.dtype, np.floating):
            self.classes_ = None
            self.model_ = HyperboxRegressor(**common).fit(X_arr, y_arr)
        else:
            self.classes_ = np.unique(y_arr)
            metric = "roc_auc" if len(self.classes_) == 2 else "log_loss"
            self.model_ = HyperboxClassifier(metric=metric, **common).fit(X_arr, y_arr)
        return self

    def _array(self, X) -> np.ndarray:
        return np.asarray(X.values if hasattr(X, "values") else X, dtype=np.float32)

    def predict(self, X):
        return self.model_.predict(self._array(X))

    def predict_proba(self, X):
        return self.model_.predict_proba(self._array(X))


class _HyperboxBridge(SklearnAutoGluonBridge):
    """Fits :class:`HyperboxModel` with the fold's CPUs and the bagged child's seed."""

    _sklearn_cls = HyperboxModel
    ag_key = "HYPERBOX"
    ag_name = "HYPERBOX"

    def _fit(self, X, y, time_limit=None, num_cpus=1, **kwargs):
        X = self.preprocess(X, y=y)
        params = {k: v for k, v in self._get_model_params().items() if not k.startswith(("ag.", "_"))}
        params.setdefault("random_state", model_seed(self))
        n_jobs = min(max(int(num_cpus), 1), cpu_limit() or max(int(num_cpus), 1))
        self._estimator = HyperboxModel(n_jobs=n_jobs, **params)
        self._estimator.fit(X, np.asarray(y.values if hasattr(y, "values") else y))

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X, **kwargs)
        if self.problem_type == "regression":
            return self._estimator.predict(X)
        raw = self._estimator.predict_proba(X)
        # Columns follow the classes this bag child saw; place them in AutoGluon's 0..num_classes-1 label order
        # (a child can miss a rare class).
        proba = np.zeros((raw.shape[0], self.num_classes))
        proba[:, np.asarray(self._estimator.classes_, dtype=int)] = raw
        return proba[:, 1] if self.problem_type == "binary" else proba


class Prep_HYPERBOX(_NoAugBase, _HyperboxBridge):  # noqa: N801
    """Hyperbox -- Rust GBDT auto-ensemble, classification and regression."""

    pass
