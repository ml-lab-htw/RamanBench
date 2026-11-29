"""A prediction for one test row must not depend on which other rows are predicted with it. LimiX's package before
``a917fa0`` fitted preprocessing steps on training and query rows together and failed this.

These are real fits. They run where the LimiX package is installed (requirements-git-nodeps.txt, Python >= 3.12) and the
checkpoints are already in the Hugging Face cache, and are skipped elsewhere. They use the GPU if there is one; on a CPU,
``triton`` (CUDA only) is stubbed. LimiX (16M) and LimiX-2M run without retrieval: with it, the test rows are grouped and
each group gets the union of the training rows its members retrieve (on a GPU, 16M's class probabilities moved by up to
0.135 when other test rows changed, against 0.026 between two identical calls).
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tabarena")
pytest.importorskip("inference.v2_0")  # the LimiX package


def _cached(repo: str, filename: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo, filename, revision=_REVISIONS[repo]), str)


_REVISIONS = {
    "stable-ai/LimiX-2-1016": "bbbf26c5316c6f2f7a994063447ab3deaedc8ec5",
    "stable-ai/LimiX-1_2M": "94d0cac52006ed11313c5886f60269cc617ebe4f",
    "stableai-org/LimiX-16M": "da5f3072bf3633c70d957c02518c30d461007764",
}


@pytest.fixture
def cpu_triton(monkeypatch):
    if "triton" not in sys.modules and importlib.util.find_spec("triton") is None:
        for name in ("triton", "triton.language"):
            monkeypatch.setitem(sys.modules, name, MagicMock())


def _gpus() -> int:
    import torch

    return int(torch.cuda.is_available())


def _assert_independent(model_cls, problem_type, n_train, n_test, n_features):
    """Predict the first rows with the other test rows, with those rows changed, and without them."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n_train + n_test, n_features)), columns=[str(i) for i in range(n_features)])
    score = X["0"] + X["1"] * X["2"]
    y = score if problem_type == "regression" else pd.Series(pd.qcut(score, 3, labels=False))
    # the memory limit is not under test (AutoGluon refuses LimiX-2 on a busy laptop)
    model = model_cls(path=tempfile.mkdtemp(), name="m", problem_type=problem_type,
                      hyperparameters={"ag.max_memory_usage_ratio": 10})
    model.fit(X=X[:n_train], y=y[:n_train], num_cpus=4, num_gpus=_gpus())

    test, kept = X[n_train:], n_test // 3
    other = test.copy()
    other.iloc[kept:] = other.iloc[kept:] * 5 + 3
    together = np.asarray(model.predict_proba(test))[:kept]
    again = np.asarray(model.predict_proba(test))[:kept]  # control: run-to-run noise on identical input
    changed = np.asarray(model.predict_proba(other))[:kept]
    alone = np.asarray(model.predict_proba(test[:kept]))

    tolerance = 1e-4 * (float(y.std()) if problem_type == "regression" else 1.0)
    if _gpus():
        tolerance *= 10  # mixed precision
    print(f"{model_cls.__name__} {problem_type}: same call twice {np.abs(together - again).max():.2e}, other rows changed {np.abs(together - changed).max():.2e}, "
          f"without them {np.abs(together - alone).max():.2e}, tolerance {tolerance:.2e}", flush=True)
    np.testing.assert_allclose(again, together, atol=tolerance)
    np.testing.assert_allclose(changed, together, atol=tolerance)
    np.testing.assert_allclose(alone, together, atol=tolerance)


@pytest.mark.parametrize("problem_type", ["multiclass", "regression"])
def test_limix_prediction_ignores_other_query_rows(problem_type, cpu_triton):
    if not _cached("stableai-org/LimiX-16M", "LimiX-16M.ckpt"):
        pytest.skip("LimiX (16M) checkpoint not in the Hugging Face cache")
    from raman_bench.preprocessing.wrapped_models import Prep_LIMIX

    _assert_independent(Prep_LIMIX, problem_type, n_train=60, n_test=12, n_features=8)


@pytest.mark.parametrize("problem_type", ["multiclass", "regression"])
def test_limix_2m_prediction_ignores_other_query_rows(problem_type, cpu_triton):
    if not _cached("stable-ai/LimiX-1_2M", "LimiX-1_2M.ckpt"):
        pytest.skip("LimiX-2M checkpoint not in the Hugging Face cache")
    from raman_bench.preprocessing.wrapped_models import Prep_LIMIX_2M

    _assert_independent(Prep_LIMIX_2M, problem_type, n_train=60, n_test=12, n_features=8)


@pytest.mark.parametrize("problem_type", ["multiclass", "regression"])
def test_limix2_prediction_ignores_other_query_rows(problem_type, cpu_triton):
    if not _cached("stable-ai/LimiX-2-1016", "LimiX-2-1016.ckpt"):
        pytest.skip("LimiX-2-1016 checkpoint not in the Hugging Face cache")
    from raman_bench.preprocessing.wrapped_models import Prep_LIMIX2_1016

    _assert_independent(Prep_LIMIX2_1016, problem_type, n_train=60, n_test=12, n_features=8)
