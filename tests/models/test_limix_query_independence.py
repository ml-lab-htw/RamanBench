"""A prediction for one test row must not depend on which other rows are predicted with it. LimiX's package before
``a917fa0`` fitted preprocessing steps on training and query rows together and failed this.

These are real fits. They run where the LimiX package is installed (requirements-git-nodeps.txt, Python >= 3.12) and the
checkpoints are already in the Hugging Face cache, and are skipped elsewhere. On a CPU, ``triton`` (CUDA only) is stubbed.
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


_REVISIONS = {"stable-ai/LimiX-2-1016": "bbbf26c5316c6f2f7a994063447ab3deaedc8ec5"}


@pytest.fixture
def cpu_triton(monkeypatch):
    if "triton" not in sys.modules and importlib.util.find_spec("triton") is None:
        for name in ("triton", "triton.language"):
            monkeypatch.setitem(sys.modules, name, MagicMock())


@pytest.mark.parametrize("problem_type", ["multiclass", "regression"])
def test_limix2_prediction_ignores_other_query_rows(problem_type, cpu_triton):
    if not _cached("stable-ai/LimiX-2-1016", "LimiX-2-1016.ckpt"):
        pytest.skip("LimiX-2-1016 checkpoint not in the Hugging Face cache")
    from raman_bench.preprocessing.wrapped_models import Prep_LIMIX2_1016

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(72, 8)), columns=[str(i) for i in range(8)])
    score = X["0"] + X["1"] * X["2"]
    y = score if problem_type == "regression" else pd.Series(pd.qcut(score, 3, labels=False))
    model = Prep_LIMIX2_1016(path=tempfile.mkdtemp(), name="m", problem_type=problem_type)
    model.fit(X=X[:60], y=y[:60], num_cpus=4, num_gpus=0)

    test = X[60:]
    other = test.copy()
    other.iloc[4:] = other.iloc[4:] * 5 + 3  # change only the rows after the first four
    together = np.asarray(model.predict_proba(test))[:4]
    changed = np.asarray(model.predict_proba(other))[:4]
    alone = np.asarray(model.predict_proba(test[:4]))

    tolerance = 1e-4 * (float(y.std()) if problem_type == "regression" else 1.0)
    print(f"{problem_type}: other rows changed {np.abs(together - changed).max():.2e}, "
          f"without them {np.abs(together - alone).max():.2e}, tolerance {tolerance:.2e}")
    np.testing.assert_allclose(changed, together, atol=tolerance)
    np.testing.assert_allclose(alone, together, atol=tolerance)
