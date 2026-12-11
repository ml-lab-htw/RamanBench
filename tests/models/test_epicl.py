"""Tests for EpICLModel (EpICL, regression only, needs ``epicl``).

The weights come from the Hugging Face Hub on first use, so the real-model tests are skipped when ``epicl`` is not
installed; the registration tests need only the repo and AutoGluon.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("autogluon")  # the model registry imports the wrapped models

from raman_bench.models.custom.epicl.model import HUB_REPO, HUB_REVISION, EpICLModel, Prep_EPICL  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def _data(n=60, f=12, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, f).astype(np.float32)
    return X, (X[:, 0] + 0.1 * rng.randn(n)).astype(np.float32)


def test_registered_as_a_regression_only_gpu_model():
    from raman_bench.models.discover import discover_custom_models
    from raman_bench.preprocessing.wrapped_models import CLASSIFICATION_ONLY_MODELS, REGRESSION_ONLY_MODELS

    info = discover_custom_models()["EPICL"]
    assert info.model_cls is Prep_EPICL and info.display_name == "EpICL" and info.compute == "gpu"
    assert "EPICL" in REGRESSION_ONLY_MODELS and "EPICL" not in CLASSIFICATION_ONLY_MODELS
    assert "EPICL" in json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    inst = Prep_EPICL.__new__(Prep_EPICL)
    assert inst.get_minimum_resources(is_gpu_available=True).get("num_gpus", 0) >= 1


def test_weights_are_pinned_to_a_hub_commit():
    """A tag or branch can be moved; a commit cannot."""
    assert HUB_REPO == "PotoSacho/epicl"
    assert re.fullmatch(r"[0-9a-f]{40}", HUB_REVISION)


def test_classification_is_refused():
    X, _ = _data()
    with pytest.raises(ValueError, match="does not support classification"):
        EpICLModel().fit(X, np.array(["a", "b"] * 30))


def test_regression_predicts_the_signal():
    pytest.importorskip("epicl")
    X, y = _data(n=80)
    m = EpICLModel(size="small", n_estimators=1, device="cpu").fit(X[:60], y[:60])
    pred = m.predict(X[60:])
    assert pred.shape == (20,) and np.isfinite(pred).all()
    assert np.corrcoef(pred, y[60:])[0, 1] > 0.8
