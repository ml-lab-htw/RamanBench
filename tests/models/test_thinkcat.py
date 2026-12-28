"""Tests for ThinkcatSmallModel (Thinkcat-Small, needs thinkcat==1.0.2).

The weights come from the Hugging Face Hub on first use, so the real-model tests are skipped when ``thinkcat`` is not
installed; the registration tests need only the repo and AutoGluon.
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("autogluon")  # the model registry imports the wrapped models

from raman_bench.models.custom.thinkcat.model import (  # noqa: E402
    HUB_REPO,
    HUB_REVISION,
    Prep_THINKCAT_SMALL,
    ThinkcatSmallModel,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _data(n=60, f=12, classes=None, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, f).astype(np.float32)
    if classes is None:
        y = (X[:, 0] + 0.1 * rng.randn(n)).astype(np.float32)
    else:
        y = np.asarray(classes)[np.arange(n) % len(classes)]
        X[:, 0] += 2.0 * (np.arange(n) % len(classes))
    return X, y


def test_registered_as_a_gpu_model_under_its_own_key():
    from raman_bench.models.discover import discover_custom_models

    info = discover_custom_models()["THINKCAT-SMALL"]
    assert (
        info.model_cls is Prep_THINKCAT_SMALL
        and info.display_name == "Thinkcat-Small"
        and info.compute == "gpu"
    )
    gpu = json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    assert "THINKCAT-SMALL" in gpu
    scope = json.loads((REPO_ROOT / "configs" / "v1" / "scope_default.json").read_text())
    assert "THINKCAT-SMALL" in scope["models"]
    inst = Prep_THINKCAT_SMALL.__new__(Prep_THINKCAT_SMALL)
    assert inst.get_minimum_resources(is_gpu_available=True).get("num_gpus", 0) >= 1


def test_weights_are_pinned_to_a_hub_commit():
    """A tag or branch can be moved; a commit cannot."""
    assert HUB_REPO == "Thinkcat-Labs/Thinkcat"
    assert re.fullmatch(r"[0-9a-f]{40}", HUB_REVISION)


def test_bridge_can_pass_the_bagged_childs_seed():
    assert "random_state" in inspect.signature(ThinkcatSmallModel).parameters


@pytest.fixture(scope="module")
def thinkcat_small():
    pytest.importorskip("thinkcat")
    return ThinkcatSmallModel


@pytest.mark.parametrize("classes", [["A", "B"], ["A", "B", "C"], list(range(14))])
def test_classification(thinkcat_small, classes):
    X, y = _data(n=70, classes=classes)
    m = thinkcat_small(n_estimators=2, device="cpu").fit(X, y)
    assert list(m.classes_) == sorted(set(y))
    proba = m.predict_proba(X)
    assert proba.shape == (len(X), len(classes))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert set(m.predict(X)) <= set(y)


def test_regression(thinkcat_small):
    X, y = _data()
    m = thinkcat_small(n_estimators=2, device="cpu").fit(X, y)
    pred = m.predict(X)
    assert pred.shape == (len(X),) and np.issubdtype(pred.dtype, np.floating)
    assert np.isfinite(pred).all()
    with pytest.raises(AttributeError):
        m.predict_proba(X)
