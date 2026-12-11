"""Tests for TabSil15Model (TabSil 1.5, needs tabsil>=0.2.2).

The weights come from the Hugging Face Hub on first use, so the real-model tests are skipped when ``tabsil`` is not
installed; the registration tests need only the repo and AutoGluon.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("autogluon")  # the model registry imports the wrapped models

from raman_bench.models.custom.tabsil15.model import (  # noqa: E402
    HUB_REPO,
    HUB_REVISION,
    Prep_TABSIL15,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _data(n=60, f=12, classes=None, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, f).astype(np.float32)
    if classes is None:
        y = (X[:, 0] + 0.1 * rng.randn(n)).astype(np.float32)
    else:
        y = np.asarray(classes)[np.arange(n) % len(classes)]
        X[:, 0] += 2.0 * (np.arange(n) % len(classes))  # one informative column
    return X, y


def test_registered_as_a_gpu_model_under_its_own_key():
    from raman_bench.models.discover import discover_custom_models

    info = discover_custom_models()["TABSIL-V1.5"]
    assert (
        info.model_cls is Prep_TABSIL15
        and info.display_name == "TabSil 1.5"
        and info.compute == "gpu"
    )
    gpu = json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    assert "TABSIL-V1.5" in gpu
    inst = Prep_TABSIL15.__new__(Prep_TABSIL15)
    assert inst.get_minimum_resources(is_gpu_available=True).get("num_gpus", 0) >= 1


def test_weights_are_pinned_to_a_hub_commit():
    """A tag or branch can be moved; a commit cannot."""
    assert HUB_REPO == "aiden-jeon/tabsil-1-5"
    assert re.fullmatch(r"[0-9a-f]{40}", HUB_REVISION)


@pytest.fixture(scope="module")
def tabsil15():
    pytest.importorskip("tabsil")
    from raman_bench.models.custom.tabsil15.model import TabSil15Model

    return TabSil15Model


@pytest.mark.parametrize("classes", [["A", "B"], ["A", "B", "C"], list(range(14))])
def test_classification(tabsil15, classes):
    X, y = _data(n=70, classes=classes)
    m = tabsil15().fit(X, y)
    assert list(m.classes_) == sorted(set(y))
    proba = m.predict_proba(X)
    assert proba.shape == (len(X), len(classes))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert set(m.predict(X)) <= set(y)
    # above chance: one column is informative
    assert (m.predict(X) == y).mean() > 1.5 / len(classes)


def test_regression(tabsil15):
    X, y = _data()
    m = tabsil15().fit(X, y)
    pred = m.predict(X)
    assert pred.shape == (len(X),) and np.issubdtype(pred.dtype, np.floating)
    assert np.corrcoef(pred, y)[0, 1] > 0.9
    with pytest.raises(AttributeError):
        m.predict_proba(X)


def test_uses_the_default_inference_settings(tabsil15):
    """8 members over the four numeric transforms, at most 768 columns each, as stored with the pinned weights."""
    X, y = _data(classes=["A", "B"])
    est = tabsil15().fit(X, y).model_
    assert est.n_estimators == 8
    assert tuple(est.member_kinds) == ("standard", "power", "robust", "quantile")
    assert est.max_features_per_member == 768 and est.feature_subsampling == "balanced"
    assert est.random_state == 0


def test_bridge_can_pass_the_bagged_childs_seed():
    """The bridge sets ``random_state`` on GPU-tier estimators that take one (issue #171)."""
    import inspect

    from raman_bench.models.custom.tabsil15.model import TabSil15Model
    from raman_bench.preprocessing.bridge_bases import _GPURequiredBridge

    assert issubclass(Prep_TABSIL15, _GPURequiredBridge)
    assert inspect.signature(TabSil15Model).parameters["random_state"].default == 0


def test_random_state_reaches_the_ensemble(tabsil15):
    X, y = _data(classes=["A", "B", "C"])
    assert tabsil15(random_state=3).fit(X, y).model_.random_state == 3
    X, y = _data()
    assert tabsil15(random_state=5).fit(X, y).model_.random_state == 5


def test_wide_spectra_are_split_over_the_members(tabsil15):
    """A spectrum wider than 768 columns, as most Raman datasets are, fits without dropping the task."""
    X, y = _data(n=40, f=2000)
    pred = tabsil15().fit(X, y).predict(X)
    assert pred.shape == (len(X),) and np.isfinite(pred).all()


def test_fits_are_deterministic(tabsil15):
    X, y = _data(classes=["A", "B", "C"])
    a = tabsil15().fit(X, y).predict_proba(X)
    b = tabsil15().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(a, b, atol=1e-3)  # same members; bfloat16 kernels on CUDA
