"""Tests for TabPOINTModel (TabPOINT, needs the ``tabpoint`` package, its weights and a GPU).

The real-model tests are skipped when ``tabpoint`` is not installed, when no GPU is present or when TABPOINT_CHECKPOINT (the
weights folder with config.json and model.safetensors) is not set; the registration tests need only the repo and AutoGluon.
On a GPU the real-model tests need FlashAttention-4, as every fit of the wrapper does.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("autogluon")  # the model registry imports the wrapped models

from raman_bench.models.custom.tabpoint.model import Prep_TABPOINT, TabPOINTModel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def _data(n=60, f=12, classes=None, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, f).astype(np.float32)
    if classes is None:
        y = (X[:, 0] + 0.1 * rng.randn(n)).astype(np.float32)
    else:
        y = np.asarray(classes)[np.arange(n) % len(classes)]
        X[:, 0] += 4.0 * (np.arange(n) % len(classes))  # one clearly informative column
    return X, y


def test_registered_as_a_gpu_model_under_its_own_key():
    from raman_bench.models.discover import discover_custom_models

    info = discover_custom_models()["TABPOINT"]
    assert (
        info.model_cls is Prep_TABPOINT
        and info.display_name == "TabPOINT"
        and info.compute == "gpu"
    )
    gpu = json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    assert "TABPOINT" in gpu
    inst = Prep_TABPOINT.__new__(Prep_TABPOINT)
    assert inst.get_minimum_resources(is_gpu_available=True).get("num_gpus", 0) >= 1


def test_the_weights_are_a_fixed_commit():
    import re

    from raman_bench.models.custom.tabpoint.model import HF_CHECKPOINT

    assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", HF_CHECKPOINT)


def test_the_fixed_configuration():
    """One configuration, no search space; the wide-and-short rule is part of it."""
    from raman_bench.models.custom.tabpoint.hpo import gen_tabpoint

    assert gen_tabpoint.manual_configs == [{}]
    model = TabPOINTModel()
    assert model.column_subsets_below_rows == 50 and model.checkpoint is None


@pytest.mark.parametrize(
    ("state", "gpu", "switch", "stops"),
    [
        ("not installed", True, None, True),
        ("failed", True, None, True),
        ("on", True, None, False),
        ("not installed", True, "1", False),  # the switch allows PyTorch's own kernel
        ("not installed", False, None, False),  # no GPU: the option does not act
    ],
)
def test_flash_attention_is_required_on_a_gpu(monkeypatch, state, gpu, switch, stops):
    package = pytest.importorskip("tabpoint")
    torch = pytest.importorskip("torch")
    from raman_bench.models.custom.tabpoint import model

    status = {"compile": "on", "flash_attention": state}
    monkeypatch.setattr(package, "speed_status", lambda: status)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    monkeypatch.delenv(model.ALLOW_PLAIN_ATTENTION_ENV, raising=False)
    if switch:
        monkeypatch.setenv(model.ALLOW_PLAIN_ATTENTION_ENV, switch)
    if stops:
        with pytest.raises(RuntimeError, match=model.ALLOW_PLAIN_ATTENTION_ENV):
            model._require_flash_attention()
    else:
        model._require_flash_attention()


@pytest.fixture(scope="module")
def tabpoint():
    pytest.importorskip("tabpoint")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not os.environ.get("TABPOINT_CHECKPOINT"):
        pytest.skip("TabPOINT needs a GPU and TABPOINT_CHECKPOINT")
    return TabPOINTModel


@pytest.mark.parametrize("classes", [["A", "B"], ["A", "B", "C"]])
def test_classification(tabpoint, classes):
    X, y = _data(classes=classes)
    m = tabpoint().fit(X, y)
    preds = m.predict(X)
    assert len(preds) == len(X) and set(preds).issubset(set(classes))
    assert (preds == y).mean() > 0.9  # one clearly informative column
    proba = m.predict_proba(X)
    if len(classes) == 2:
        assert proba.shape == (len(X),) and np.all((proba >= 0) & (proba <= 1))
    else:
        assert proba.shape == (len(X), len(classes))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_regression(tabpoint):
    X, y = _data()
    m = tabpoint().fit(X, y)
    preds = m.predict(X)
    assert preds.shape == (len(X),) and np.issubdtype(preds.dtype, np.floating)
    assert np.corrcoef(preds, y)[0, 1] > 0.9
    with pytest.raises(AttributeError):
        m.predict_proba(X)


def test_wide_spectra_with_few_rows_are_read_in_column_subsets(tabpoint):
    X, y = _data(n=24, f=1200, classes=["A", "B"])
    proba = tabpoint().fit(X, y).predict_proba(X[:5])
    assert proba.shape == (5,) and np.isfinite(proba).all()


def test_fits_are_deterministic(tabpoint):
    X, y = _data(classes=["A", "B", "C"])
    a = tabpoint().fit(X, y).predict_proba(X)
    b = tabpoint().fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
