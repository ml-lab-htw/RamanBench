"""Tests for FlexTabModel (FlexTab, needs the ``flextab`` package, Python 3.12 and torch 2.10).

The checkpoint and the sentence embedder come from the Hugging Face Hub on first use, so the real-model tests are skipped when
``flextab`` is not installed; the registration tests need only the repo and AutoGluon.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("autogluon")

from raman_bench.models.custom.flextab.model import (  # noqa: E402
    EMBEDDER_REVISION,
    HUB_REVISION,
    FlexTabModel,
    Prep_FLEXTAB,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _data(n=60, f=12, classes=None, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, f).astype(np.float32)
    if classes is None:
        return X, (X[:, 0] + 0.1 * rng.randn(n)).astype(np.float32)
    y = np.asarray(classes)[np.arange(n) % len(classes)]
    X[:, 0] += 2.0 * (np.arange(n) % len(classes))
    return X, y


def test_registered_as_a_gpu_model_under_its_own_key():
    from raman_bench.models.discover import discover_custom_models

    info = discover_custom_models()["FLEXTAB"]
    assert info.model_cls is Prep_FLEXTAB and info.display_name == "FlexTab" and info.compute == "gpu"
    assert "FLEXTAB" in json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    assert "FLEXTAB" in json.loads((REPO_ROOT / "configs" / "v1" / "scope_default.json").read_text())["models"]
    inst = Prep_FLEXTAB.__new__(Prep_FLEXTAB)
    assert inst.get_minimum_resources(is_gpu_available=True).get("num_gpus", 0) >= 1


def test_downloads_are_pinned_to_hub_commits():
    """A tag or branch can be moved; a commit cannot."""
    assert re.fullmatch(r"[0-9a-f]{40}", HUB_REVISION) and re.fullmatch(r"[0-9a-f]{40}", EMBEDDER_REVISION)
    assert re.search(r"@[0-9a-f]{40}$", (REPO_ROOT / "requirements-git-flextab.txt").read_text().strip())


@pytest.fixture(scope="module")
def flextab():
    pytest.importorskip("flextab")
    return FlexTabModel


def test_pinned_hub_requests_the_pinned_revisions(flextab, monkeypatch):
    import flextab.flextab as flextab_module

    from raman_bench.models.custom.flextab.model import _pinned_hub

    seen = {}
    monkeypatch.setattr(flextab_module, "hf_hub_download", lambda **kw: seen.update(kw) or "x")
    with _pinned_hub():
        flextab_module.hf_hub_download(repo_id="SAP/FlexTab", filename="flextab_v1_0_0.pt")
    assert seen["revision"] == HUB_REVISION


@pytest.mark.parametrize("classes", [["A", "B"], ["A", "B", "C"]])
def test_classification(flextab, classes):
    X, y = _data(n=70, classes=classes)
    m = flextab(bagging=1, max_context_size=64, device="cpu").fit(X[:50], y[:50])
    proba = m.predict_proba(X[50:])
    assert proba.shape == (20, len(classes)) and np.allclose(proba.sum(1), 1, atol=1e-4)
    assert set(m.predict(X[50:])) <= set(classes)


def test_regression(flextab):
    X, y = _data(n=80)
    m = flextab(bagging=1, max_context_size=64, device="cpu").fit(X[:60], y[:60])
    pred = m.predict(X[60:])
    assert pred.shape == (20,) and np.isfinite(pred).all() and np.corrcoef(pred, y[60:])[0, 1] > 0.5
    with pytest.raises(AttributeError):
        m.predict_proba(X[60:])
