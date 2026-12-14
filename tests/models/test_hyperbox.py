"""Tests for HyperboxModel (Hyperbox, Rust GBDT auto-ensemble, needs ``hyperbox-gbdt``).

The real-model tests are skipped when ``hyperbox_gbdt`` is not installed; the registration tests need only the repo and
AutoGluon.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("autogluon")  # the model registry imports the wrapped models

from raman_bench.models.custom.hyperbox.model import HyperboxModel, Prep_HYPERBOX, cpu_limit  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def _data(n=120, f=8, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, f).astype(np.float32)
    return X, (2 * X[:, 0] + 0.1 * rng.randn(n)).astype(np.float64)


def test_registered_as_a_cpu_model_for_both_problem_types():
    from raman_bench.models.discover import discover_custom_models
    from raman_bench.preprocessing.wrapped_models import CLASSIFICATION_ONLY_MODELS, REGRESSION_ONLY_MODELS

    info = discover_custom_models()["HYPERBOX"]
    assert info.model_cls is Prep_HYPERBOX and info.display_name == "Hyperbox" and info.compute == "cpu"
    assert "HYPERBOX" not in CLASSIFICATION_ONLY_MODELS | REGRESSION_ONLY_MODELS
    assert "HYPERBOX" not in json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    assert "HYPERBOX" in json.loads((REPO_ROOT / "configs" / "v1" / "scope_default.json").read_text())["models"]


def test_the_package_default_preset_is_used():
    assert HyperboxModel().mode == "standard"


def test_regression_predicts_the_signal():
    pytest.importorskip("hyperbox_gbdt")
    X, y = _data()
    pred = HyperboxModel(mode="fast", n_jobs=2).fit(X[:90], y[:90]).predict(X[90:])
    assert pred.shape == (30,) and np.corrcoef(pred, y[90:])[0, 1] > 0.9


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classification_gives_probabilities_over_the_seen_classes(n_classes):
    pytest.importorskip("hyperbox_gbdt")
    X, y = _data()
    labels = np.digitize(y, np.quantile(y, np.linspace(0, 1, n_classes + 1)[1:-1]))
    est = HyperboxModel(mode="fast", n_jobs=2).fit(X[:90], labels[:90])
    proba = est.predict_proba(X[90:])
    assert proba.shape == (30, n_classes) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert list(est.classes_) == list(range(n_classes))
    assert (proba.argmax(axis=1) == labels[90:]).mean() > 0.7


def test_the_seed_changes_the_fit_only_through_random_state():
    pytest.importorskip("hyperbox_gbdt")
    X, y = _data()
    a = HyperboxModel(mode="fast", n_jobs=1, random_state=1).fit(X, y).predict(X)
    b = HyperboxModel(mode="fast", n_jobs=1, random_state=1).fit(X, y).predict(X)
    assert np.allclose(a, b)


def test_cpu_limit_reads_the_cgroup_quota(tmp_path):
    f = tmp_path / "cpu.max"
    f.write_text("1600000 100000\n")
    assert cpu_limit(f) == 16
    f.write_text("150000 100000\n")
    assert cpu_limit(f) == 1  # at least one CPU
    f.write_text("max 100000\n")
    assert cpu_limit(f) is None  # no quota
    assert cpu_limit(tmp_path / "missing") is None  # no cgroup v2 (a laptop)
