"""The runner's default bagging must be the protocol's, so a bare ``run_experiment.py`` call reproduces the published sweep."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("tabarena")

from raman_bench.compare import load_protocol  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_run_experiment():
    spec = importlib.util.spec_from_file_location(
        "_run_experiment_under_test_bag_folds", REPO_ROOT / "scripts" / "run_experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_num_bag_folds_is_the_protocols():
    assert _load_run_experiment().DEFAULT_NUM_BAG_FOLDS == load_protocol()["num_bag_folds"]
