"""LightPFN-2 (lightpfn 2.0.1) is registered next to LightPFN 1.5.1; needs a tabarena that has ``models.lightpfn_2``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("autogluon")

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_registered_next_to_lightpfn():
    scope = json.loads((REPO_ROOT / "configs" / "v1" / "scope_default.json").read_text())
    assert "LIGHTPFN" in scope["models"] and "LIGHTPFN2" in scope["models"]
    gpu = json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    assert "LIGHTPFN2" in gpu


def test_prep_class_and_generator():
    pytest.importorskip("tabarena.models.lightpfn_2.model")
    from raman_bench.models.generate.lightpfn_2 import gen_lightpfn_2
    from raman_bench.preprocessing.wrapped_models import CLASSIFICATION_ONLY_MODELS, Prep_LIGHTPFN2

    assert Prep_LIGHTPFN2.ag_key == "LIGHTPFN2"
    assert "LIGHTPFN2" not in CLASSIFICATION_ONLY_MODELS  # it has a regressor
    (experiment,) = gen_lightpfn_2.generate_all_bag_experiments(num_random_configs=0)
    assert experiment.model_cls is Prep_LIGHTPFN2 if hasattr(experiment, "model_cls") else True
