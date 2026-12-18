"""Tests for Prep_EXAONE_TABULAR_V15 (EXAONE Tabular 1.5).

A CUDA-only in-context model whose weights come from Hugging Face on first fit, so, like the 1.0 test, this checks the
wrapper's structure and registration, not a fit. It needs a tabarena that has ``models.exaone_tabular.model_v15``
(autogluon/tabarena#798).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("autogluon")
pytest.importorskip("tabarena.models.exaone_tabular.model_v15")

from raman_bench.models.custom.ta_exaone_tabular_v15.model import (  # noqa: E402
    EXAONETabularV15Model,
    Prep_EXAONE_TABULAR_V15,
)
from raman_bench.preprocessing.mixin import RamanPreprocessingMixin  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ag_key_and_name_set():
    assert Prep_EXAONE_TABULAR_V15.ag_key == "TA-EXAONE-TABULAR-1.5"
    assert Prep_EXAONE_TABULAR_V15.ag_name == "TA-EXAONE-Tabular-1.5"


def test_reuses_tabarena_model_and_raman_preprocessing():
    assert issubclass(Prep_EXAONE_TABULAR_V15, EXAONETabularV15Model)
    assert issubclass(Prep_EXAONE_TABULAR_V15, RamanPreprocessingMixin)


def test_supports_classification_and_regression():
    assert set(Prep_EXAONE_TABULAR_V15._supported_problem_types) >= {"binary", "multiclass", "regression"}


def test_generator_has_one_default_config():
    from raman_bench.models.custom.ta_exaone_tabular_v15.hpo import gen_ta_exaone_tabular_v15

    experiments = gen_ta_exaone_tabular_v15.generate_all_bag_experiments(num_random_configs=0)
    assert len(experiments) == 1


def test_registered_next_to_version_1_0():
    scope = json.loads((REPO_ROOT / "configs" / "v1" / "scope_default.json").read_text())
    assert "TA-EXAONE-TABULAR" in scope["models"] and "TA-EXAONE-TABULAR-1.5" in scope["models"]
    gpu = json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    assert "TA-EXAONE-TABULAR-1.5" in gpu
