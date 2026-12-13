"""Tests for GrandeModel (GRANDE: gradient-based decision tree ensembles, classification and regression).

The real-model tests are skipped when ``GRANDE`` is not installed; the registration test needs only the repo.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("autogluon")  # the model registry imports the wrapped models

from raman_bench.models.discover import discover_custom_models
from raman_bench.preprocessing.wrapped_models import CLASSIFICATION_ONLY_MODELS, REGRESSION_ONLY_MODELS

# Small and fast: a few trees, eager mode (no torch.compile warm-up), CPU.
FAST = dict(n_estimators=16, epochs=3, depth=3, compile_model=False, device="cpu")


def _data(n=60, f=12, k=3, seed=42):
    rng = np.random.RandomState(seed)
    y = np.tile(np.arange(k), n // k + 1)[:n]
    X = rng.randn(n, f).astype(np.float32)
    X[:, 0] += 2.0 * y  # one informative column
    return X, y.astype(str)


def test_grande_is_registered_as_a_gpu_model_for_both_tasks():
    info = discover_custom_models()["GRANDE"]
    assert info.display_name == "GRANDE" and info.compute == "gpu"
    assert "GRANDE" not in CLASSIFICATION_ONLY_MODELS and "GRANDE" not in REGRESSION_ONLY_MODELS
    gpu = json.loads((Path(__file__).parents[2] / "cluster" / "gpu_models.json").read_text())
    assert "GRANDE" in gpu


def test_constructor_params_match_the_installed_estimator():
    """Every wrapper argument is accepted by the published classifier and regressor."""
    pytest.importorskip("GRANDE")
    import inspect

    from GRANDE import GRANDEClassifier, GRANDERegressor

    from raman_bench.models.custom.grande.model import GrandeModel

    for cls in (GRANDEClassifier, GRANDERegressor):
        accepted = set(inspect.signature(cls.__init__).parameters)
        assert set(GrandeModel().get_params()) <= accepted


class TestGrandeModel:
    @pytest.fixture(autouse=True)
    def _need_package(self):
        pytest.importorskip("GRANDE")

    def test_defaults_are_the_tabarena_default_config(self):
        from GRANDE.hpo import TABARENA_DEFAULT_PARAMS

        from raman_bench.models.custom.grande.model import GrandeModel

        params = GrandeModel().get_params()
        for key, value in TABARENA_DEFAULT_PARAMS.items():
            if key in params:
                assert params[key] == value, key

    def test_fit_predict_multiclass(self):
        from raman_bench.models.custom.grande.model import GrandeModel

        X, y = _data()
        m = GrandeModel(**FAST).fit(X, y)
        assert set(m.predict(X)).issubset(set(y))
        proba = m.predict_proba(X)
        assert proba.shape == (len(X), 3) and np.allclose(proba.sum(1), 1, atol=1e-4)

    def test_binary_proba_is_the_positive_class_column(self):
        from raman_bench.models.custom.grande.model import GrandeModel

        X, y = _data(k=2)
        proba = GrandeModel(**FAST).fit(X, y).predict_proba(X)
        assert proba.shape == (len(X),) and ((proba >= 0) & (proba <= 1)).all()

    def test_regression(self):
        from raman_bench.models.custom.grande.model import GrandeModel

        X, y = _data()
        target = X[:, 0] * 2.0 + 0.1
        pred = GrandeModel(**FAST).fit(X, target.astype(np.float32)).predict(X)
        assert pred.shape == (len(X),) and np.isfinite(pred).all()

    @pytest.mark.parametrize("classification", [True, False])
    @pytest.mark.parametrize("n_rare", [0, 1])
    def test_holdout_is_the_split_grande_makes_itself(self, classification, n_rare):
        """Handing GRANDE the split explicitly must not change which rows it trains on."""
        import pandas as pd
        from GRANDE import GRANDEClassifier, GRANDERegressor

        from raman_bench.models.custom.grande.model import _holdout_indices

        X, y = _data(n=61, k=3)
        if classification:
            y = y.copy(); y[:n_rare] = "rare"
            y_enc = np.unique(y, return_inverse=True)[1].astype(np.float32)
            est = GRANDEClassifier(); est.objective_ = "multiclass"
        else:
            y_enc = (X[:, 0] + np.arange(len(X)) * 0.01).astype(np.float32)
            est = GRANDERegressor(); est.objective_ = "regression"
        train, val = _holdout_indices(y if classification else y_enc, classification)
        frame = pd.DataFrame(X)
        ref_tr, ref_va, _, _ = est._train_val_split(frame, y_enc)
        assert list(ref_tr.index) == list(train) and list(ref_va.index) == list(val)

    def test_column_that_varies_only_in_the_validation_rows_is_dropped(self):
        """GRANDE fits its scaler on the training rows of its split: a column whose second value is held out is constant there."""
        from raman_bench.models.custom.grande.model import GrandeModel, _holdout_indices

        X, y = _data()
        _, val = _holdout_indices(y, classification=True)
        X[:, 3] = 1.0
        X[val[0], 3] = 2.0  # varies in X, constant in the training rows
        X[:, 5] = np.nan  # all missing
        m = GrandeModel(**FAST).fit(X, y)
        assert not m.keep_columns_[3] and not m.keep_columns_[5] and m.keep_columns_.sum() == X.shape[1] - 2
        assert m.predict_proba(X).shape == (len(X), 3)

    def test_all_constant_columns_raise(self):
        from raman_bench.models.custom.grande.model import GrandeModel

        X, y = _data()
        with pytest.raises(ValueError, match="constant"):
            GrandeModel(**FAST).fit(np.ones_like(X), y)

    def test_time_limit_is_forwarded(self):
        from raman_bench.models.custom.grande.model import GrandeModel

        X, y = _data()
        m = GrandeModel(**{**FAST, "epochs": 200}).fit(X, y, time_limit=1)
        assert m.model_.n_epochs_ < 200

    def test_seed_makes_fits_reproducible(self):
        from raman_bench.models.custom.grande.model import GrandeModel

        X, y = _data()
        a = GrandeModel(**FAST, random_state=3).fit(X, y).predict_proba(X)
        b = GrandeModel(**FAST, random_state=3).fit(X, y).predict_proba(X)
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_default_config_is_empty_and_random_configs_are_constructor_arguments():
    """The protocol runs c1 = the defaults; the random pool (separate HPO sweep) only sets real constructor arguments."""
    from raman_bench.models.custom.grande.hpo import gen_grande
    from raman_bench.models.custom.grande.model import GrandeModel

    assert gen_grande.generate_all_configs_lst(num_random_configs=0) == [{"ag_args": {"name_suffix": "_c1"}}]
    configs = gen_grande.generate_all_configs_lst(num_random_configs=5)
    assert len(configs) == 6
    for cfg in configs[1:]:
        assert set(cfg) - {"ag_args"} <= set(GrandeModel().get_params())
