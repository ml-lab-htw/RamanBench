"""LimiX-2M (``Prep_LIMIX_2M``): the small LimiX, with its own key, so its results never share a folder with LIMIX.
See ``wrapped_models.py`` for the reasoning. Fitting needs a GPU; these tests check the wiring that a fit relies on.
"""

from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import pytest

pytest.importorskip("tabarena")

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run_experiment():
    spec = importlib.util.spec_from_file_location("_run_experiment_limix", REPO_ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _limix_2m():
    from raman_bench.preprocessing import wrapped_models as wm

    if wm.Prep_LIMIX_2M is None:
        pytest.skip("LimiX models unavailable in this tabarena build")
    return wm.Prep_LIMIX_2M


def test_own_key_and_result_folder():
    from raman_bench.preprocessing.wrapped_models import PREPROCESSED_MODELS, Prep_LIMIX, Prep_LIMIX2

    v2m = _limix_2m()
    assert PREPROCESSED_MODELS["LIMIX-2M"] is v2m
    classes = (v2m, Prep_LIMIX2, Prep_LIMIX)
    # a shared folder would let run_cached return another model's folds
    assert len({c.ag_name for c in classes}) == 3 and len({c.ag_key for c in classes}) == 3
    assert Prep_LIMIX.ag_name == "RamanBench-LimiX"  # the name of the published v1 results


def test_generator_resolves(run_experiment):
    from raman_bench.experiment_utils import bag_experiment_kwargs
    from raman_bench.models.registry import infer_model_cls

    model_cls = infer_model_cls("LIMIX-2M")
    gen = run_experiment._import_generator("LIMIX-2M")
    assert gen.model_cls is model_cls
    experiments = gen.generate_all_bag_experiments(
        **bag_experiment_kwargs(num_random_configs=0, time_limit=60, num_bag_folds=2, scratch_dir=None)
    )
    assert experiments[0].method_kwargs["model_cls"] is model_cls


def test_1016_is_tabarenas_model_under_its_own_name(run_experiment):
    """TabArena's LimiX-2 code and checkpoint; its results never land in the published LimiX-2 folder."""
    import tabarena.models.limix_2.model as upstream

    from raman_bench.preprocessing.wrapped_models import PREPROCESSED_MODELS, Prep_LIMIX2, Prep_LIMIX2_1016

    if Prep_LIMIX2_1016 is None:
        pytest.skip("LimiX-2 is not available in this tabarena")
    assert PREPROCESSED_MODELS["LIMIX2-1016"] is Prep_LIMIX2_1016
    assert Prep_LIMIX2_1016.ag_name == "RamanBench-LimiX2-1016" != Prep_LIMIX2.ag_name
    assert upstream._HF_REPO == "stable-ai/LimiX-2-1016"
    assert run_experiment._import_generator("LIMIX2-1016").model_cls is Prep_LIMIX2_1016
    assert pickle.loads(pickle.dumps(Prep_LIMIX2_1016)) is Prep_LIMIX2_1016


def test_limix_package_pin_matches_tabarena():
    """An older package (774aa3e) fits LimiX-2's preprocessing on training and query rows together."""
    from tabarena.models.limix_2.info import limix_2_info

    (wanted,) = [line for line in limix_2_info.pip_extra if line.startswith("LimiX @")]
    lines = (REPO_ROOT / "requirements-git-nodeps.txt").read_text().splitlines()
    (pinned,) = [line for line in lines if line.startswith("LimiX @")]
    assert pinned.split(";")[0].strip() == wanted


def test_2m_cache_folder_falls_back_when_unwritable(monkeypatch, tmp_path):
    from raman_bench.preprocessing.wrapped_models import _redirect_limix_cache

    class Predictor:
        class CacheManager:
            def __init__(self, cache_dir="/mnt/public/infe_cache"):
                if cache_dir.startswith("/mnt/"):
                    raise PermissionError(cache_dir)
                self.cache_dir = cache_dir

    monkeypatch.setenv("HOME", str(tmp_path))
    _redirect_limix_cache(Predictor)
    _redirect_limix_cache(Predictor)  # idempotent
    assert Predictor.CacheManager().cache_dir == str(tmp_path / ".cache" / "limix" / "infe_cache")


def test_2m_defaults_to_its_checkpoint_and_configs(monkeypatch):
    v2m = _limix_2m()
    monkeypatch.setattr(v2m, "prefetch_weights", classmethod(lambda cls: "/cache/LimiX-1_2M.ckpt"))
    def params(problem_type, **hyperparameters):
        model = v2m(problem_type=problem_type, hyperparameters=hyperparameters or None)
        model._init_params()  # as before a fit: the user's hyperparameters become the model's parameters
        return model._get_model_params()

    cls_params, reg_params = params("multiclass"), params("regression")
    assert cls_params["model_path"] == reg_params["model_path"] == "/cache/LimiX-1_2M.ckpt"
    assert cls_params["inference_config"] != reg_params["inference_config"]  # the classification and the regression config
    # retrieval makes a prediction depend on the other test rows (test_limix_query_independence.py)
    assert not any(p["retrieval_config"]["use_retrieval"] for p in cls_params["inference_config"] + reg_params["inference_config"])
    custom = params("regression", inference_config=[{"x": 1}])
    assert custom["inference_config"] == [{"x": 1}]  # an explicit setting wins


def test_2m_checkpoint_goes_to_the_upstream_predictor(monkeypatch):
    """The network code vendored in TabArena cannot build the 2M checkpoint; every other checkpoint must keep using it."""
    from types import SimpleNamespace

    from raman_bench.preprocessing import wrapped_models as wm

    _limix_2m()
    calls = []
    module = SimpleNamespace(_build_and_fit_limix=lambda **kwargs: calls.append("vendored"))
    monkeypatch.setattr(wm, "_build_limix_2m_predictor", lambda **kwargs: calls.append("upstream"))
    wm._route_limix_2m(module)
    wm._route_limix_2m(module)  # idempotent
    module._build_and_fit_limix(model_path="/cache/snapshots/abc/LimiX-1_2M.ckpt")
    module._build_and_fit_limix(model_path="/cache/snapshots/def/LimiX-16M.ckpt")
    assert calls == ["upstream", "vendored"]

    import tabarena.models.limix.model as limix_module

    assert limix_module._build_and_fit_limix._routes_limix_2m  # installed on the module LimiXModel calls into


def test_class_caps_lifted_and_picklable():
    cls = _limix_2m()
    aux = cls(problem_type="multiclass")._get_default_auxiliary_params()
    assert aux["max_classes"] is None and aux["max_rows"] is None and aux["max_features"] is None
    assert pickle.loads(pickle.dumps(cls)) is cls


def test_leaderboard_and_scope_entries():
    import json

    from raman_bench.plotting import models as model_info

    scope = json.loads((REPO_ROOT / "configs" / "v1" / "scope_default.json").read_text())
    gpu = json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    for key in ("LIMIX2-1016", "LIMIX-2M", "FTFM"):
        assert key in gpu and key in scope["models"], key
        assert model_info.category(key) == "Tabular Foundation"
        assert model_info.provider(key) != key  # an organisation, not the model's own key
    assert model_info.provider("LIMIX2") == model_info.provider("LIMIX-2M")
    assert model_info.display_name("LIMIX-2M") == "LimiX-2M"
    assert model_info.display_name("LIMIX2-1016") == "LimiX-2-1016"
    assert "LIMIX2" in scope["models"]
