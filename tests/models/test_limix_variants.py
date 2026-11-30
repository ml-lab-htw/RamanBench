"""LimiX-2-1016 (``Prep_LIMIX2_1016``) and LimiX-2M (``Prep_LIMIX_2M``): newer LimiX models with their own keys, so their
results never share a folder with LIMIX2 / LIMIX. See ``wrapped_models.py`` for the reasoning.

Fitting needs a GPU (LimiX-2 imports ``triton``); these tests check the wiring that a fit relies on.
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


def _classes():
    from raman_bench.preprocessing import wrapped_models as wm

    if wm.Prep_LIMIX2_1016 is None or wm.Prep_LIMIX_2M is None:
        pytest.skip("LimiX models unavailable in this tabarena build")
    return wm.Prep_LIMIX2_1016, wm.Prep_LIMIX_2M


def test_own_keys_and_result_folders():
    from raman_bench.preprocessing.wrapped_models import PREPROCESSED_MODELS, Prep_LIMIX, Prep_LIMIX2

    v1016, v2m = _classes()
    assert PREPROCESSED_MODELS["LIMIX2-1016"] is v1016 and PREPROCESSED_MODELS["LIMIX-2M"] is v2m
    names = {c.ag_name for c in (v1016, v2m, Prep_LIMIX2, Prep_LIMIX)}
    keys = {c.ag_key for c in (v1016, v2m, Prep_LIMIX2, Prep_LIMIX)}
    assert len(names) == 4 and len(keys) == 4  # a shared folder would let run_cached return the other checkpoint's folds


def test_generators_resolve(run_experiment):
    from raman_bench.experiment_utils import bag_experiment_kwargs
    from raman_bench.models.registry import infer_model_cls

    for key in ("LIMIX2-1016", "LIMIX-2M"):
        model_cls = infer_model_cls(key)
        gen = run_experiment._import_generator(key)
        assert gen.model_cls is model_cls
        experiments = gen.generate_all_bag_experiments(
            **bag_experiment_kwargs(num_random_configs=0, time_limit=60, num_bag_folds=2, scratch_dir=None)
        )
        assert experiments[0].method_kwargs["model_cls"] is model_cls


def test_1016_is_tabarenas_model():
    """Same checkpoint and code as TabArena's LimiX-2; only the keys differ."""
    import tabarena.models.limix_2.model as upstream

    v1016, _ = _classes()
    assert upstream._HF_REPO == "stable-ai/LimiX-2-1016"
    assert v1016.prefetch_weights.__func__ is upstream.LimiX2Model.prefetch_weights.__func__


def test_limix_package_pin_matches_tabarena():
    """TabArena's wrapper is written against one commit of the LimiX package. An older one (774aa3e) fits its
    preprocessing on training and query rows together, so predictions depend on the other test rows."""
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


def test_limix_runs_without_retrieval_under_its_own_result_name():
    from raman_bench.preprocessing.wrapped_models import Prep_LIMIX

    if Prep_LIMIX is None:
        pytest.skip("LimiX is not available in this tabarena")
    assert Prep_LIMIX.ag_name == "RamanBench-LimiX-NoRetrieval"  # never the cached results of the retrieval runs
    for problem_type in ("multiclass", "regression"):
        model = Prep_LIMIX(problem_type=problem_type)
        model._init_params()
        config = model._get_model_params()["inference_config"]
        assert config and not any(p["retrieval_config"]["use_retrieval"] for p in config)


def test_2m_defaults_to_its_checkpoint_and_configs(monkeypatch):
    _, v2m = _classes()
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

    _classes()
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
    for cls in _classes():
        aux = cls(problem_type="multiclass")._get_default_auxiliary_params()
        assert aux["max_classes"] is None and aux["max_rows"] is None and aux["max_features"] is None
        assert pickle.loads(pickle.dumps(cls)) is cls


def test_leaderboard_and_scope_entries():
    import json

    from raman_bench.plotting import models as model_info

    scope = json.loads((REPO_ROOT / "configs" / "v1" / "scope_default.json").read_text())
    gpu = json.loads((REPO_ROOT / "cluster" / "gpu_models.json").read_text())
    for key in ("LIMIX2-1016", "LIMIX-2M", "FTFM"):
        assert key in gpu, key
        assert model_info.category(key) == "Tabular Foundation"
        assert model_info.provider(key) != key  # an organisation, not the model's own key
    assert model_info.provider("LIMIX2-1016") == model_info.provider("LIMIX2") == model_info.provider("LIMIX-2M")
    assert "LimiX-2" in model_info.display_name("LIMIX2-1016") and model_info.display_name("LIMIX-2M") == "LimiX-2M"
    # v1 shows the new checkpoint next to the published LiMiX-2; benchmark v2 runs only the new one
    v2 = json.loads((REPO_ROOT / "configs" / "v2" / "scope_default.json").read_text())["models"]
    assert "LIMIX2" in scope["models"] and "LIMIX2-1016" in scope["models"]
    assert "LIMIX2-1016" in v2 and "LIMIX2" not in v2
