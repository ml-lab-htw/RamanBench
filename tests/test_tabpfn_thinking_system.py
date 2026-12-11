"""TabPFN-3.5-Thinking as a system (raman_bench.systems._tabpfn_thinking) against a fake tabpfn-client.

Nothing is sent: the fake client records the calls. The point of the system is one thinking fit per outer fold
(no AutoGluon bagging), no groups sent to the API, and the API's rate limit waited out and not counted as a failure.
"""

import sys
import types

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tabarena")
pytest.importorskip("httpx")
pytest.importorskip("pyarrow")

from raman_bench.experiment_utils import build_task, run_cached  # noqa: E402
from raman_bench.systems import _tabpfn_thinking as system_module  # noqa: E402
from raman_bench.systems import get_system  # noqa: E402

RATE_LIMIT_HOUR = (
    "Fail to call submit_fit_job: [HTTP 429] Rate limit exceeded: at most 30 thinking_fit requests per hour "
    "are allowed. Retry in 3538s.. Report trace ID: abc"
)
USAGE_LIMIT = "Fail to call submit_fit_job: [HTTP 429] Monthly usage limit exceeded. Retry in 100s."


class _Calls:
    def __init__(self):
        self.inits, self.fits, self.predicts, self.sleeps = [], [], [], []
        self.fit_errors = []  # raised one per fit call, front first


@pytest.fixture
def fake_client(monkeypatch, tmp_path_factory):
    calls = _Calls()

    class _Estimator:
        def __init__(self, **kwargs):
            calls.inits.append(kwargs)
            self._last_meta = {"service": "fake"}
            self.model_id_ = "fake-model"

        def fit(self, X, y):
            if calls.fit_errors:
                raise calls.fit_errors.pop(0)
            calls.fits.append(list(X.columns))
            self._y = pd.Series(y)
            self.classes_ = sorted(self._y.unique())
            return self

        def predict(self, X):
            calls.predicts.append(len(X))
            return np.full(len(X), self._y.iloc[0] if self.classes_ else 0.0)

        def predict_proba(self, X):
            calls.predicts.append(len(X))
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

        def get_timings(self):
            return {"fit": {"fit_s": 2.0}, "predict": {"predict_s": 0.5}}

    class _Classifier(_Estimator):
        pass

    class _Regressor(_Estimator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.classes_ = []

        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = []
            self._y = pd.Series(y.astype(float))
            return self

        def predict(self, X):
            calls.predicts.append(len(X))
            return np.full(len(X), float(self._y.mean()))

    class _Service:
        @classmethod
        def get_settings(cls):
            return types.SimpleNamespace(
                max_model_limit=None,
                thinking_default_model_version="v3.5",
                thinking_model_limits={
                    "v3.5": types.SimpleNamespace(max_timeout_secs={"high": 7200.0}),
                    "v4": types.SimpleNamespace(max_timeout_secs={"high": 3600.0}),
                },
                thinking_max_timeout_secs=57600.0,
            )

    class _Retryable(Exception):
        pass

    root = types.ModuleType("tabpfn_client")
    root.TabPFNClassifier, root.TabPFNRegressor = _Classifier, _Regressor
    root.set_access_token = lambda token: None
    root.__version__ = "0.0-fake"
    client = types.ModuleType("tabpfn_client.client")
    client.ServiceClient = _Service
    errors = types.ModuleType("tabpfn_client.errors")
    errors.CappedRetryableServerError = errors.EmptyResponseError = errors.RetryableServerError = _Retryable
    monkeypatch.setitem(sys.modules, "tabpfn_client", root)
    monkeypatch.setitem(sys.modules, "tabpfn_client.client", client)
    monkeypatch.setitem(sys.modules, "tabpfn_client.errors", errors)
    monkeypatch.setenv("TABPFN_TOKEN", "test-token")
    monkeypatch.setenv(system_module.INTERVAL_ENV, "0")
    monkeypatch.setenv(system_module.PACING_FILE_ENV, str(tmp_path_factory.mktemp("pacing") / "last_fit"))
    monkeypatch.setattr(system_module.time, "sleep", lambda s: calls.sleeps.append(s))
    return calls


def _task(problem_type, n=60, grouped=False, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"{400 + i}" for i in range(8)])
    if grouped:  # the label must stay the last column (build_task reads it from there)
        df["_group_id"] = np.repeat(np.arange(n // 3), 3)
    if problem_type == "classification":
        df["target"] = np.tile(["a", "b", "c"], n // 3)
    else:
        df["target"] = df["400"] * 2 + rng.normal(size=n)
    return build_task(
        dataset_name="toy", target_idx=0, df=df, raw_targets=df[["target"]].to_numpy(),
        problem_type=problem_type, n_repeats=1, n_splits=3,
    )


def _run(tmp_path, problem_type, grouped=False, system_key="tabpfn-v3.5-thinking"):
    from tabarena.benchmark.experiment.experiment_constructor import ExternalSystemExperiment

    system = get_system(system_key)
    task_name, task = _task(problem_type, grouped=grouped)
    experiment = ExternalSystemExperiment(
        name=system.result_dir,
        system_cls=system.load_cls(),
        system_hyperparameters=dict(system.hyperparameters),
        method_kwargs={"fit_kwargs": {"time_limit": None, "num_cpus": 1}},
        experiment_kwargs={"require_warmup": False},
    )
    return run_cached(experiment, task_name=task_name, task_wrapper=task, repeat=0, fold=1, results_dir=str(tmp_path))


@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_one_thinking_fit_per_outer_fold(fake_client, tmp_path, problem_type):
    out = _run(tmp_path, problem_type)

    assert len(fake_client.fits) == 1 and len(fake_client.inits) == 1  # one fit: no bag children, no refit
    (init,) = fake_client.inits
    assert init["thinking_effort"] == "high" and init["thinking_timeout_s"] == 7200.0  # the API's cap, not the 600 s budget
    assert init["thinking_metric"] and isinstance(init["random_state"], int)
    assert out["framework"] == "TabPFN-V3.5-Thinking-high"
    assert out["method_metadata"]["effort"] == "high" and out["method_metadata"]["api_fit_s"] == 2.0
    assert out["method_metadata"]["api_calls"][0]["call"] == "fit"
    sa = out["simulation_artifacts"]  # test predictions are stored like every other v1 result
    assert len(sa["y_test_idx"]) == sum(fake_client.predicts)


def test_max_effort_system_asks_for_max_and_the_servers_overall_cap(fake_client, tmp_path):
    out = _run(tmp_path, "regression", system_key="tabpfn-v3.5-thinking-max")

    (init,) = fake_client.inits
    assert init["thinking_effort"] == "max"
    assert init["thinking_timeout_s"] == 57600.0  # the fake server lists no cap for max: the overall one
    assert out["framework"] == "TabPFN-V3.5-Thinking-max" and out["method_metadata"]["effort"] == "max"


def test_groups_are_not_sent(fake_client, tmp_path):
    _run(tmp_path, "regression", grouped=True)

    (columns,) = fake_client.fits
    assert "_group_id" not in columns and columns == [str(400 + i) for i in range(8)]
    (init,) = fake_client.inits
    assert not {"group_col", "time_col", "group_time_col"} & set(init)


def test_rate_limit_refusals_are_waited_out(fake_client, tmp_path):
    fake_client.fit_errors = [RuntimeError(RATE_LIMIT_HOUR), RuntimeError(RATE_LIMIT_HOUR)]
    out = _run(tmp_path, "regression")

    assert len(fake_client.fits) == 1
    assert fake_client.sleeps.count(3539.0) == 2  # the server's wait plus a second, twice
    assert out["method_metadata"]["api_calls"][0]["rate_limit_refusals"] == 2


def test_usage_limit_is_not_retried(fake_client, tmp_path):
    fake_client.fit_errors = [RuntimeError(USAGE_LIMIT)]
    with pytest.raises(RuntimeError, match="usage limit"):
        _run(tmp_path, "regression")

    assert not fake_client.fits and 101.0 not in fake_client.sleeps


def test_wide_spectra_are_binned_the_same_for_fit_and_predict(fake_client, tmp_path, monkeypatch):
    monkeypatch.setattr(system_module, "MAX_COLUMNS", 5)  # the task has 8 columns
    _run(tmp_path, "regression")

    (columns,) = fake_client.fits
    assert columns == [f"f{i}" for i in range(5)]
    assert system_module._bin(pd.DataFrame(np.zeros((2, 5)))).shape == (2, 5)  # not wider: left alone


def test_rate_limit_wait_only_for_request_limits():
    assert system_module.rate_limit_wait(RuntimeError(RATE_LIMIT_HOUR)) == 3539.0
    assert system_module.rate_limit_wait(RuntimeError(USAGE_LIMIT)) is None
    assert system_module.rate_limit_wait(RuntimeError("HTTP 500")) is None


def test_fits_are_paced_through_one_lock_file(monkeypatch, tmp_path):
    sleeps = []
    monkeypatch.setattr(system_module.time, "sleep", sleeps.append)
    monkeypatch.setenv(system_module.PACING_FILE_ENV, str(tmp_path / "last_fit"))
    monkeypatch.setenv(system_module.INTERVAL_ENV, "125")

    system_module.wait_for_fit_slot()  # the first fit goes at once
    system_module.wait_for_fit_slot()  # the second waits out the interval (another process would, too)

    assert len(sleeps) == 1 and sleeps[0] == pytest.approx(125, abs=1)


@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_tabpfn4_is_one_pinned_plain_fit_without_thinking_arguments(fake_client, tmp_path, problem_type):
    out = _run(tmp_path, problem_type, system_key="tabpfn-v4")

    assert len(fake_client.fits) == 1 and len(fake_client.inits) == 1  # one fit per outer fold, no bag children
    (init,) = fake_client.inits
    assert init["model_path"] == "v4_default"  # pinned, not the client's default
    assert isinstance(init["random_state"], int)
    assert not any(k.startswith("thinking") for k in init)
    assert out["framework"] == "TabPFN-V4" and out["method_metadata"]["api_calls"][0]["call"] == "fit"
    assert out["method_metadata"]["api_server_info"] == {"service": "fake"}  # the server's model file is stored
    assert len(out["simulation_artifacts"]["y_test_idx"]) == sum(fake_client.predicts)


def test_tabpfn4_fits_are_not_paced_but_refusals_are_waited_out(fake_client, tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(system_module, "wait_for_fit_slot", lambda: waits.append(1))
    fake_client.fit_errors.append(RuntimeError("HTTP 429: Rate limit exceeded. Retry in 7 s"))

    _run(tmp_path, "classification", system_key="tabpfn-v4")

    assert not waits and len(fake_client.fits) == 1
    assert 8.0 in fake_client.sleeps  # the server's wait plus one second


def test_tabpfn4_without_a_key_names_itself(fake_client, tmp_path, monkeypatch):
    monkeypatch.delenv("TABPFN_TOKEN")

    with pytest.raises(Exception, match="TabPFN-4 needs its API key"):
        _run(tmp_path, "classification", system_key="tabpfn-v4")


@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_tabpfn4_thinking_is_the_thinking_system_with_the_model_pinned(fake_client, tmp_path, problem_type):
    out = _run(tmp_path, problem_type, system_key="tabpfn-v4-thinking")

    assert len(fake_client.fits) == 1  # one thinking fit per outer fold, no bagging
    (init,) = fake_client.inits
    assert init["model_path"] == "v4_default"  # pinned, not the client's default
    assert init["thinking_effort"] == "high"
    assert init["thinking_timeout_s"] == 3600.0  # the cap the server lists for v4, not the default model's 7200
    assert out["framework"] == "TabPFN-V4-Thinking-high" and out["method_metadata"]["effort"] == "high"


def test_tabpfn4_thinking_without_a_key_names_itself(fake_client, tmp_path, monkeypatch):
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="TabPFN-4-Thinking"):
        _run(tmp_path, "classification", system_key="tabpfn-v4-thinking")
