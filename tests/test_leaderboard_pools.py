"""Models and systems are ranked apart: ``is_system``, ``pool_results`` and the per-pool leaderboard CSVs."""

from __future__ import annotations

import pandas as pd
import pytest

from raman_bench.plotting import models as model_info
from raman_bench.plotting.pipeline import write_leaderboards
from raman_bench.plotting.results import POOLS, pool_results


def _results() -> pd.DataFrame:
    models = ["RF", "PLS", "TABPFN-V4", "TABPFN-V4-THINKING", "CHAKRA-TAB", "AUTOGLUON-EXTREME-1H", "DUMMY"]
    return pd.DataFrame({"model": models, "dataset": "d", "fold": 0, "task": "classification"})


def test_is_system_reads_the_systems_registry():
    assert model_info.is_system("TABPFN-V4") and model_info.is_system("tabpfn-v4-thinking")
    assert not model_info.is_system("RF") and not model_info.is_system("TABPFN-V3.5")


def test_models_pool_drops_systems_and_keeps_references():
    kept = set(pool_results(_results(), "models")["model"])
    assert kept == {"RF", "PLS", "AUTOGLUON-EXTREME-1H", "DUMMY"}


def test_systems_pool_keeps_only_systems_and_the_references():
    kept = set(pool_results(_results(), "systems")["model"])
    assert kept == {"RF", "TABPFN-V4", "TABPFN-V4-THINKING", "CHAKRA-TAB", "AUTOGLUON-EXTREME-1H"}


def test_both_pool_is_everything():
    assert len(pool_results(_results(), "both")) == len(_results())


def test_unknown_pool_fails():
    with pytest.raises(ValueError):
        pool_results(_results(), "everything")
    assert POOLS == ("models", "systems", "both")


def test_leaderboard_file_name_has_the_pool_prefix(tmp_path):
    class Scores:
        leaderboard = pd.DataFrame({"elo": [1000.0, 1200.0]}, index=["RF", "TABPFN-V4"])

    paths = write_leaderboards({"all": Scores()}, tmp_path, prefix="systems_")
    assert [p.name for p in paths] == ["leaderboard_systems_all.csv"]
    board = pd.read_csv(paths[0])
    assert dict(zip(board["model"], board["is_system"])) == {"RF": False, "TABPFN-V4": True}
