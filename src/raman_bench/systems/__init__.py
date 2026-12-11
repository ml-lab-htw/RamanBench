"""Self-contained systems benchmarked on the v1 protocol (``scripts/run_system.py``).

A system does its own validation, ensembling and model selection, so it is not wrapped in
AutoGluon's bagging like the leaderboard models: TabArena's ``ExternalSystemExperiment``
fits it once per outer fold on the whole training split and scores its test predictions,
on the same folds and time budget as every other v1 result. This is the flavour TabArena
uses for hosted APIs.

:data:`SYSTEMS` maps a model key to its system class, the configuration it runs with and
the results directory its results land in (``results/v1/data/<result_dir>/``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def with_test_artifacts(system_cls: type, key: str, name: str, hyperparameters: dict | None = None) -> type:
    """*system_cls*, made to store its test predictions like every other v1 result.

    TabArena builds a result's ``simulation_artifacts`` (test predictions and the test rows'
    ``y_test_idx``) only for models with out-of-fold predictions, which a system doesn't have,
    so a system's result would keep just its score. The fold check
    (:func:`raman_bench.folds.check_result_folds`) and the per-fold metrics
    (:mod:`raman_bench.fold_metrics`) need those artifacts, so this subclass reports an empty
    out-of-fold set: the artifacts then hold the test predictions, and no validation ones
    (:func:`raman_bench.aggregation.aggregate_results` records no validation error for them).
    A result with predictions is read as a model config, so its ``method_metadata`` also gets
    the ``model_type`` (the model *key*, which the leaderboard uses), ``name_prefix`` (*name*,
    the results directory) and ``model_hyperparameters`` a model records, next to what the
    system reports.
    """
    import numpy as np
    import pandas as pd

    class WithTestArtifacts(system_cls):
        can_get_oof = True

        def get_oof(self) -> dict:
            # The artifact TabArena's AGWrapper gives for a fit without validation rows
            # (_simulation_artifact_without_validation); the runner adds the test predictions.
            cleaner = self.label_cleaner
            num_classes = getattr(cleaner, "num_classes", None)
            if self.problem_type == "multiclass" and num_classes and num_classes > 2:
                pred_val = pd.DataFrame(np.empty((0, num_classes), dtype=np.float32), columns=list(range(num_classes)))
            else:
                pred_val = pd.Series(np.empty(0, dtype=np.float32), dtype=np.float32)
            return {
                "pred_proba_dict_val": pred_val,
                "y_val": pd.Series(np.empty(0, dtype=np.float64 if self.problem_type == "regression" else np.int64)),
                "problem_type": self.problem_type,
                "problem_type_transform": getattr(cleaner, "problem_type_transform", self.problem_type),
                "ordered_class_labels": getattr(cleaner, "ordered_class_labels", None),
                "ordered_class_labels_transformed": getattr(cleaner, "ordered_class_labels_transformed", None),
                "num_classes": num_classes,
            }

        def get_metadata(self) -> dict:
            # Not every system reports metadata (TabFM+ doesn't; the runner checks hasattr).
            own = getattr(super(), "get_metadata", None)
            return {
                "model_type": key,
                "name_prefix": name,
                "model_hyperparameters": dict(hyperparameters or {}),
                **(own() if own else {}),
            }

    WithTestArtifacts.__name__ = WithTestArtifacts.__qualname__ = system_cls.__name__
    WithTestArtifacts.__module__ = __name__
    return WithTestArtifacts


def _chakra_tab_cls():
    if os.environ.get("CHAKRA_TAB_SDK"):  # YHat's library: sends wide tables as async jobs (_chakra_tab_sdk)
        from raman_bench.systems._chakra_tab_sdk import ChakraTabSdkSystemModel

        return ChakraTabSdkSystemModel
    try:  # TabArena's own copy, once the pin includes autogluon/tabarena#654
        from tabarena.systems.chakra_tab.system import ChakraTabSystemModel
    except ImportError:
        from raman_bench.systems._chakra_tab_vendored import ChakraTabSystemModel
    return ChakraTabSystemModel


def _tabpfn_thinking_cls():
    from raman_bench.systems._tabpfn_thinking import TabPFN35ThinkingSystemModel

    return TabPFN35ThinkingSystemModel


def _tabpfn4_cls():
    from raman_bench.systems._tabpfn4 import TabPFN4SystemModel

    return TabPFN4SystemModel


def _tabpfn4_thinking_cls():
    from raman_bench.systems._tabpfn4 import TabPFN4ThinkingSystemModel

    return TabPFN4ThinkingSystemModel


def _lgbm_prep_fte_cls():
    from raman_bench.systems.lgbm_prep_fte.system import LGBMPrepFTESystemModel

    return LGBMPrepFTESystemModel


def _tabfm_plus_cls():
    from tabarena.systems.tabfm_plus.system import TabFMPlusSystemModel

    return TabFMPlusSystemModel


def _tabldm_plus_cls():
    from tabarena.systems.tabldm_plus.system import TabLDMPlusSystemModel

    return TabLDMPlusSystemModel


@dataclass(frozen=True)
class System:
    key: str
    import_cls: object  # () -> the ExternalSystemModel subclass, imported on use
    result_dir: str
    hyperparameters: dict = field(default_factory=dict)
    env: tuple[str, ...] = ()  # environment variables the system needs
    notes: str = ""
    num_gpus: int = 0  # GPUs the system fits with (scripts/run_system.py --num-gpus overrides)
    # Row sample per dataset, as a model's ``model_max_train_samples_overrides`` (the smaller
    # of this and the protocol's own sample wins; the fold check accepts it as match_capped).
    # An int applies to every dataset, a dict only to the datasets it names.
    max_train_samples: int | dict[str, int] | None = None
    # True: no time limit is passed to the system (``time_limit=None``), whatever the protocol's budget says.
    unlimited_time: bool = False

    def train_sample_cap(self, dataset: str) -> int | None:
        if isinstance(self.max_train_samples, dict):
            return self.max_train_samples.get(dataset)
        return self.max_train_samples

    def load_cls(self) -> type:
        """The system class, storing its test predictions like the v1 models (:func:`with_test_artifacts`)."""
        return with_test_artifacts(self.import_cls(), self.key, self.result_dir, self.hyperparameters)


SYSTEMS: dict[str, System] = {
    # YHat Labs' hosted API (closed source, paid; https://yhatlabs.com). Every fold is one
    # fit_predict request with the training table and the test features; the API key comes
    # from CHAKRA_TAB_KEY. "medium": 3-fold bagging of several pretrained tabular foundation
    # models behind the API; "full": 8-fold bagging.
    "CHAKRA-TAB": System(
        "CHAKRA-TAB",
        _chakra_tab_cls,
        "Chakra-Tab-medium",
        {"preset": "medium"},
        env=("CHAKRA_TAB_KEY",),
        notes="hosted API; the data of every fold is sent to api.yhatlabs.com",
        # One request holds the whole fold; at glioma_idh's 10000-row sample it is ~130 MB,
        # over the API's 100 MB request limit (HTTP 413). 5000 rows is ~65 MB.
        max_train_samples={"glioma_idh": 5000},
    ),
    "CHAKRA-TAB-FULL": System(
        "CHAKRA-TAB-FULL",
        _chakra_tab_cls,
        "Chakra-Tab-full",
        {"preset": "full"},
        env=("CHAKRA_TAB_KEY",),
        notes="hosted API; the data of every fold is sent to api.yhatlabs.com",
        # One request holds the whole fold; at glioma_idh's 10000-row sample it is ~130 MB,
        # over the API's 100 MB request limit (HTTP 413). 5000 rows is ~65 MB.
        max_train_samples={"glioma_idh": 5000},
    ),
    # Prior Labs' hosted TabPFN-3.5-Thinking (tabpfn-client), one thinking fit per outer fold as Prior Labs asked,
    # not through AutoGluon's bagging (see raman_bench.systems._tabpfn_thinking). The key comes from TABPFN_TOKEN.
    # The account allows 30 thinking fits an hour, so a full pass of the 405 folds takes about 14 hours.
    "TABPFN-V3.5-THINKING": System(
        "TABPFN-V3.5-THINKING",
        _tabpfn_thinking_cls,
        "TabPFN-V3.5-Thinking-high",
        {"effort": "high"},
        env=("TABPFN_TOKEN",),
        notes="hosted API; the data of every fold is sent to Prior Labs",
        unlimited_time=True,  # a thinking fit takes far longer than the protocol's 600 s
    ),
    # The same system at the highest effort the API offers ("max"); results in their own directory.
    "TABPFN-V3.5-THINKING-MAX": System(
        "TABPFN-V3.5-THINKING-MAX",
        _tabpfn_thinking_cls,
        "TabPFN-V3.5-Thinking-max",
        {"effort": "max"},
        env=("TABPFN_TOKEN",),
        notes="hosted API; the data of every fold is sent to Prior Labs",
        unlimited_time=True,
    ),
    # Prior Labs' hosted TabPFN-4 (tabpfn-client >= 0.11.0, API only until the open weights follow in 2027): one plain fit
    # per outer fold, no bagging (see raman_bench.systems._tabpfn4). The key comes from TABPFN_TOKEN.
    "TABPFN-V4": System(
        "TABPFN-V4",
        _tabpfn4_cls,
        "TabPFN-V4",
        env=("TABPFN_TOKEN",),
        notes="hosted API; the data of every fold is sent to Prior Labs",
    ),
    # TabPFN-4 in thinking mode on the same hosted API: the TabPFN-3.5-Thinking setup (one thinking fit per outer fold,
    # effort high, paced to the account's thinking limit) with the model pinned to v4_default.
    "TABPFN-V4-THINKING": System(
        "TABPFN-V4-THINKING",
        _tabpfn4_thinking_cls,
        "TabPFN-V4-Thinking-high",
        {"effort": "high"},
        env=("TABPFN_TOKEN",),
        notes="hosted API; the data of every fold is sent to Prior Labs",
        unlimited_time=True,  # a thinking fit takes far longer than the protocol's 600 s
    ),
    # Yandex Research's LightGBM + TabPrep system (autogluon/tabarena#746, vendored in raman_bench.systems.lgbm_prep_fte):
    # a PriorTune-selected portfolio of 26 LightGBM configs (8 with TabPrep features), each an 8-fold bag, combined by
    # greedy ensemble selection. The BeyondArena portfolio (FTE25): its bags use group-aware inner splits, as the grouped
    # Raman data needs. Every bag gets the protocol's budget, so a fold may take up to 26 x 600 s. CPU only.
    "LGBM-PREP-FTE25": System(
        "LGBM-PREP-FTE25",
        _lgbm_prep_fte_cls,
        "LightGBM-Prep-FTE25",
        {"arena": "beyondarena"},
    ),
    # TabFM run through its heavier ``ensemble`` interface (TabArena's own TabFM+ system,
    # tabarena.systems.tabfm_plus; Google, non-commercial licence). Shares TABFM's
    # checkpoint and package. TabArena ran it with a 4 h limit per task; here it gets the
    # v1 budget like every other model.
    "TABFM-PLUS": System(
        "TABFM-PLUS",
        _tabfm_plus_cls,
        "TabFM-Plus",
        {"interface": "ensemble"},
        num_gpus=1,
        # TABFM's own cap (it ran out of memory above it); TabFM+ runs the same network.
        max_train_samples=5000,
    ),
    # Xiaomi-TabLDM+ (TabArena's own system, tabarena.systems.tabldm_plus; autogluon/tabarena#658):
    # TabLDM run with candidate enhancement, which carves its own hold-out split for the candidate
    # weights. Shares TABLDM's checkpoints (occams/Xiaomi-TabLDM). Default enhance_candidates=True.
    "TABLDM-PLUS": System(
        "TABLDM-PLUS",
        _tabldm_plus_cls,
        "TabLDM-Plus",
        num_gpus=1,
        # Same row cap as TABFM-PLUS: the enhanced path fits a second model on a hold-out split.
        max_train_samples=5000,
    ),
}


def get_system(key: str) -> System:
    try:
        return SYSTEMS[key.upper()]
    except KeyError:
        raise KeyError(f"Unknown system {key!r}; one of {sorted(SYSTEMS)}") from None
