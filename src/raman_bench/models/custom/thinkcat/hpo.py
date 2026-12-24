from __future__ import annotations

from tabarena.utils.config_utils import ConfigGenerator

from raman_bench.models.custom.thinkcat.model import Prep_THINKCAT_SMALL

# Default inference configuration only (mode="default", 16 members, no tuning).
# Bagged fold models run with use_kv_cache=False (OOF only, discarded after refit_folds=True);
# the full-train refit model enables use_kv_cache=True for test predictions.
gen_thinkcat_small = ConfigGenerator(
    model_cls=Prep_THINKCAT_SMALL,
    manual_configs=[{"use_kv_cache": False, "ag.refit_hyperparameters": {"use_kv_cache": True}}],
    search_space={},
)
