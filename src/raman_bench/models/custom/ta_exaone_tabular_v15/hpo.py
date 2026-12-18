from __future__ import annotations

from tabarena.models.exaone_tabular.hpo import default_v15_config
from tabarena.utils.config_utils import ConfigGenerator

from raman_bench.models.custom.ta_exaone_tabular_v15.model import Prep_EXAONE_TABULAR_V15

# Mirrors tabarena.models.exaone_tabular.hpo.gen_exaone_tabular_v15: a fixed-ensemble in-context model with no
# hyperparameters to search, so one default config. ``default_v15_config`` keeps the training context only in the
# refit model (``ag.refit_hyperparameters``).
gen_ta_exaone_tabular_v15 = ConfigGenerator(
    model_cls=Prep_EXAONE_TABULAR_V15,
    search_space={},
    manual_configs=[default_v15_config()],
)
