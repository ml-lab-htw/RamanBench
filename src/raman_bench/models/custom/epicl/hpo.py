from __future__ import annotations

from tabarena.utils.config_utils import ConfigGenerator

from raman_bench.models.custom.epicl.model import Prep_EPICL

# The package defaults only (EpICL L, 16 estimators, exact conditioning, no tuning), the paper's main model.
gen_epicl = ConfigGenerator(model_cls=Prep_EPICL, manual_configs=[{}], search_space={})
