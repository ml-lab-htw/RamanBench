from __future__ import annotations

from tabarena.utils.config_utils import ConfigGenerator

from raman_bench.models.custom.tabsil15.model import Prep_TABSIL15

# The default inference settings only (8 members, no tuning), as on the other benchmarks TabSil 1.5 was run on.
gen_tabsil15 = ConfigGenerator(model_cls=Prep_TABSIL15, manual_configs=[{}], search_space={})
