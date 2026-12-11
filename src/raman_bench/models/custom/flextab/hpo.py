from __future__ import annotations

from tabarena.utils.config_utils import ConfigGenerator

from raman_bench.models.custom.flextab.model import Prep_FLEXTAB

# The package defaults only (context 8192, bagging 8, no tuning), the setting its README recommends for best performance.
gen_flextab = ConfigGenerator(model_cls=Prep_FLEXTAB, manual_configs=[{}], search_space={})
