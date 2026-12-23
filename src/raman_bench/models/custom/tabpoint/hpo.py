from __future__ import annotations

from tabarena.utils.config_utils import ConfigGenerator

from raman_bench.models.custom.tabpoint.model import Prep_TABPOINT

# One fixed configuration: the model's prediction protocol has no hyperparameters and nothing is tuned.
gen_tabpoint = ConfigGenerator(model_cls=Prep_TABPOINT, manual_configs=[{}], search_space={})
