from __future__ import annotations

from tabarena.utils.config_utils import ConfigGenerator

from raman_bench.models.custom.hyperbox.model import Prep_HYPERBOX

# The package defaults only (preset "standard", 8 internal folds, no tuning): Hyperbox is zero-HPO by design.
gen_hyperbox = ConfigGenerator(model_cls=Prep_HYPERBOX, manual_configs=[{}], search_space={})
