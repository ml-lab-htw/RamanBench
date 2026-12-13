from __future__ import annotations

from raman_bench.models._model_info import ModelInfo
from raman_bench.models.custom.tabsil15.hpo import gen_tabsil15
from raman_bench.models.custom.tabsil15.model import Prep_TABSIL15

tabsil15_info = ModelInfo(
    model_cls=Prep_TABSIL15,
    search_space=gen_tabsil15,
    display_name="TabSil 1.5",
    compute="gpu",
    reference_url="https://github.com/Aiden-Jeon/tabsil",
    pip_extra=("tabsil>=0.2.2",),
)
