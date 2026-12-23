from __future__ import annotations

from raman_bench.models._model_info import ModelInfo
from raman_bench.models.custom.tabpoint.hpo import gen_tabpoint
from raman_bench.models.custom.tabpoint.model import Prep_TABPOINT

tabpoint_info = ModelInfo(
    model_cls=Prep_TABPOINT,
    search_space=gen_tabpoint,
    display_name="TabPOINT",
    compute="gpu",
    reference_url="https://github.com/rgklab/tabpoint",
    pip_extra=("tabpoint[fast]>=0.1.0",),
)
