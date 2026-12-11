from __future__ import annotations

from raman_bench.models._model_info import ModelInfo
from raman_bench.models.custom.epicl.hpo import gen_epicl
from raman_bench.models.custom.epicl.model import Prep_EPICL

epicl_info = ModelInfo(
    model_cls=Prep_EPICL,
    search_space=gen_epicl,
    display_name="EpICL",
    compute="gpu",
    reference_url="https://github.com/ElSacho/EpICL",
    pip_extra=("epicl>=0.1.0",),
)
