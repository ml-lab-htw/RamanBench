from __future__ import annotations

from raman_bench.models._model_info import ModelInfo
from raman_bench.models.custom.thinkcat.hpo import gen_thinkcat_small
from raman_bench.models.custom.thinkcat.model import Prep_THINKCAT_SMALL

thinkcat_small_info = ModelInfo(
    model_cls=Prep_THINKCAT_SMALL,
    search_space=gen_thinkcat_small,
    display_name="Thinkcat-Small",
    compute="gpu",
    reference_url="https://github.com/Thinkcat-Labs/Thinkcat",
    pip_extra=("thinkcat==1.0.2",),
)
