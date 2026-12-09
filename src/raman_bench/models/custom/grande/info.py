from __future__ import annotations

from raman_bench.models._model_info import ModelInfo
from raman_bench.models.custom.grande.hpo import gen_grande
from raman_bench.models.custom.grande.model import Prep_GRANDE

grande_info = ModelInfo(
    model_cls=Prep_GRANDE,
    search_space=gen_grande,
    display_name="GRANDE",
    compute="gpu",
    reference_url="https://github.com/s-marton/GRANDE",
    pip_extra=("GRANDE @ git+https://github.com/s-marton/GRANDE.git",),
)
