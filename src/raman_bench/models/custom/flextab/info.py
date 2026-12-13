from __future__ import annotations

from raman_bench.models._model_info import ModelInfo
from raman_bench.models.custom.flextab.hpo import gen_flextab
from raman_bench.models.custom.flextab.model import Prep_FLEXTAB

flextab_info = ModelInfo(
    model_cls=Prep_FLEXTAB,
    search_space=gen_flextab,
    display_name="FlexTab",
    compute="gpu",
    reference_url="https://github.com/SAP-samples/flextab",
    pip_extra=("flextab @ git+https://github.com/SAP-samples/flextab.git@7a34efa292d265dc48574d82061642d4e9e70233",),
)
