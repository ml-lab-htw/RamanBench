from __future__ import annotations

from raman_bench.models._model_info import ModelInfo
from raman_bench.models.custom.hyperbox.hpo import gen_hyperbox
from raman_bench.models.custom.hyperbox.model import Prep_HYPERBOX

hyperbox_info = ModelInfo(
    model_cls=Prep_HYPERBOX,
    search_space=gen_hyperbox,
    display_name="Hyperbox",
    compute="cpu",
    reference_url="https://github.com/wakamex/hyperbox",
    pip_extra=("hyperbox-gbdt==0.1.0",),
)
