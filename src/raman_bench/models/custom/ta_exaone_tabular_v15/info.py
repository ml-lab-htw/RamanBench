from __future__ import annotations

from raman_bench.models._model_info import ModelInfo
from raman_bench.models.custom.ta_exaone_tabular_v15.hpo import gen_ta_exaone_tabular_v15
from raman_bench.models.custom.ta_exaone_tabular_v15.model import Prep_EXAONE_TABULAR_V15

ta_exaone_tabular_v15_info = ModelInfo(
    model_cls=Prep_EXAONE_TABULAR_V15,
    search_space=gen_ta_exaone_tabular_v15,
    display_name="EXAONE-Tabular 1.5",
    compute="gpu",
    reference_url="https://github.com/LGAI-Research/EXAONE-Tabular",
    # Git-only, and a different commit than 1.0 (requirements-git.txt): the two weight sets need incompatible
    # versions of the package. Same pin as tabarena.models.exaone_tabular's own extra at the tabarena pin.
    pip_extra=(
        "exaonetabular[kernels] @ git+https://github.com/LGAI-Research/EXAONE-Tabular.git"
        "@4e9b5fba73cf1bd3832cb93a9552b46a3448921a",
    ),
)
