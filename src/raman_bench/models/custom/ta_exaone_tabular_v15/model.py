"""EXAONE-Tabular 1.5, wrapped with RamanBench's tunable Raman preprocessing.

EXAONE Tabular 1.5 (LG AI Research, https://github.com/LGAI-Research/EXAONE-Tabular) is the
successor of the 1.0 checkpoint wrapped in ``ta_exaone_tabular``: the same Cross-axis Summary
Transformer, new weights, a fixed ensemble (eight members per fold, up to 32 at refit) and CUDA-only
inference. TabArena has its own integration (``tabarena.models.exaone_tabular.model_v15``,
``ag_key="TA-EXAONE-TABULAR-1.5"``, autogluon/tabarena#798), so this module reuses that
``EXAONETabularV15Model`` directly, as ``ta_exaone_tabular`` does for 1.0. The "Fast" preset of the same
weights is not a separate entry (TabArena decided that in #805), so it is not wrapped.

The 1.5 weights need a different ``exaonetabular`` commit than the 1.0 ones (``requirements-git-exaone15.txt``),
so 1.5 is installed where it runs, on top of the image.

License note: the ``exaonetabular`` inference code is BSD-3-Clause-LG AI Research. The released
*weights*, downloaded from Hugging Face at a pinned revision on first fit, are licensed separately under the
EXAONE AI Model License Agreement 1.2-NC: non-commercial research and education only. RamanBench's use here
(academic benchmarking) is within that license; anyone deploying ``Prep_EXAONE_TABULAR_V15`` commercially needs a
separate license from LG AI Research.
"""

from __future__ import annotations

from tabarena.models.exaone_tabular.model_v15 import EXAONETabularV15Model

from raman_bench.preprocessing.bridge_bases import _NoAugBase


class Prep_EXAONE_TABULAR_V15(_NoAugBase, EXAONETabularV15Model):  # noqa: N801
    """EXAONE-Tabular 1.5 with RamanBench's tunable (default-disabled) preprocessing recipe."""


__all__ = ["EXAONETabularV15Model", "Prep_EXAONE_TABULAR_V15"]
