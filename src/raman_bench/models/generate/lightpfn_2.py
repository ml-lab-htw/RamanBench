"""LIGHTPFN2: rebind TabArena's own generator (one default config, ``can_hpo=False``) onto ``Prep_LIGHTPFN2``.

``LightPFN2Model`` (lightpfn 2.0.1, Apache-2.0, https://github.com/GioOtto/LightPFN) lives only in TabArena's package
(``tabarena.models.lightpfn_2.model``, autogluon/tabarena#779 and #781). See ``generate/lightpfn.py`` for the same
pattern with the 1.5.1 entrant, which stays as it is.
"""

from __future__ import annotations

from tabarena.models.lightpfn_2.hpo import gen_lightpfn_2 as _upstream

from raman_bench.models.generate._tabarena_adapter import (
    rebind_tabarena_generator,
    require_available,
)
from raman_bench.preprocessing.wrapped_models import Prep_LIGHTPFN2

gen_lightpfn_2 = rebind_tabarena_generator(_upstream, require_available(Prep_LIGHTPFN2, "LIGHTPFN2"))
