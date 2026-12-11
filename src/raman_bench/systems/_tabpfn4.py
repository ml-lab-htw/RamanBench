"""TabPFN-4 (Prior Labs' hosted API) as a system on the v1 protocol.

The Thinking system's client code with the thinking arguments left out (``raman_bench.systems._tabpfn_thinking``):
one plain fit per outer fold on the whole training split, not wrapped in AutoGluon's bagging, so the model sees what
Prior Labs' own evaluation gives it (the API ensembles 4 estimators itself). The task's group column is not sent and
no sample weights are given, as in every v1 model. Spectra wider than the API's 23000 columns are binned down.

The model is pinned with ``model_path="v4_default"`` instead of the client's default, so a later change of the API's
default model cannot change these results. ``get_metadata`` stores the server's file name for the model it ran.
Needs ``tabpfn-client >= 0.11.0`` (TabPFN-4 selection). The key is read from ``TABPFN_TOKEN`` at fit time.
Prior Labs announced open weights for 2027; until then every fold's data is sent to their API.
"""

from __future__ import annotations

from typing import ClassVar

from raman_bench.systems._tabpfn_thinking import TabPFN35ThinkingSystemModel

MODEL_PATH = "v4_default"


class TabPFN4SystemModel(TabPFN35ThinkingSystemModel):
    """TabPFN-4 through ``tabpfn-client`` (no thinking mode; a fit takes seconds, so it is not paced)."""

    api_name: ClassVar[str] = "TabPFN-4"
    paced: ClassVar[bool] = False  # a refused call (HTTP 429) is still repeated after the server's wait

    def __init__(self, **kwargs):
        super().__init__(effort=None, **kwargs)

    def _estimator_kwargs(self, random_state: int | None) -> dict:
        return {"model_path": MODEL_PATH, "random_state": 0 if random_state is None else int(random_state)}


class TabPFN4ThinkingSystemModel(TabPFN35ThinkingSystemModel):
    """TabPFN-4 in thinking mode: the thinking system with the model pinned to ``v4_default``.

    Same setup as ``TabPFN35ThinkingSystemModel`` (one thinking fit per outer fold, paced to the account's thinking
    limit, the API's own timeout cap for the effort, ``effort`` ``"high"`` by default), with the thinking limits read
    for TabPFN-4 and not for the server's default thinking model.
    """

    api_name: ClassVar[str] = "TabPFN-4-Thinking"
    api_version: ClassVar[str | None] = "v4"

    def _estimator_kwargs(self, random_state: int | None) -> dict:
        return {**super()._estimator_kwargs(random_state), "model_path": MODEL_PATH}
