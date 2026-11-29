"""FTFM with more than ten classes: it codes the labels itself, one sub-ensemble per codeword, and with TabArena's deferred
fit each of them refit on the original classes (see ``_patch_ftfm_ecoc`` in wrapped_models.py)."""

from __future__ import annotations

import copy
import tempfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tabarena")


def test_codeword_copy_does_not_inherit_the_deferred_support():
    from raman_bench.preprocessing.wrapped_models import _patch_ftfm_ecoc

    class Ensemble:
        def _ecoc_sibling(self, word):
            return copy.copy(self)  # as FTFM does

    class Deferred(Ensemble):
        pass

    _patch_ftfm_ecoc(Deferred)
    _patch_ftfm_ecoc(Deferred)  # idempotent
    parent = Deferred()
    parent.deferred_support_ = ("X", "y")
    assert not hasattr(parent._ecoc_sibling(0), "deferred_support_")
    assert parent.deferred_support_ == ("X", "y")  # the parent still refits on every predict


@pytest.mark.parametrize("cache_context", [False, True])
def test_more_than_ten_classes(cache_context):
    """A real fit; runs where the ``ftfm`` package is installed (it downloads the checkpoint once)."""
    pytest.importorskip("ftfm")
    import torch

    from raman_bench.preprocessing.wrapped_models import Prep_FTFM

    rng = np.random.default_rng(0)
    y = pd.Series(np.tile(np.arange(12), 6))
    X = pd.DataFrame(rng.normal(size=(len(y), 12)) + 5 * np.eye(12)[y], columns=[str(i) for i in range(12)])
    model = Prep_FTFM(path=tempfile.mkdtemp(), name="m", problem_type="multiclass",
                      hyperparameters={"n_estimators": 1, "cache_context": cache_context, "ag.max_memory_usage_ratio": 10})
    model.minimum_num_gpus = 0  # TabArena asks for a GPU; this table is tiny
    model.fit(X=X[:48], y=y[:48], num_cpus=4, num_gpus=int(torch.cuda.is_available()))

    proba = model.predict_proba(X[48:])
    assert proba.shape == (24, 12)
    assert (proba.argmax(axis=1) == y[48:].to_numpy()).mean() > 0.5
