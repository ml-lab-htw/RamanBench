from __future__ import annotations

from autogluon.common import space
from tabarena.utils.config_utils import ConfigGenerator

from raman_bench.models.custom.grande.model import Prep_GRANDE

# GRANDE's own random-search space for TabArena (GRANDE.hpo.sample_config in s-marton/GRANDE): the same
# distributions, drawn by AutoGluon's searcher instead of GRANDE's generator, so the draws differ from
# ``GRANDE.hpo.sample_configs``. Plain values are fixed in every random config. The benchmark protocol uses only
# the default config (``manual_configs=[{}]``, ``num_random_configs=0``); this space is for the separate HPO sweep.
GRANDE_SEARCH_SPACE = {
    "depth": space.Categorical(3, 5),
    "n_estimators": 1024,
    "learning_rate_weights": 0.001,
    "learning_rate_index": 0.01,
    "learning_rate_values": space.Real(1e-3, 5e-2, log=True),
    "learning_rate_leaf": space.Real(1e-2, 5e-1, log=True),
    "dropout": space.Categorical(0.0, 0.2),
    "early_stopping_epochs": 50,
    "epochs": 250,
    "es_metric": True,
    "cosine_decay_restarts": space.Categorical(True, False),
    "reduce_on_plateau_scheduler": True,
    "learning_rate_embedding": space.Real(1e-4, 5e-2, log=True),
    "use_category_embeddings": space.Categorical(True, False),
    "use_numeric_embeddings": space.Categorical(True, False),
    "embedding_dim_num": 8,
    "use_robust_scale_smoothing": False,
}

gen_grande = ConfigGenerator(
    model_cls=Prep_GRANDE,
    manual_configs=[{}],
    search_space=GRANDE_SEARCH_SPACE,
)
