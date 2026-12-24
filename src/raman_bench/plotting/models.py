"""Model metadata for plots: display names, categories, colours, release dates.

Every RamanBench-specific plotting constant lives here, so no hex value or
display name is hardcoded in a figure module. Keys are the model keys used in
``configs/v1/scope_default.json`` and in the ``config_type`` column of
``hpo_results.csv``.

Colours follow the Okabe-Ito palette (colour-blind safe), one hue per
category, so a model's colour says what *kind* of model it is. TabArena colours
by model family the same way (``tabarena.plot.plot_pareto_focus.FAMILY_COLORS``);
RamanBench keeps its own finer categories because Raman-specific architectures
and time-series classifiers are a large part of what the benchmark compares.

Release dates come from each model's paper, or from TabArena's
``date_introduced`` metadata (``tabarena.models.<key>.info``) for the
TabArena-native models.
"""

from __future__ import annotations

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}

CATEGORY_ORDER = [
    "Baseline",
    "Traditional ML",
    "Tree-based",
    "Gradient Boosting",
    "Deep Learning",
    "Tabular Foundation",
    "TS Classification",
    "Raman-Specific",
    "Other",
]

CATEGORY_COLORS = {
    "Baseline": "#999999",
    "Traditional ML": OKABE_ITO["blue"],
    "Tree-based": OKABE_ITO["bluish_green"],
    "Gradient Boosting": OKABE_ITO["orange"],
    "Deep Learning": OKABE_ITO["reddish_purple"],
    "Tabular Foundation": OKABE_ITO["vermillion"],
    # Okabe-Ito yellow is too light for text on white: labels use a darker gold.
    "TS Classification": OKABE_ITO["yellow"],
    "Raman-Specific": OKABE_ITO["sky_blue"],
    "Other": "#555555",
}

#: Text colour for a category whose fill colour is too light to read as text.
LABEL_COLOR_OVERRIDES = {"TS Classification": "#A08C00"}

#: Reference systems: drawn as horizontal lines, not ranked as bars or points.
#: Key -> (display name, results directory name written by scripts/run_autogluon_baseline.py).
REFERENCE_MODELS = {
    "AUTOGLUON-EXTREME-5M": ("AutoGluon (extreme, 5 min)", "AutoGluon_extreme_5m"),
    "AUTOGLUON-EXTREME-1H": ("AutoGluon (extreme, 1 h)", "AutoGluon_extreme_1h"),
    "AUTOGLUON-EXTREME-4H": ("AutoGluon (extreme, 4 h)", "AutoGluon_extreme_4h"),
}
REFERENCE_COLOR = "#555555"

#: Colour of the greyed-out field in focus mode.
MUTED_COLOR = "#C8C8C8"
MUTED_LABEL_COLOR = "#9A9A9A"

# key: (display name, category, release year as a fractional year or None)
_MODELS: dict[str, tuple[str, str, float | None]] = {
    "DUMMY": ("Dummy", "Baseline", None),
    # Traditional ML
    "KNN": ("KNN", "Traditional ML", 1967.5),  # Cover & Hart, 1967
    "LR": ("Linear Model", "Traditional ML", 1958.5),
    "PLS": ("PLS", "Traditional ML", 1975.5),  # Wold (NIPALS), 1975
    "XRFM": ("xRFM", "Traditional ML", 2025 + 7 / 12),  # 2025-08
    # Tree-based
    "RF": ("Random Forest", "Tree-based", 2001 + 9 / 12),  # Breiman, 2001-10
    "XT": ("Extra Trees", "Tree-based", 2006.5),  # Geurts et al., 2006
    "GRANDE": ("GRANDE", "Tree-based", 2023 + 8 / 12),  # Marton et al., arXiv 2023-09 (ICLR 2024); PyTorch rewrite 2026-10
    # Gradient boosting
    "XGB": ("XGBoost", "Gradient Boosting", 2014 + 2 / 12),  # 2014-03
    "GBM": ("LightGBM", "Gradient Boosting", 2016 + 8 / 12),  # 2016-09
    "CAT": ("CatBoost", "Gradient Boosting", 2017 + 5 / 12),  # 2017-06
    "EBM": ("EBM", "Gradient Boosting", 2019 + 8 / 12),  # 2019-09
    "PERPETUAL_BOOSTER": ("PerpetualBooster", "Gradient Boosting", 2024 + 4 / 12),  # 2024-05
    "APLR": ("APLR", "Gradient Boosting", 2023.5),
    "CTBOOST": ("CTBoost", "Gradient Boosting", 2026 + 3 / 12),  # 2026-04-10
    "CHIMERABOOST": ("ChimeraBoost", "Gradient Boosting", 2026 + 4 / 12),  # 2026-05-26
    # Deep learning (general-purpose architectures)
    "FASTAI": ("FastAI MLP", "Deep Learning", 2017 + 8 / 12),  # 2017-09
    "NN_TORCH": ("Torch MLP", "Deep Learning", 2019 + 11 / 12),  # 2019-12
    "COATNET": ("CoAtNet", "Deep Learning", 2021.5),  # Dai et al., 2021
    "REZERONET": ("ReZeroNet", "Deep Learning", 2021.5),  # Bachlechner et al., 2021
    "REALMLP": ("RealMLP", "Deep Learning", 2024 + 6 / 12),  # 2024-07
    "MODERNNCA": ("ModernNCA", "Deep Learning", 2024 + 6 / 12),  # 2024-07
    "TABM": ("TabM", "Deep Learning", 2024 + 9 / 12),  # 2024-10
    "FCRESNEXT": ("FCResNeXt", "Deep Learning", 2024.5),  # Zabergja et al., 2024
    # Tabular foundation models
    "REALTABPFN-V2": ("TabPFN v2", "Tabular Foundation", 2024.0),  # 2024-01
    "TABDPT": ("TabDPT", "Tabular Foundation", 2024 + 9 / 12),  # 2024-10
    # TABICL (AutoGluon's TabICLModel) defaults to the same TabICLv2 checkpoints as TABICLV2
    # since AutoGluon 1.6; it left the scope as a duplicate and is named for older result sets.
    "TABICL": ("TabICLv2 (AutoGluon)", "Tabular Foundation", 2026 + 1 / 12),  # 2026-02-12
    "SAP_RPT_OSS": ("SAP-RPT-OSS", "Tabular Foundation", 2025 + 5 / 12),  # 2025-06
    "TABSTAR": ("TabSTAR", "Tabular Foundation", 2025 + 4 / 12),  # 2025-05
    "TABSTAR_V1P1": ("TabSTAR-v1.1", "Tabular Foundation", 2026 + 10 / 12),  # 2026-10
    "TABH2O": ("TabH2O", "Tabular Foundation", 2026 + 10 / 12),
    "TABOMICS": ("TabOmics", "Tabular Foundation", 2026 + 9 / 12),  # 2026-10, weights on the Hub 2026-10-17
    # The five below were added to TabArena in 2026-11; their exact release dates are approximate.
    "SELDON": ("Seldon", "Tabular Foundation", 2026 + 11 / 12),
    "SELDON-MINI": ("Seldon-Mini", "Tabular Foundation", 2026 + 11 / 12),
    "TABABAX": ("TabAbax", "Tabular Foundation", 2026 + 11 / 12),
    "MLP-A": ("MLP-A", "Deep Learning", 2026 + 11 / 12),
    "TABM-A": ("TabM-A", "Deep Learning", 2026 + 11 / 12),
    "INPRIORA": ("Inpriora", "Tabular Foundation", 2026 + 11 / 12),  # 2026-11-16
    "TABPACK": ("TabPack", "Deep Learning", 2026 + 6 / 12),  # arXiv 2026-07-06
    "LATTICE": ("Lattice", "Tabular Foundation", 2026 + 11 / 12),  # 2026-11
    "LATTICE-TINY": ("Lattice-tiny", "Tabular Foundation", 2026 + 11 / 12),  # 2026-11
    "MITRA": ("Mitra", "Tabular Foundation", 2025 + 6 / 12),  # 2025-07
    "LIMIX": ("LimiX", "Tabular Foundation", 2025 + 8 / 12),  # 2025-09
    "TABPFN-WIDE": ("TabPFN-Wide", "Tabular Foundation", 2025 + 9 / 12),  # 2025-10
    "REALTABPFN-V2.5": ("TabPFN v2.5", "Tabular Foundation", 2025 + 10 / 12),  # 2025-11
    "ORIONMSP": ("OrionMSP", "Tabular Foundation", 2025 + 10 / 12),  # 2025-11
    "ILTM": ("iLTM", "Tabular Foundation", 2025 + 10 / 12),  # 2025-11
    "TABICLV2": ("TabICLv2", "Tabular Foundation", 2026 + 1 / 12),  # 2026-02-12
    "REALTABPFN-V2.6": ("TabPFN v2.6", "Tabular Foundation", 2026 + 2 / 12),  # 2026-03
    "TABPFN-V3": ("TabPFN v3", "Tabular Foundation", 2026 + 4 / 12),  # 2026-05
    "TABSWIFT": ("TabSwift", "Tabular Foundation", 2026 + 5 / 12),  # 2026-06-05
    "NORI": ("Nori", "Tabular Foundation", 2026 + 5 / 12),  # 2026-06-12
    "TABFM": ("TabFM", "Tabular Foundation", 2026 + 5 / 12),  # 2026-06-30
    "TA-EXAONE-TABULAR": ("EXAONE-Tabular", "Tabular Foundation", 2026 + 6 / 12),  # 2026-07-31
    "TA-EXAONE-TABULAR-1.5": ("EXAONE-Tabular 1.5", "Tabular Foundation", 2026 + 11 / 12),  # 2026-12-17 (autogluon/tabarena#798)
    "TABLDM": ("Xiaomi-TabLDM", "Tabular Foundation", 2026 + 7 / 12),
    "TA-MITRA-V2": ("Mitra-v2", "Tabular Foundation", 2026 + 8 / 12),  # 2026-09-03
    "CAUSILO": ("Causilo", "Tabular Foundation", 2026 + 8 / 12),  # 2026-09-13 (PyPI 1.0.0)
    "CAUSILO-1.5": ("Causilo 1.5", "Tabular Foundation", 2026 + 10 / 12),  # 2026-11-25 (PyPI 1.5.0)
    "CAUSILO-1.5-LIGHT": ("Causilo 1.5 (Light)", "Tabular Foundation", 2026 + 10 / 12),
    "FLEXTAB": ("FlexTab", "Tabular Foundation", 2026 + 5 / 12),  # arXiv 2606.30336 (NeurIPS 2026), SAP; checkpoint v1.0.0
    "HYPERBOX": ("Hyperbox", "Gradient Boosting", 2026 + 11 / 12),  # 2026-12 (PyPI hyperbox-gbdt 0.1.0), wakamex; Rust GBDT auto-ensemble
    "EPICL": ("EpICL", "Tabular Foundation", 2026 + 11 / 12),  # arXiv 2612.04473, 2026-12 (PyPI 0.1.0, Hub tag v1.0.0); regression only
    "TABSIL-V1.5": ("TabSil 1.5", "Tabular Foundation", 2026 + 11 / 12),  # 2026-12-04 (PyPI 0.2.2, Hub tag v1.5)
    "TABPOINT": ("TabPOINT", "Tabular Foundation", 2026 + 11 / 12),  # 2026-12 (first public release)
    "THINKCAT-SMALL": ("Thinkcat-Small", "Tabular Foundation", 2026 + 11 / 12),  # 2026-12-23 (PyPI 1.0.2, Hub tag v1.0.0)
    "TABDPT-V1.3": ("TabDPT-1.3", "Tabular Foundation", 2026 + 8 / 12),  # 2026-09-08
    "LIMIX2": ("LimiX-2", "Tabular Foundation", 2026 + 8 / 12),  # 2026-09-15
    "LIMIX2-1016": ("LimiX-2-1016", "Tabular Foundation", 2026 + 10 / 12),  # 2026-11-10
    "LIMIX-2M": ("LimiX-2M", "Tabular Foundation", 2025 + 10 / 12),  # 2025-11-10
    "FTFM": ("FTFM", "Tabular Foundation", 2026 + 9 / 12),  # arXiv 2026-10
    "TABPFN-V3.5": ("TabPFN v3.5", "Tabular Foundation", 2026 + 8 / 12),  # 2026-09-15
    "TABPFN-V3.5-FAST": ("TabPFN v3.5 Fast", "Tabular Foundation", 2026 + 8 / 12),  # 2026-09-15
    "KUMO-TABULAR": ("Kumo-Tabular", "Tabular Foundation", 2026 + 8 / 12),  # 2026-09-25
    "KUMO-TABULAR-MEDIUM": ("Kumo-Tabular (M)", "Tabular Foundation", 2026 + 8 / 12),
    "KUMO-TABULAR-SMALL": ("Kumo-Tabular (S)", "Tabular Foundation", 2026 + 8 / 12),
    "LIGHTPFN": ("LightPFN", "Tabular Foundation", 2026 + 9 / 12),  # 2026-10-05
    "LIGHTPFN2": ("LightPFN-2", "Tabular Foundation", 2026 + 11 / 12),  # 2026-12-08 (lightpfn 2.0.1)
    "PRISMBOOST": ("PrismBoost", "Gradient Boosting", 2026 + 8 / 12),  # 2026-09
    "LGBM-PREP-FTE25": ("LightGBM-Prep-FTE25", "Gradient Boosting", 2026 + 10 / 12),  # 2026-11-23, Yandex Research
    # Hosted API (raman_bench.systems, scripts/run_system.py): pretrained tabular foundation
    # models fitted and ensembled behind YHat Labs' endpoint, closed source.
    "CHAKRA-TAB": ("Chakra-Tab", "Tabular Foundation", 2026 + 9 / 12),  # 2026-10
    "CHAKRA-TAB-FULL": ("Chakra-Tab full", "Tabular Foundation", 2026 + 9 / 12),
    # TabPFN-3.5's thinking mode runs only on Prior Labs' API (raman_bench.systems); one fit per outer fold.
    "TABPFN-V3.5-THINKING": ("TabPFN v3.5 Thinking", "Tabular Foundation", 2026 + 8 / 12),  # 2026-09-15
    "TABPFN-V3.5-THINKING-MAX": ("TabPFN v3.5 Thinking max", "Tabular Foundation", 2026 + 8 / 12),
    "TABPFN-V4-THINKING": ("TabPFN v4 Thinking", "Tabular Foundation", 2026 + 11 / 12),
    "TABPFN-V4": ("TabPFN v4", "Tabular Foundation", 2026 + 11 / 12),  # 2026-12-01; API only, weights in 2027
    "TABFM-PLUS": ("TabFM+", "Tabular Foundation", 2026 + 5 / 12),  # 2026-06-30, TabFM's ensemble interface
    # Time-series classifiers (classification only)
    "ROCKET": ("ROCKET", "TS Classification", 2019 + 9 / 12),  # Dempster et al., 2019-10
    "ARSENAL": ("Arsenal", "TS Classification", 2021 + 3 / 12),  # Middlehurst et al., 2021-04
    "STC": ("STC", "TS Classification", 2017.5),  # Bostrom & Bagnall, 2017
    "TDE": ("TDE", "TS Classification", 2020 + 9 / 12),  # Middlehurst et al., ECML PKDD 2020
    "DRCIF": ("DrCIF", "TS Classification", 2021 + 3 / 12),  # Middlehurst et al., 2021-04
    "HIVECOTEV2": ("HIVE-COTE 2", "TS Classification", 2021 + 3 / 12),  # Middlehurst et al., 2021-04
    # HC2 assembled offline from the four components' predictions (scripts/assemble_hivecote.py)
    "HIVECOTEV2-ASSEMBLED": ("HIVE-COTE 2 (assembled)", "TS Classification", 2021 + 3 / 12),
    "HYDRA": ("Hydra", "TS Classification", 2022.5),  # Dempster et al., 2022
    # Raman-specific architectures
    "DEEPCNN": ("Deep CNN", "Raman-Specific", 2017.5),  # Liu et al., 2017
    "SANET": ("SANet", "Raman-Specific", 2021.5),  # Deng et al., 2021
    "RAMANNET": ("RamanNet", "Raman-Specific", 2023.5),  # Ibtehaz et al., 2023
    "RAMANTRANSFORMER": ("RamanTransformer", "Raman-Specific", 2023.5),  # Liu et al., 2023
    "RAMANFORMER": ("RamanFormer", "Raman-Specific", 2024.5),  # Koyun et al., 2024
    "RAMANPFN": ("RamanPFN", "Raman-Specific", 2026 + 7 / 12),  # arXiv:2608.02157
}


#: Models whose design was developed on RamanBench data, so their scores here may be
#: optimistic. They are ranked like every other model but marked with
#: :data:`CONTAMINATION_MARK` in figures and tables.
KNOWN_CONTAMINATION = {
    "RAMANPFN": (
        "Developed on the RamanBench v0.1 datasets and splits (Pan et al., 2026, arXiv:2608.02157), "
        "so its scores may be optimistic."
    ),
}
CONTAMINATION_MARK = "†"

#: Models served by a closed-source API: neither the model nor its code is public, so the
#: results can't be reproduced independently. Ranked like every other model but marked
#: with :data:`CLOSED_API_MARK`.
CLOSED_API = {
    "CHAKRA-TAB": "Closed-source hosted API (YHat Labs); model and code are not public.",
    "CHAKRA-TAB-FULL": "Closed-source hosted API (YHat Labs); model and code are not public.",
    "TABPFN-V3.5-THINKING": "Thinking mode runs only on Prior Labs' hosted API; the data of every fold is sent there.",
    "TABPFN-V3.5-THINKING-MAX": "Thinking mode runs only on Prior Labs' hosted API; the data of every fold is sent there.",
    "TABPFN-V4-THINKING": "Thinking mode runs only on Prior Labs' hosted API; the data of every fold is sent there.",
    "TABPFN-V4": "TabPFN-4 runs only on Prior Labs' hosted API (open weights are announced for 2027); the data of every fold is sent there.",
}
CLOSED_API_MARK = "‡"


def is_closed_api(model: str) -> bool:
    """Whether *model* runs on a closed-source hosted API (its times include network and queueing)."""
    return model.upper() in CLOSED_API
#: The one-line footnote under a figure for each mark.
MARK_NOTES = {CONTAMINATION_MARK: "RamanPFN: developed on v0.1 data (arXiv:2608.02157)", CLOSED_API_MARK: "API"}


def _marks(model: str) -> list[tuple[str, str]]:
    """``(mark, note)`` for each flag *model* carries."""
    key = model.upper()
    flags = [(CONTAMINATION_MARK, KNOWN_CONTAMINATION.get(key)), (CLOSED_API_MARK, CLOSED_API.get(key))]
    return [(m, n) for m, n in flags if n]


#: Models highlighted as new in the ``elo_vs_time_new*`` figures (:func:`is_new`).
NEW_MODELS = frozenset({
    "TABDPT-V1.3", "LIGHTPFN", "PRISMBOOST", "TABFM-PLUS", "CHAKRA-TAB", "CHAKRA-TAB-FULL", "HIVECOTEV2",
    "TABPFN-V3.5-THINKING", "TABPFN-V3.5-THINKING-MAX", "TABPFN-V4", "TABPFN-V4-THINKING", "CAUSILO-1.5", "CAUSILO-1.5-LIGHT", "LGBM-PREP-FTE25",
    "TABSIL-V1.5", "LIGHTPFN2", "EPICL", "FLEXTAB", "HYPERBOX", "TA-EXAONE-TABULAR-1.5", "TABPOINT", "THINKCAT-SMALL",
})


def is_new(model: str) -> bool:
    """Whether *model* is highlighted as new in the ``elo_vs_time_new*`` figures."""
    return model.upper() in NEW_MODELS


#: Name suffix for a model ranked across all tasks that was evaluated on one task type only.
SUBSET_TAGS = {"classification": "clf. only", "regression": "reg. only"}
SUBSET_NOTE = "(clf. only) / (reg. only): evaluated on one task type only."


def figure_notes(text: str) -> list[str]:
    """Footnotes a figure needs, given all the text it shows (model names, labels, ...)."""
    # One short note per mark, however many shown models carry it; the long reasons stay in the leaderboard.
    marks = {
        mark
        for m in {**KNOWN_CONTAMINATION, **CLOSED_API}
        if display_name(m) in text
        for mark, _ in _marks(m)
    }
    notes = [f"{mark} {MARK_NOTES[mark]}" for mark in (CONTAMINATION_MARK, CLOSED_API_MARK) if mark in marks]
    if any(f"({tag})" in text for tag in SUBSET_TAGS.values()):
        notes.append(SUBSET_NOTE)
    return notes


def contamination(model: str) -> str | None:
    """Why *model*'s scores may be optimistic on RamanBench, or ``None``."""
    return KNOWN_CONTAMINATION.get(model.upper())


def display_name(model: str, mark: bool = True) -> str:
    """Human-readable name for *model*; the key itself when unknown.

    With *mark*, models in :data:`KNOWN_CONTAMINATION` get :data:`CONTAMINATION_MARK` appended,
    and models in :data:`CLOSED_API` get :data:`CLOSED_API_MARK`.
    """
    if model.upper() in REFERENCE_MODELS:
        return REFERENCE_MODELS[model.upper()][0]
    entry = _MODELS.get(model.upper())
    name = entry[0] if entry else model
    return name + "".join(m for m, _ in _marks(model)) if mark else name


def is_system(model: str) -> bool:
    """Whether *model* is a self-contained system (:data:`raman_bench.systems.SYSTEMS`).

    A system does its own validation, ensembling and model selection and is fit once per outer fold, so it is not
    comparable with a model that goes through the protocol's bagging; the leaderboard ranks the two apart.
    """
    from raman_bench.systems import SYSTEMS

    return model.upper() in SYSTEMS


def category(model: str) -> str:
    """Category of *model* (``"Other"`` when unknown, ``"Reference"`` for reference systems)."""
    if model.upper() in REFERENCE_MODELS:
        return "Reference"
    entry = _MODELS.get(model.upper())
    return entry[1] if entry else "Other"


def release_date(model: str) -> float | None:
    """Release date of *model* as a fractional year, or ``None`` when unknown."""
    entry = _MODELS.get(model.upper())
    return entry[2] if entry else None


def color(model: str) -> str:
    """Fill colour of *model*: its category's colour."""
    return CATEGORY_COLORS.get(category(model), REFERENCE_COLOR)


def label_color(model: str) -> str:
    """Text colour for *model*'s label (its colour, darkened where unreadable)."""
    cat = category(model)
    return LABEL_COLOR_OVERRIDES.get(cat, CATEGORY_COLORS.get(cat, REFERENCE_COLOR))


def category_rank(cat: str) -> int:
    """Position of *cat* in :data:`CATEGORY_ORDER` (unknown categories last)."""
    return CATEGORY_ORDER.index(cat) if cat in CATEGORY_ORDER else len(CATEGORY_ORDER)


#: Organization that develops a model, for the "best per provider" filter of the interactive figures. Same
#: assignment as the leaderboard's logos; a model that is missing here is its own provider.
ORGANIZATION = {
    "KUMO-TABULAR": "NVIDIA", "KUMO-TABULAR-MEDIUM": "NVIDIA", "KUMO-TABULAR-SMALL": "NVIDIA",
    "CHAKRA-TAB": "Yhat Labs", "CHAKRA-TAB-FULL": "Yhat Labs",
    "TABFM": "Google Research", "TABFM-PLUS": "Google Research",
    "SELDON": "Neuralk-AI", "SELDON-MINI": "Neuralk-AI",
    "LIMIX": "Stable AI & Tsinghua University", "LIMIX2": "Stable AI & Tsinghua University",
    "LIMIX2-1016": "Stable AI & Tsinghua University", "LIMIX-2M": "Stable AI & Tsinghua University",
    "FTFM": "University of Technology Nuremberg",
    "NORI": "Synthefy",
    "TABPFN-V3": "Prior Labs", "TABPFN-V3.5": "Prior Labs", "TABPFN-V3.5-FAST": "Prior Labs",
    "TABPFN-V3.5-THINKING": "Prior Labs", "TABPFN-V3.5-THINKING-MAX": "Prior Labs", "TABPFN-V4": "Prior Labs", "TABPFN-V4-THINKING": "Prior Labs",
    "REALTABPFN-V2": "Prior Labs", "REALTABPFN-V2.5": "Prior Labs", "REALTABPFN-V2.6": "Prior Labs",
    "TA-EXAONE-TABULAR": "LG AI Research", "TA-EXAONE-TABULAR-1.5": "LG AI Research", "TABABAX": "TabAbax",
    "CAUSILO": "Nums AI", "CAUSILO-1.5": "Nums AI", "CAUSILO-1.5-LIGHT": "Nums AI",
    "SAP_RPT_OSS": "SAP", "TABICLV2": "Inria",
    "MITRA": "Amazon", "TA-MITRA-V2": "Amazon", "NN_TORCH": "Amazon",
    "TABDPT": "Layer 6 AI", "TABDPT-V1.3": "Layer 6 AI",
    "TABH2O": "H2O.ai", "TABSTAR_V1P1": "Technion", "TABLDM": "Xiaomi", "ILTM": "Stanford University",
    "TABSWIFT": "Nanjing University", "MODERNNCA": "Nanjing University",
    "REALMLP": "University of Stuttgart & Inria", "FASTAI": "fast.ai",
    "MLP-A": "Yandex Research", "TABM": "Yandex Research", "TABM-A": "Yandex Research", "CAT": "Yandex",
    "EBM": "Microsoft", "XGB": "University of Washington", "XRFM": "UC San Diego",
    "PERPETUAL_BOOSTER": "Perpetual ML", "ORIONMSP": "Lexsi Labs",
    "LATTICE": "Lattice", "LATTICE-TINY": "Lattice",
    "THINKCAT-SMALL": "Thinkcat Labs",
    "HIVECOTEV2": "aeon", "ROCKET": "aeon", "HYDRA": "aeon",  # as the leaderboard's logos: the time series classifiers run through aeon
    "LR": "scikit-learn", "KNN": "scikit-learn", "RF": "scikit-learn", "XT": "scikit-learn", "PLS": "scikit-learn",
}


def provider(model: str) -> str:
    """Organization behind *model*; the model's own key when none is recorded."""
    return ORGANIZATION.get(model.upper(), model)

