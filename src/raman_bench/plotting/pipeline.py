"""Generate every leaderboard figure from an aggregated ``hpo_results.csv``.

Output layout under *out_dir*::

    leaderboards/leaderboard_{all,classification,regression}.csv            # models and systems together
    leaderboards/leaderboard_{models,systems}_{all,classification,regression}.csv  # each pool ranked on its own
    leaderboards/datasets.csv  # one row per benchmarked dataset (Figures 1 and 3)
    static/<figure>.{png,pdf}        # the models pool; Figures 2 and 3 (the datasets) are shared by every pool
    interactive/<figure>.html
    index.html                       # links every figure, static and interactive
    systems/{static,interactive,index.html}   # the same figures for the systems pool (``figure_pools``)
    both/{static,interactive,index.html}      # ... and for models and systems together
"""

from __future__ import annotations

import html
import logging
from pathlib import Path

from raman_bench.plotting import interactive, overview, spotlight, static
from raman_bench.plotting import models as model_info
from raman_bench.plotting.results import (
    DEFAULT_SCOPE,
    POOLS,
    DEFAULT_TARGET_LIST,
    MIN_CD_TASKS,
    NEAR_PARETO_TOLERANCE,
    critical_difference,
    load_results,
    pareto_selection,
    score_all,
    score_pools,
    select_focus,
    split_references,
)

logger = logging.getLogger(__name__)

FIGURES = {
    "overview": "Figure 1: RamanBench overview",
    "raman_examples": "Figure 2: Raman spectra examples",
    "composition": "Figure 3: Benchmark composition",
    "elo_ranking_combined": "Elo ranking, classification and regression (static)",
    "elo_ranking": "Elo ranking",
    "improvability_vs_time": "Improvability vs. time",
    "elo_vs_time": "Elo vs. time",
    "elo_vs_time_all": "Elo vs. time, all tasks",
    "elo_vs_time_classification": "Elo vs. time, classification",
    "elo_vs_time_regression": "Elo vs. time, regression",
    "elo_vs_time_new": "Elo vs. time: Pareto-optimal, best per category and new models in colour",
    "elo_vs_time_new_all": "Elo vs. time, all tasks: Pareto-optimal, best per category and new models",
    "elo_vs_time_new_classification": "Elo vs. time, classification: Pareto-optimal, best per category and new models",
    "elo_vs_time_new_regression": "Elo vs. time, regression: Pareto-optimal, best per category and new models",
    "elo_vs_release_date": "Model progress over time",
    "spotlight_elo_vs_time": "Spotlight: Elo vs. time, Pareto front",
    "spotlight_elo_vs_release_date": "Spotlight: model progress over time",
    "pairwise_win_rates": "Pairwise win rates",
    "efficiency_overview": "Efficiency overview",
    "critical_difference": "Critical difference diagrams",
}

#: A pool with at most this many ranked models (the systems pool) draws every model in colour: with so few,
#: "the top models per category" would grey out half of it.
SMALL_POOL = 12

#: Subfolder of the figure directory per pool; the models pool (the default view) stays in its root.
POOL_SUBDIR = {"models": "", "systems": "systems", "both": "both"}

LEADERBOARD_COLUMNS = [
    "display_name", "category", "preprocessing", "elo", "elo-", "elo+", "rank", "winrate", "improvability",
    "normalized_score", "median_time_train_s", "median_time_infer_s", "median_infer_per_1k_s",
    "median_time_total_per_1k_s",
    "imputed_pct", "n_tasks", "evaluated_on", "release_date", "is_reference", "contamination",
]


def generate_all(
    hpo_results: str | Path,
    out_dir: str | Path,
    *,
    variant: str = "default",
    focus_top_k: int | None = 2,
    highlight: tuple[str, ...] | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
    make_interactive: bool = True,
    include_plotlyjs: str | bool = "cdn",
    scope: str | Path | None = DEFAULT_SCOPE,
    target_list: str | Path | None = DEFAULT_TARGET_LIST,
    reference_model: str = "RF",
    max_imputed_pct: float = 50.0,
    bootstrap_rounds: int = 200,
    exclude_models: tuple[str, ...] = ("DUMMY",),
    dataset_figures: bool = True,
    figure_pools: tuple[str, ...] = ("models",),
) -> dict[str, list[Path]]:
    """Score *hpo_results* and write leaderboards, static and interactive figures.

    ``focus_top_k`` models per category (by Elo) are drawn in colour, the rest
    in grey; ``None``/``0`` colours every model. ``highlight`` (model keys) replaces that
    selection: only the listed models are coloured, everything else is grey, except that the
    Pareto-optimal models of the trade-off plots always stay coloured. The first two listed models
    that are in the results also get the spotlight figures (:mod:`raman_bench.plotting.spotlight`). ``dataset_figures`` adds Figures 1-3
    (:mod:`raman_bench.plotting.overview`), which read dataset metadata from raman_data
    and the RamanBench mirror. ``figure_pools`` names the pools (models / systems / both, see :func:`generate_from_results`)
    whose figures are drawn. Returns ``{figure: [paths]}``.
    """
    results = load_results(
        hpo_results, variant=variant, scope=scope, target_list=target_list, exclude_models=exclude_models
    )
    return generate_from_results(
        results,
        out_dir,
        variant=variant,
        focus_top_k=focus_top_k,
        highlight=highlight,
        formats=formats,
        make_interactive=make_interactive,
        include_plotlyjs=include_plotlyjs,
        target_list=target_list if dataset_figures else None,
        reference_model=reference_model,
        max_imputed_pct=max_imputed_pct,
        bootstrap_rounds=bootstrap_rounds,
        figure_pools=figure_pools,
    )


def pool_figure_dir(out_dir: str | Path, pool: str) -> Path:
    """Where the figures of *pool* go: the models pool keeps the root of *out_dir*, the others a subfolder."""
    return Path(out_dir) / POOL_SUBDIR[pool]


def generate_from_results(
    results,
    out_dir: str | Path,
    *,
    variant: str = "default",
    focus_top_k: int | None = 2,
    highlight: tuple[str, ...] | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
    make_interactive: bool = True,
    include_plotlyjs: str | bool = "cdn",
    target_list: str | Path | None = None,
    reference_model: str = "RF",
    max_imputed_pct: float = 50.0,
    bootstrap_rounds: int = 200,
    scores=None,
    pool_scoring: bool = True,
    figure_pools: tuple[str, ...] = ("models",),
) -> dict[str, list[Path]]:
    """:func:`generate_all` for results already in tidy form (:func:`load_results`).

    Figures 1-3 need dataset metadata and are only drawn when *target_list* is given.
    Pass *scores* (:func:`score_all` of *results*) to skip scoring again.

    Models and systems are scored apart (:func:`score_pools`), and the leaderboards of every pool are written.
    The figures are drawn for each pool in *figure_pools* (``"models"``, ``"systems"``, ``"both"``): the models pool
    in the root of *out_dir*, the others in a subfolder (:func:`pool_figure_dir`); a pool with no results is skipped.
    The keys of the returned dict are the figure names, prefixed with ``<pool>/`` outside the models pool.
    """
    out_dir = Path(out_dir)
    if scores is None:
        scores = score_all(
            results,
            reference_model=reference_model,
            max_imputed_pct=max_imputed_pct,
            bootstrap_rounds=bootstrap_rounds,
        )
    # Models and systems are ranked apart (a system does its own validation and ensembling, see models.is_system):
    # one leaderboard per pool, so Elo and rank compare like with like.
    pools = (
        score_pools(
            results,
            both=scores,
            reference_model=reference_model,
            max_imputed_pct=max_imputed_pct,
            bootstrap_rounds=bootstrap_rounds,
        )
        if pool_scoring
        else {"models": scores}
    )
    unknown = set(figure_pools) - set(POOLS)
    if unknown:
        raise ValueError(f"unknown figure pool(s) {sorted(unknown)}; expected some of {POOLS}")
    written: dict[str, list[Path]] = {}

    lb_dir = out_dir / "leaderboards"
    written["leaderboards"] = write_leaderboards(scores, lb_dir)
    for pool, pool_scores in pools.items():
        if pool != "both":
            written["leaderboards"] += write_leaderboards(pool_scores, lb_dir, prefix=f"{pool}_")

    datasets = None
    if target_list is not None:
        datasets = overview.dataset_overview(scores["all"].results["dataset"].unique(), target_list)
        datasets.to_csv(lb_dir / "datasets.csv", index=False)
        written["leaderboards"].append(lb_dir / "datasets.csv")
        written.update(_draw_dataset_figures(datasets, out_dir, formats, make_interactive, include_plotlyjs))

    for pool in figure_pools:
        if pool not in pools:
            logger.info("No %s pool in the results: its figures are skipped", pool)
            continue
        drawn = _draw_pool_figures(
            pools[pool],
            pool_figure_dir(out_dir, pool),
            variant=variant,
            focus_top_k=focus_top_k,
            highlight=highlight,
            formats=formats,
            make_interactive=make_interactive,
            include_plotlyjs=include_plotlyjs,
            datasets=datasets,
        )
        prefix = "" if pool == "models" else f"{pool}/"
        written.update({prefix + stem: paths for stem, paths in drawn.items()})
    logger.info("Wrote %d file(s) under %s", sum(len(v) for v in written.values()), out_dir)
    return written


def _draw_dataset_figures(datasets, out_dir: Path, formats, make_interactive, include_plotlyjs) -> dict[str, list[Path]]:
    """Figures 2 and 3: they describe the datasets, so they are the same for every pool and are drawn once."""
    static.apply_style()
    st = out_dir / "static"
    written = {
        "raman_examples": overview.plot_raman_examples(st, formats),
        "composition": overview.plot_composition(datasets, st, formats),
    }
    if make_interactive:
        fig = overview.composition_interactive(datasets)
        written["composition"].append(interactive.write(fig, out_dir / "interactive", "composition", include_plotlyjs))
    return written


def _draw_pool_figures(
    scores,
    out_dir: Path,
    *,
    variant: str,
    focus_top_k: int | None,
    highlight: tuple[str, ...] | None,
    formats: tuple[str, ...],
    make_interactive: bool,
    include_plotlyjs: str | bool,
    datasets,
) -> dict[str, list[Path]]:
    """Every figure that depends on the scores (*scores* of one pool), plus the gallery page, under *out_dir*."""
    strict = bool(highlight)
    if len(split_references(scores["all"].leaderboard)[0]) <= SMALL_POOL:
        focus_top_k = None
    if strict:
        wanted = {m.upper() for m in highlight}
        focus = {g: {m for m in s.leaderboard.index if m.upper() in wanted} for g, s in scores.items()}
    else:
        focus = {g: select_focus(s.leaderboard, focus_top_k) for g, s in scores.items()}
    # The Elo ranking and the efficiency overview list every model by name, so nothing is greyed out,
    # unless an explicit highlight list is given.
    everyone = focus if strict else {g: set(s.leaderboard.index) for g, s in scores.items()}
    written: dict[str, list[Path]] = {}

    static.apply_style()
    st = out_dir / "static"
    if datasets is not None:  # Figure 1 has the model progress over time next to the dataset scatter
        written["overview"] = overview.plot_overview(datasets, scores["all"], st, formats)
    written["elo_ranking"] = static.plot_elo_ranking(scores, everyone, st, formats)
    for metric, stem in (
        ("improvability", "improvability_vs_time"),
        ("elo", "elo_vs_time"),
    ):
        written[stem] = static.plot_tradeoff(scores, focus, st, formats, metric, stem, strict=strict)
    written["elo_vs_time"] += static.plot_tradeoff_per_group(scores, focus, st, formats, "elo", "elo_vs_time", strict=strict)
    # Same plots with the best model per category and the new models (models.NEW_MODELS) in colour
    # (Pareto-optimal models always are).
    new_focus = focus if strict else {
        g: select_focus(s.leaderboard, 1, always=tuple(m for m in s.leaderboard.index if model_info.is_new(m)))
        for g, s in scores.items()
    }
    written["elo_vs_time_new"] = static.plot_tradeoff(scores, new_focus, st, formats, "elo", "elo_vs_time_new", strict=strict)
    written["elo_vs_time_new"] += static.plot_tradeoff_per_group(
        scores, new_focus, st, formats, "elo", "elo_vs_time_new", strict=strict
    )
    written["elo_vs_release_date"] = static.plot_elo_vs_release_date(
        scores["all"], focus["all"], st, formats, "elo_vs_release_date", strict=strict
    )
    if strict:  # the two-model spotlight figures need an explicit choice of models
        present = {m.upper() for m in scores["all"].leaderboard.index}
        spotlit = [m for m in highlight if m.upper() in present][:2]
        if spotlit:
            written["spotlight_elo_vs_time"] = spotlight.plot_spotlight_tradeoff(
                scores["all"], spotlit, st, formats, "spotlight_elo_vs_time"
            )
            written["spotlight_elo_vs_release_date"] = spotlight.plot_spotlight_release(
                scores["all"], spotlit, st, formats, "spotlight_elo_vs_release_date"
            )
    all_models = list(split_references(scores["all"].leaderboard)[0].index)
    # Pareto/near-Pareto models plus the top-k per category by Elo over all tasks.
    top_k = focus_top_k or 2
    winrate_set = pareto_selection(scores) | select_focus(scores["all"].leaderboard, top_k)
    pareto_models = [m for m in all_models if m in winrate_set]
    captions = {"pairwise_win_rates": _winrate_caption(len(pareto_models), len(all_models), top_k)}
    written["pairwise_win_rates"] = static.plot_winrate_matrix(
        scores["all"], pareto_models, st, formats, "pairwise_win_rates", captions["pairwise_win_rates"]
    )
    written["pairwise_win_rates"] += static.plot_winrate_matrix(
        scores["all"], all_models, st, formats, "pairwise_win_rates_all"
    )
    written["efficiency_overview"] = static.plot_efficiency_overview(
        scores["all"], everyone["all"], st, formats, "efficiency_overview"
    )
    cds = [critical_difference(scores[g]) for g in ("classification", "regression")
           if g in scores and scores[g].n_tasks >= MIN_CD_TASKS]
    if cds:
        written["critical_difference"] = static.plot_critical_difference(cds, scores, st, formats)

    if make_interactive:
        it = out_dir / "interactive"
        figs = {
            "elo_ranking": interactive.elo_ranking(
                scores, everyone, None, [g for g in ("all", "classification", "regression") if g in scores]),
            "improvability_vs_time": interactive.tradeoff(scores, focus, focus_top_k, "improvability", strict),
            "elo_vs_time": interactive.tradeoff(scores, focus, focus_top_k, "elo", strict),
            "elo_vs_release_date": interactive.elo_vs_release_date(scores, focus, focus_top_k, strict),
            "pairwise_win_rates": interactive.winrate_matrix(
                scores, pareto_models, captions["pairwise_win_rates"]
            ),
            "pairwise_win_rates_all": interactive.winrate_matrix(scores),
            "efficiency_overview": interactive.efficiency_overview(scores, everyone, None),
        }
        if cds:
            figs["critical_difference"] = interactive.critical_difference(cds, scores)
        if datasets is not None:
            figs["overview"] = overview.overview_interactive(datasets, scores["all"])
        for stem, fig in figs.items():
            written.setdefault(stem, []).append(interactive.write(fig, it, stem, include_plotlyjs))

    written["index"] = [_write_index(out_dir, scores, variant, captions)]
    return written


def write_leaderboards(scores, lb_dir: str | Path, prefix: str = "") -> list[Path]:
    """Write ``leaderboard_<prefix>{all,classification,regression}.csv`` (one row per model) to *lb_dir*.

    *prefix* is ``"models_"`` / ``"systems_"`` for the leaderboards of one pool (:data:`results.POOLS`).
    """
    lb_dir = Path(lb_dir)
    lb_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for g, s in scores.items():
        path = lb_dir / f"leaderboard_{prefix}{g}.csv"
        cols = [c for c in LEADERBOARD_COLUMNS if c in s.leaderboard.columns]
        board = s.leaderboard[cols].copy()
        board["provider"] = [model_info.provider(m) for m in board.index]  # for the "best per provider" filter
        board["is_system"] = [model_info.is_system(m) for m in board.index]
        board.rename_axis("model").to_csv(path, float_format="%.6g")
        paths.append(path)
    return paths


def _winrate_caption(n_shown: int, n_total: int, top_k: int) -> str:
    return (
        f"Shown: {n_shown} of {n_total} models. These are the top {top_k} per model category by Elo "
        f"over all tasks, plus every model that is Pareto-optimal or within {NEAR_PARETO_TOLERANCE:g} "
        "normalized score of the Pareto front in normalized score vs. median train + predict time per 1K spectra "
        "(classification or regression). pairwise_win_rates_all has every model."
    )


def _contamination_notes(scores) -> str:
    """Footnotes for marked models (contamination, closed API) present in any leaderboard."""
    shown = " ".join(model_info.display_name(m) for s in scores.values() for m in s.leaderboard.index)
    return "".join(f'<p class="caption">{html.escape(note)}</p>' for note in model_info.figure_notes(shown))


def _write_index(out_dir: Path, scores, variant: str, captions: dict[str, str] | None = None) -> Path:
    """A plain gallery page linking every figure in all its formats."""
    captions = captions or {}
    rows = []
    for stem, title in FIGURES.items():
        links = []
        for rel in (f"interactive/{stem}.html", f"static/{stem}.png", f"static/{stem}.pdf",
                    f"interactive/{stem}_all.html", f"static/{stem}_all.png", f"static/{stem}_all.pdf"):
            if (out_dir / rel).exists():
                links.append(f'<a href="{rel}">{html.escape(Path(rel).name)}</a>')
        if not links:
            continue
        thumb = f"static/{stem}.png"
        img = f'<img src="{thumb}" alt="">' if (out_dir / thumb).exists() else ""
        caption = f'<p class="caption">{html.escape(captions[stem])}</p>' if stem in captions else ""
        rows.append(f"<section><h2>{html.escape(title)}</h2><p>{' · '.join(links)}</p>{caption}{img}</section>")
    tasks = ", ".join(f"{g}: {s.n_tasks} tasks, {len(s.leaderboard)} models" for g, s in scores.items())
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RamanBench figures</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; max-width: 1100px;
       margin: 0 auto; padding: 16px; background: #fff; color: #222; }}
@media (prefers-color-scheme: dark) {{ body {{ background: #161616; color: #ddd; }} a {{ color: #8ab4f8; }} }}
img {{ max-width: 100%; border: 1px solid #ddd; background: #fff; }}
section {{ margin: 2em 0; }}
.caption {{ color: #666; font-size: 0.92em; }}
</style></head><body>
<h1>RamanBench figures</h1>
<p>Variant: <b>{html.escape(variant)}</b> · {html.escape(tasks)} ·
<a href="leaderboards/">leaderboard CSVs</a></p>
{_contamination_notes(scores)}
{"".join(rows)}
</body></html>
"""
    path = out_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path
