"""Tests for raman_bench.plotting on a small synthetic hpo_results table."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("bencheval.evaluator")

from raman_bench.plotting import models as model_info  # noqa: E402
from raman_bench.plotting import results as res  # noqa: E402

MODELS = {
    # key: (skill, runs regression?)
    "RF": (0.0, True),
    "TABPFN-V3": (0.6, True),
    "RAMANPFN": (0.5, True),
    "LR": (0.2, True),
    "ROCKET": (0.3, False),  # classification only
    "DUMMY": (-0.5, True),
}


def _hpo_results(tmp_path, n_clf=4, n_reg=5, n_folds=3, missing=(), models=None):
    models = models or MODELS
    rng = np.random.default_rng(0)
    rows = []
    tasks = [(f"clf{i}__0", "binary") for i in range(n_clf)] + [(f"reg{i}__0", "regression") for i in range(n_reg)]
    for dataset, ptype in tasks:
        for fold in range(n_folds + 3):  # 3 extra folds an older sweep left behind
            for model, (skill, does_reg) in models.items():
                if ptype == "regression" and not does_reg:
                    continue
                if (model, dataset) in missing:
                    continue
                rows.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "method": f"{model} (default)",
                        "metric_error": max(0.0, 0.5 - 0.3 * skill + rng.normal(0, 0.02)),
                        "time_train_s": 10.0 * (1 + skill),
                        "time_infer_s": 0.5,
                        "metric": "rmse" if ptype == "regression" else "roc_auc",
                        "problem_type": ptype,
                        "method_subtype": "default",
                        "config_type": model,
                    }
                )
    path = tmp_path / "hpo_results.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    targets = [
        {"dataset": d.split("__")[0], "target_idx": 0, "num_instances": 300, "n_repeats": 1,
         "excluded": d == "reg4__0"}
        for d, _ in tasks
    ]
    tl = tmp_path / "target_list.json"
    tl.write_text(json.dumps(targets))
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps({"models": list(models), "n_splits": n_folds}))
    return path, scope, tl


def test_load_results_applies_scope_targets_and_folds(tmp_path):
    path, scope, tl = _hpo_results(tmp_path)
    df = res.load_results(path, scope=scope, target_list=tl)
    assert "reg4__0" not in set(df["dataset"])  # excluded target dropped
    assert df["fold"].max() == 2  # only n_repeats x n_splits folds
    assert set(df["task"]) == {"classification", "regression"}
    assert (df["metric_error"] >= 0).all()


def test_scores_rank_skill_and_skip_task_restricted_models(tmp_path):
    path, scope, tl = _hpo_results(tmp_path)
    df = res.load_results(path, scope=scope, target_list=tl, exclude_models=())
    scores = res.score_all(df, bootstrap_rounds=10)
    assert set(scores) == {"all", "classification", "regression"}

    reg = scores["regression"].leaderboard
    assert "ROCKET" not in reg.index  # never ran regression: left out, not imputed
    clf = scores["classification"].leaderboard
    assert "ROCKET" in clf.index

    # In the all-tasks ranking ROCKET is ranked on its classification tasks only, marked as such,
    # never imputed on regression; its Elo comes from comparisons on the tasks it ran.
    lb_all = scores["all"].leaderboard
    assert lb_all.loc["ROCKET", "evaluated_on"] == "classification"
    assert lb_all.loc["ROCKET", "display_name"].endswith("(clf. only)")
    assert lb_all.loc["ROCKET", "n_tasks"] == clf.loc["ROCKET", "n_tasks"]
    assert lb_all.loc["ROCKET", "winrate"] == pytest.approx(clf.loc["ROCKET", "winrate"])
    assert (lb_all.drop(index="ROCKET")["evaluated_on"] == "all").all()
    assert lb_all.loc["RF", "elo"] == pytest.approx(1000, abs=1)
    assert "ROCKET" in scores["all"].winrate_matrix.index
    all_results = scores["all"].results
    assert set(all_results.loc[all_results["model"] == "ROCKET", "dataset"]) <= set(
        scores["classification"].results["dataset"]
    )
    assert reg.index[0] == "TABPFN-V3"
    assert reg.index[-1] == "DUMMY"
    assert reg.loc["RF", "elo"] == pytest.approx(1000, abs=1)  # calibration anchor
    assert (reg["imputed_pct"] == 0).all()
    wr = scores["regression"].winrate_matrix
    assert list(wr.index) == list(reg.index)
    assert wr.loc["TABPFN-V3", "DUMMY"] == pytest.approx(1.0)


def test_dummy_excluded_and_autogluon_scored_as_reference(tmp_path):
    path, scope, tl = _hpo_results(tmp_path)
    df = pd.read_csv(path)
    ag = df[df["config_type"] == "TABPFN-V3"].assign(
        method="AutoGluon_extreme_1h", config_type=np.nan, method_subtype=np.nan, method_type="baseline"
    )
    pd.concat([df, ag]).to_csv(path, index=False)
    scope.write_text(json.dumps({"models": [*MODELS, "AUTOGLUON-EXTREME-1H"], "n_splits": 3}))

    loaded = res.load_results(path, scope=scope, target_list=tl)
    assert "DUMMY" not in set(loaded["model"])
    lb = res.score_all(loaded, bootstrap_rounds=10)["regression"].leaderboard
    assert bool(lb.loc["AUTOGLUON-EXTREME-1H", "is_reference"])
    models, refs = res.split_references(lb)
    assert list(refs.index) == ["AUTOGLUON-EXTREME-1H"]
    assert "AUTOGLUON-EXTREME-1H" not in res.select_focus(lb, 1)


def test_missing_runs_are_imputed_with_reference_model(tmp_path):
    path, scope, tl = _hpo_results(tmp_path, missing={("RAMANPFN", "reg0__0")})
    scores = res.score_all(res.load_results(path, scope=scope, target_list=tl), bootstrap_rounds=10)
    reg = scores["regression"].leaderboard
    assert reg.loc["RAMANPFN", "imputed_pct"] == pytest.approx(25.0)  # 1 of 4 kept regression tasks
    filled = scores["regression"].results
    imputed = filled[(filled["model"] == "RAMANPFN") & filled["imputed"]]
    assert imputed["time_train_s"].isna().all()  # times never come from the reference model


def test_mostly_imputed_models_are_dropped(tmp_path):
    missing = {("LR", f"reg{i}__0") for i in range(4)}
    path, scope, tl = _hpo_results(tmp_path, missing=missing)
    scores = res.score_all(res.load_results(path, scope=scope, target_list=tl), bootstrap_rounds=10)
    assert "LR" not in scores["regression"].leaderboard.index
    assert "LR" in scores["classification"].leaderboard.index


def test_same_day_releases_give_one_record():
    lb = pd.DataFrame(
        {"elo": [900.0, 1100.0, 1200.0, 1300.0], "release_date": [2020.0, 2026.5, 2026.5, 2026.5]},
        index=["old", "kumo_s", "kumo_m", "kumo_l"],
    )
    ordered = res.by_release(lb)
    assert list(res.record_holders(ordered).index) == ["old", "kumo_l"]


def test_select_focus_takes_top_k_per_category():
    lb = pd.DataFrame(
        {"elo": [1500, 1400, 1300, 1000, 900], "category": ["A", "A", "A", "B", "B"]},
        index=["a1", "a2", "a3", "b1", "b2"],
    )
    assert res.select_focus(lb, 1) == {"a1", "b1"}
    assert res.select_focus(lb, 2) == {"a1", "a2", "b1", "b2"}
    assert res.select_focus(lb, None) == set(lb.index)
    assert res.select_focus(lb, 1, always=("a3", "zzz")) == {"a1", "b1", "a3"}


def test_normalized_score_best_is_one_median_is_zero():
    per_task = pd.DataFrame(
        {"dataset": ["d"] * 3, "model": ["good", "mid", "bad"], "metric_error": [0.1, 0.2, 0.9]}
    )
    score = res.normalized_score(per_task)
    assert score["good"] == pytest.approx(1.0)
    assert score["mid"] == pytest.approx(0.0)
    assert score["bad"] == pytest.approx(0.0)  # clipped


def test_every_scope_model_has_metadata():
    with open(res.DEFAULT_SCOPE) as f:
        scope_models = json.load(f)["models"]
    unknown = [m for m in scope_models if model_info.category(m) == "Other"]
    # AutoGluon presets are a reference line, not a ranked model.
    assert [m for m in unknown if not m.startswith("AUTOGLUON")] == []


def _page_filter_config(path):
    """The ``var C = {...}`` configuration the filter script of a figure page carries."""
    page = path.read_text(encoding="utf-8")
    start = page.index("var C = ") + len("var C = ")
    return json.JSONDecoder().raw_decode(page[start:])[0]


def test_generate_all_writes_static_interactive_and_index(tmp_path):
    pytest.importorskip("plotly")
    from raman_bench.plotting import generate_all

    path, scope, tl = _hpo_results(tmp_path, n_clf=5, n_reg=6)  # >= MIN_CD_TASKS per task type
    out = tmp_path / "figures"
    written = generate_all(
        path, out, scope=scope, target_list=tl, bootstrap_rounds=10, focus_top_k=1, dataset_figures=False
    )
    for stem in ("elo_ranking_combined", "improvability_vs_time",
                 "elo_vs_release_date", "pairwise_win_rates", "efficiency_overview", "critical_difference"):
        assert (out / "static" / f"{stem}.png").exists()
        assert (out / "static" / f"{stem}.pdf").exists()
    for stem in ("elo_ranking", "improvability_vs_time",
                 "elo_vs_release_date", "pairwise_win_rates", "efficiency_overview", "critical_difference"):
        assert (out / "interactive" / f"{stem}.html").exists()
    assert not (out / "interactive" / "elo_ranking_combined.html").exists()  # one Elo figure, with a Tasks switch
    for stem in ("elo_ranking", "improvability_vs_time", "elo_vs_time", "elo_vs_release_date"):
        page = (out / "interactive" / f"{stem}.html").read_text(encoding="utf-8")
        assert 'id="rb-bar"' in page and "data-mode=\"provider\"" in page, stem  # the filter bar replaced the legend
    elo = (out / "interactive" / "elo_ranking.html").read_text(encoding="utf-8")
    for stem in ("elo_ranking", "improvability_vs_time", "elo_vs_time", "elo_vs_release_date", "efficiency_overview",
                 "pairwise_win_rates", "pairwise_win_rates_all"):  # every filterable figure has the Tasks row
        page = (out / "interactive" / f"{stem}.html").read_text(encoding="utf-8")
        assert all(f'data-view="{g}"' in page for g in ("all", "classification", "regression")), stem
    assert 'id="rb-bar"' not in (out / "interactive" / "critical_difference.html").read_text(encoding="utf-8")  # fixed model set
    cfgs = {stem: _page_filter_config(out / "interactive" / f"{stem}.html")
            for stem in ("elo_ranking", "efficiency_overview", "pairwise_win_rates_all", "elo_vs_time")}
    assert all(list(c["views"]) == ["all", "classification", "regression"] for c in cfgs.values())
    assert list(cfgs["elo_ranking"]["views"]) == ["all", "classification", "regression"]
    assert cfgs["elo_ranking"]["cat_axis"] == "x" and cfgs["elo_ranking"]["bars"]["px"][0] > 0  # models along the bottom, a minimum bar width
    top = max(cfgs["elo_ranking"]["models"].values(), key=lambda m: m["elo"]["all"])["name"].split(" (")[0]
    assert cfgs["elo_ranking"]["views"]["all"]["order"][0].startswith(top)  # best on the left
    assert 'data-mode="cat"' in elo and "Best per category" in elo and "model line" not in elo
    assert "window.rbInit" in elo and "e.data.rbState" in elo  # a host page can drive the figure and hide its bar
    assert cfgs["efficiency_overview"]["cat_axis"] == "y" and cfgs["efficiency_overview"]["by"] == "elo"
    assert cfgs["pairwise_win_rates_all"]["kind"] == "matrix"
    for group, view in cfgs["pairwise_win_rates_all"]["views"].items():  # one matrix and one header per task group
        assert set(view["matrix"]) <= set(cfgs["pairwise_win_rates_all"]["models"]) and group in view["header"].lower()
    assert cfgs["elo_vs_time"]["by"] is None
    assert all(e > 0 and m["provider"] for m in cfgs["elo_ranking"]["models"].values() for e in m["elo"].values())
    assert not (out / "interactive" / "metrics_vs_time.html").exists()
    assert not (out / "static" / "metrics_vs_time.png").exists()  # dropped: Elo vs. time shows the same trade-off
    for group in ("all", "classification", "regression"):
        assert (out / "static" / f"elo_vs_time_{group}.png").exists()
        assert (out / "static" / f"elo_vs_time_new_{group}.png").exists()
    assert (out / "static" / "elo_vs_time_new.png").exists()
    board = pd.read_csv(out / "leaderboards" / "leaderboard_regression.csv")
    assert "provider" in board.columns and board["provider"].notna().all()
    assert written["index"][0].read_text().count("<section>") >= 6


def test_composition_and_reference_benchmarks_offline():
    from raman_bench.plotting import overview

    ref = overview.reference_benchmarks()
    assert ref.groupby("benchmark").size().to_dict() == {"TALENT": 300, "TabArena": 51, "UCR": 138, "UEA": 36}
    ov = pd.DataFrame({
        "dataset": ["a", "b", "c"], "name": ["A", "B", "C"],
        "domain": ["Medical", "Chemical", "Chemical"], "task_type": ["Classification", "Regression", "Regression"],
        "n_spectra": [100, 50, 25], "n_features": [1000, 500, 800], "n_targets": [1, 2, 1],
        "source": ["Zenodo", "Kaggle", "Zenodo"], "new": [True, False, False],
    })
    donuts = {title: dict(zip(labels, values)) for title, labels, values, _ in overview._composition(ov)}
    assert donuts["Spectra by domain"] == {"Medical & Clinical": 100, "Chemical & Industrial": 75}
    assert donuts["Datasets by task"] == {"Classification": 1, "Regression": 2}
    assert donuts["Data sources"] == {"Kaggle": 1, "Zenodo": 2}
    assert donuts["New vs. existing"] == {"First published with RamanBench": 1, "Previously published": 2}


def test_known_contamination_is_marked_and_explained(tmp_path):
    assert model_info.display_name("RAMANPFN") == "RamanPFN" + model_info.CONTAMINATION_MARK
    assert model_info.display_name("RAMANPFN", mark=False) == "RamanPFN"
    assert model_info.contamination("RF") is None

    import matplotlib.pyplot as plt

    from raman_bench.plotting import static

    fig, ax = plt.subplots()
    ax.set_title(model_info.display_name("RAMANPFN"))
    static.save(fig, tmp_path, "flagged", formats=("png",))
    assert (tmp_path / "flagged.png").exists()

    pytest.importorskip("plotly")
    import plotly.graph_objects as go

    from raman_bench.plotting import interactive

    page = interactive.write(go.Figure(go.Scatter(x=[1], y=[1], name=model_info.display_name("RAMANPFN"))),
                             tmp_path, "flagged")
    assert "arXiv:2608.02157" in page.read_text(encoding="utf-8")
    clean = interactive.write(go.Figure(go.Scatter(x=[1], y=[1], name="Random Forest")), tmp_path, "clean")
    assert "arXiv:2608.02157" not in clean.read_text(encoding="utf-8")


def test_new_models():
    assert model_info.is_new("TABDPT-V1.3")
    assert model_info.is_new("HIVECOTEV2")
    assert not model_info.is_new("RF")
    assert not model_info.is_new("REALTABPFN-V2.6")


def test_closed_api_models_are_marked_once_per_note():
    assert model_info.display_name("CHAKRA-TAB") == "Chakra-Tab" + model_info.CLOSED_API_MARK
    notes = model_info.figure_notes(" ".join(model_info.display_name(m) for m in ("CHAKRA-TAB", "CHAKRA-TAB-FULL", "RF")))
    assert notes == [f"{model_info.CLOSED_API_MARK} API"]  # one short note, however many models carry the mark


def test_figure_notes_explain_marks():
    assert model_info.figure_notes("Random Forest, XGBoost") == []
    notes = model_info.figure_notes("RamanPFN† and OrionMSP (clf. only)")
    assert len(notes) == 2
    assert notes[1] == model_info.SUBSET_NOTE


def test_critical_difference_ranks_and_groups(tmp_path):
    pytest.importorskip("autorank")
    path, scope, tl = _hpo_results(tmp_path, n_clf=6, n_reg=8)
    scores = res.score_all(res.load_results(path, scope=scope, target_list=tl), bootstrap_rounds=10)
    cd = res.critical_difference(scores["regression"])
    assert cd.mean_rank.index[0] == "TABPFN-V3"
    assert cd.mean_rank.is_monotonic_increasing
    assert cd.n_tasks == scores["regression"].n_tasks
    assert cd.cd > 0 and 0 <= cd.pvalue <= 1
    # Every group spans models whose mean ranks lie within the critical difference.
    for a, b in cd.groups:
        assert cd.mean_rank.iloc[b] - cd.mean_rank.iloc[a] <= cd.cd
    assert "ROCKET" not in cd.mean_rank.index  # classification only


def test_mobile_layout_stacks_panels_and_keeps_desktop_height(tmp_path):
    pytest.importorskip("plotly")
    import re

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from raman_bench.plotting import interactive

    fig = make_subplots(rows=1, cols=2, subplot_titles=["Classification", "Regression"])
    fig.add_trace(go.Scatter(x=[1], y=[1]), row=1, col=1)
    fig.add_trace(go.Scatter(x=[1], y=[1]), row=1, col=2)
    fig.update_layout(height=620)
    spec = interactive.mobile_spec(fig)
    lay = spec["layout"]
    assert lay["xaxis.domain"] == lay["xaxis2.domain"] == [0, 1]
    assert lay["yaxis.domain"][0] > lay["yaxis2.domain"][1]  # first panel on top
    assert lay["annotations[0].x"] == lay["annotations[1].x"] == 0.5
    assert spec["mobile_height"] > 620

    wide = go.Figure(go.Bar(x=["a"], y=[1]))
    interactive.set_mobile(wide, min_width=900)
    assert interactive.mobile_spec(wide) == {"min_width": 900}

    # The Space sizes its iframe from the last '"height":N' in the page; the phone spec must not add one.
    page = interactive.write(fig, tmp_path, "stacked").read_text(encoding="utf-8")
    assert "frameElement" in page
    assert 'addEventListener("resize"' in page  # switches layout without a reload
    assert re.findall(r'"height":(\d+)', page)[-1] == "620"


def test_highlight_colours_only_the_listed_models(tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    from raman_bench.plotting import generate_all, pipeline

    seen = []
    real = pipeline.static.plot_tradeoff

    def spy(scores, focus, *args, **kwargs):
        seen.append((focus["all"], kwargs.get("strict")))
        return real(scores, focus, *args, **kwargs)

    monkeypatch.setattr(pipeline.static, "plot_tradeoff", spy)
    path, scope, tl = _hpo_results(tmp_path, n_clf=5, n_reg=6)
    model = next(iter(MODELS))
    generate_all(
        path, tmp_path / "figures", scope=scope, target_list=tl, bootstrap_rounds=10,
        highlight=(model.lower(),), dataset_figures=False, make_interactive=False,
    )
    assert seen and all(focus == {model} and strict for focus, strict in seen)
    assert (tmp_path / "figures" / "static" / "elo_ranking_combined.png").exists()


@pytest.mark.parametrize("key, effort", [("TABPFN-V3.5-THINKING", "high"), ("TABPFN-V3.5-THINKING-MAX", "max")])
def test_thinking_system_is_a_named_new_tabular_foundation_model(key, effort):
    assert model_info.is_new(key)
    name = "TabPFN v3.5 Thinking" + ("" if effort == "high" else f" {effort}")  # the default effort has no suffix
    assert model_info.display_name(key) == name + model_info.CLOSED_API_MARK
    assert model_info.display_name(key, mark=False) == name


def test_tabpfn4_api_system_is_a_named_new_model_flagged_as_closed_api():
    assert model_info.is_new("TABPFN-V4") and model_info.is_closed_api("TABPFN-V4")
    assert model_info.display_name("TABPFN-V4") == "TabPFN v4" + model_info.CLOSED_API_MARK
    assert model_info.provider("TABPFN-V4") == "Prior Labs"


def test_pareto_optimal_models_stay_coloured_with_an_explicit_highlight():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from raman_bench.plotting import static

    lb = pd.DataFrame(
        {
            "median_time_total_per_1k_s": [1.0, 10.0, 100.0, 50.0],
            "elo": [1100.0, 1300.0, 1500.0, 1200.0],  # A, B, C are on the front; D is dominated by B
            "display_name": ["A", "B", "C", "D"],
        },
        index=["A", "B", "C", "D"],
    )
    fig, ax = plt.subplots()
    static._tradeoff_ax(ax, lb, "elo", "Elo", True, {"D"}, "t", strict=True)
    muted, shown = ax.collections[:2]  # scatter order in _tradeoff_ax
    assert len(muted.get_offsets()) == 0 and len(shown.get_offsets()) == 4  # D (highlighted) plus the front A, B, C
    plt.close(fig)


def test_spotlight_figures(tmp_path):
    from raman_bench.plotting import spotlight

    path, scope, tl = _hpo_results(tmp_path)
    scores = res.score_all(res.load_results(path, scope=scope, target_list=tl), bootstrap_rounds=10)["all"]
    out = tmp_path / "spot"
    # keys are matched case-insensitively; a second model may be hidden from the release plot
    files = spotlight.plot_spotlight_tradeoff(scores, ["tabpfn-v3", "RAMANPFN"], out, ("png",))
    files += spotlight.plot_spotlight_release(scores, ["TABPFN-V3"], out, ("png",), hide=["RAMANPFN"])
    assert all(f.exists() and f.stat().st_size > 10_000 for f in files)
    with pytest.raises(ValueError, match="spotlight needs"):
        spotlight.plot_spotlight_tradeoff(scores, ["NOT-A-MODEL"], out, ("png",))
    with pytest.raises(ValueError, match="spotlight needs"):
        spotlight.plot_spotlight_tradeoff(scores, ["RF", "LR", "ROCKET"], out, ("png",))


def test_figure_script_sizes_the_iframe_from_the_figure_not_the_body():
    from raman_bench.plotting import interactive

    # body.offsetHeight is at least the iframe's own height, so sizing the iframe from it grew the page
    # by a few pixels on every resize event, without end.
    assert "(document.body.offsetHeight + 24)" not in interactive._MOBILE_JS
    assert "getBoundingClientRect().bottom" in interactive._MOBILE_JS


def test_provider_groups_the_variants_of_a_model_and_defaults_to_the_model_itself():
    assert model_info.provider("REALTABPFN-V2") == model_info.provider("TABPFN-V3.5-THINKING") == "Prior Labs"
    for variants in (("CAUSILO", "CAUSILO-1.5", "CAUSILO-1.5-LIGHT"), ("LATTICE", "LATTICE-TINY"),
                     ("KUMO-TABULAR", "KUMO-TABULAR-MEDIUM", "KUMO-TABULAR-SMALL"), ("HIVECOTEV2", "ROCKET", "HYDRA")):
        assert len({model_info.provider(m) for m in variants}) == 1, variants
    assert model_info.provider("RAMANNET") == "RAMANNET"

SYSTEMS = {"TABPFN-V4": (0.7, True), "CHAKRA-TAB": (0.55, True)}  # in models.SYSTEMS, so they form the systems pool


def test_figures_are_drawn_for_each_requested_pool(tmp_path):
    pytest.importorskip("plotly")
    from raman_bench.plotting import generate_all
    from raman_bench.plotting.pipeline import pool_figure_dir

    path, scope, tl = _hpo_results(tmp_path, n_clf=5, n_reg=6, models={**MODELS, **SYSTEMS})
    out = tmp_path / "figures"
    written = generate_all(
        path, out, scope=scope, target_list=tl, bootstrap_rounds=10, focus_top_k=1, dataset_figures=False,
        figure_pools=("models", "systems", "both"),
    )
    assert pool_figure_dir(out, "models") == out and pool_figure_dir(out, "systems") == out / "systems"
    for pool in ("models", "systems", "both"):
        base = pool_figure_dir(out, pool)
        for stem in ("elo_ranking", "elo_vs_time", "pairwise_win_rates", "critical_difference"):
            assert (base / "interactive" / f"{stem}.html").exists(), (pool, stem)
            assert (base / "static" / f"{stem}.png").exists(), (pool, stem)
        assert (base / "index.html").exists()
    assert {"elo_ranking", "systems/elo_ranking", "both/elo_ranking"} <= set(written)

    def drawn(pool):  # the models a pool's Elo ranking names
        page = (pool_figure_dir(out, pool) / "interactive" / "elo_ranking.html").read_text(encoding="utf-8")
        return {m for m in (*MODELS, *SYSTEMS) if model_info.display_name(m, mark=False) in page}

    assert drawn("models") >= {"RF", "TABPFN-V3"} and not drawn("models") & set(SYSTEMS)
    assert drawn("systems") >= set(SYSTEMS) and "TABPFN-V3" not in drawn("systems")
    assert drawn("both") >= {"RF", "TABPFN-V3", *SYSTEMS}


def test_default_draws_the_models_pool_only(tmp_path):
    from raman_bench.plotting import generate_all

    path, scope, tl = _hpo_results(tmp_path, n_clf=5, n_reg=6, models={**MODELS, **SYSTEMS})
    out = tmp_path / "figures"
    generate_all(
        path, out, scope=scope, target_list=tl, bootstrap_rounds=10, dataset_figures=False, make_interactive=False
    )
    assert (out / "static" / "elo_ranking_combined.png").exists()
    assert not (out / "systems").exists() and not (out / "both").exists()
    assert (out / "leaderboards" / "leaderboard_systems_all.csv").exists()  # every pool is still ranked


def test_unknown_figure_pool_fails_before_drawing(tmp_path):
    from raman_bench.plotting import generate_all

    path, scope, tl = _hpo_results(tmp_path)
    with pytest.raises(ValueError, match="unknown figure pool"):
        generate_all(path, tmp_path / "figures", scope=scope, target_list=tl, dataset_figures=False,
                     figure_pools=("everything",))
    assert not (tmp_path / "figures").exists()


def test_a_small_pool_colours_every_model(tmp_path, monkeypatch):
    from raman_bench.plotting import generate_all, pipeline

    seen = {}
    real = pipeline.static.plot_tradeoff

    def spy(scores, focus, st, *args, **kwargs):
        seen[str(st)] = focus["all"]
        return real(scores, focus, st, *args, **kwargs)

    monkeypatch.setattr(pipeline.static, "plot_tradeoff", spy)
    path, scope, tl = _hpo_results(tmp_path, n_clf=5, n_reg=6, models={**MODELS, **SYSTEMS})
    generate_all(
        path, tmp_path / "figures", scope=scope, target_list=tl, bootstrap_rounds=10, focus_top_k=1,
        dataset_figures=False, make_interactive=False, figure_pools=("systems",),
    )
    (focus,) = {tuple(sorted(f)) for k, f in seen.items() if "systems" in k and "new" not in k}
    assert set(focus) >= set(SYSTEMS) | {"RF"}  # nothing is greyed out
