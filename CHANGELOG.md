# Changelog

All notable changes to RamanBench are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
The major version is the benchmark version: every 1.x release runs and scores benchmark v1.
Minor releases add models and features (and may change the API); patch releases fix bugs.
2.0.0 and 2.0.1 were benchmark v1 too, released before this scheme; benchmark v2 starts at 2.1.0.
The full rules are in [RELEASING.md](RELEASING.md).

---

## [Unreleased]

### Added

- **Thinkcat-Small** (`THINKCAT-SMALL`, PyPI `thinkcat==1.0.2`, Thinkcat Labs; code Apache-2.0, weights under the Thinkcat Non-Commercial Model License v1.0; autogluon/tabarena#845) as a model: a pretrained in-context tabular foundation model for classification and regression, trained on synthetic tables, run with its default configuration (16 ensemble members, no tuning) through the protocol's bagging. As for the TabArena foundation-model wrappers, the 3 bag folds give the out-of-fold scores and the test predictions come from one refit on all training rows (`refit_folds`). The weights are read from the Hugging Face Hub at a fixed commit. `bacteria_identification` has a 3,600 s time-limit override. `thinkcat==1.0.2` is added to the `models` extra.

## [1.9.0] — 2026-12-23

### Added

- **TabPOINT** (`TABPOINT`, package `tabpoint`, UofT RGK Lab; non-commercial: PolyForm Noncommercial 1.0.0 code, CC BY-NC 4.0 weights) as a model: one pretrained network for classification and regression,
  trained only on synthetic tables, run with its fixed prediction protocol (8 views, 4 on a training table of at least 4M
  cells; no tuning) through the protocol's bagging, with no per-model row cap. Thirteen datasets whose fit takes more than
  150 s on an H100 have a time-limit override (`model_time_limit_overrides` in `configs/v1/scope_default.json`: 7,200 s on
  six, 3,600 s on seven). A spectrum table wider than 500 columns with fewer than 50 training rows
  is read in 8 random 500-column subsets (`column_subsets_below_rows=50`, a fixed rule triggered by the table's shape). The
  weights are read from the Hugging Face Hub at a fixed commit (the gated repository `kingofabs/tabpoint`); `TABPOINT_CHECKPOINT`
  names a local folder in their place. The wrapper requires FlashAttention-4 on a GPU (`flash-attn-4`, a pre-release that
  the `fast` extra of `tabpoint` installs): a fit without it stops with an error that names the fix, and
  `TABPOINT_ALLOW_PLAIN_ATTENTION=1` runs on PyTorch's own attention kernel. The fit times behind the limits were measured
  without FlashAttention-4, so the limits also hold on that slower path. `tabpoint[fast]` is added to the `models` extra. All 405 folds ran; on the 135 tasks it is first overall (Elo 1540, inside the interval of the next three models), first on classification and fifth on regression. Its results are added to the bundled v1 reference (93 models); the published rows are unchanged.
- `scripts/plot_results.py --pools` (default: all three) and `generate_all(figure_pools=...)` draw the figures once per pool: the models pool
  in the output folder as before, the systems pool in `systems/` and models and systems together in `both/`, each scored on its own
  (`static/`, `interactive/` and `index.html` in each). The datasets figures (examples, composition) are drawn once. A pool with at most
  12 ranked models (the systems pool) colours every model instead of the top two per category. `generate_from_results` keeps drawing the
  models pool only unless `figure_pools` says otherwise. The leaderboard Space shows the set that matches its Models / Systems / Both
  selector.

### Changed

- The interactive figures can be driven by a page that embeds them: `window.rbInit` sets the state they start in and a `rbState` message
  (`{view, mode, colour, off}`) changes it, so one control bar of the page can replace the filter bar of every figure (the leaderboard Space does
  this). The bar inside a figure works as before when the page is opened on its own.
- `pipeline.generate_from_results` is split into `_draw_dataset_figures` and `_draw_pool_figures` (one pool's figures and gallery page), so a
  pool is one call; the returned dict has keys `systems/<figure>` and `both/<figure>` outside the models pool.

## [1.8.0] — 2026-12-19

### Added

- **Hyperbox** (`HYPERBOX`, PyPI `hyperbox-gbdt==0.1.0`, MIT; github.com/wakamex/hyperbox, autogluon/tabarena#795) as a model: Rust
  gradient-boosted trees that build an ensemble of presets with their own 8-fold internal cross-validation, classification and
  regression, on CPU. Run with the package default (preset `standard`, the `Hyperbox_c1_default` config of the TabArena pull
  request), through the protocol's bagging, with a 10800 s limit per fit instead of 600 s (`model_time_limit_overrides`): its internal
  cross-validation does not finish in 600 s on tables with thousands of columns. The internal cross-validation gets no group labels.
  `hyperbox-gbdt` is added to the `models` extra.
- **EXAONE Tabular 1.5** (`TA-EXAONE-TABULAR-1.5`, LG AI Research; autogluon/tabarena#798) as a model next to EXAONE Tabular 1.0, which
  stays as it is: new weights for the same architecture, a fixed ensemble of eight members per fold (up to 32 at refit), CUDA only,
  TabArena's wrapper with the default config through the protocol's bagging. The "Fast" preset of the same weights is not a separate
  entry (TabArena's own decision, #805). The inference code is BSD-3-Clause-LG AI Research; the weights are under the EXAONE AI Model
  License 1.2-NC, non-commercial research and education only. The 1.5 weights need another commit of `exaonetabular` than the 1.0
  weights, so it is installed where it runs: `pip install -r requirements-git-exaone15.txt`.
- **LightPFN-2** (`LIGHTPFN2`, lightpfn 2.0.1, Apache-2.0; autogluon/tabarena#779, #781) as a model next to LightPFN 1.5.1, which
  stays as it is: a 27.5M classifier and a 27.7M regressor pretrained on synthetic data, TabArena's wrapper with the default config
  through the protocol's bagging. `lightpfn==2.0.1` conflicts with the `lightpfn==1.5.1` of the image, so it is installed where
  LightPFN-2 runs.
- **FlexTab** (`FLEXTAB`, SAP, Apache-2.0, arXiv:2606.30336; github.com/SAP-samples/flextab) as a model: a flexible encoder-decoder
  tabular foundation model for in-context learning, classification and regression, run with the package defaults (context of
  at most 8192 rows, 8-fold bagging for larger tables, at most 499 random columns per bag for wide spectra) through the protocol's
  bagging. The checkpoint (`SAP/FlexTab`) and the sentence embedder it uses (`all-MiniLM-L6-v2`) are read from Hugging Face at fixed
  commits. The package needs Python 3.12 and `torch==2.10.0`, so it runs in the FirePFN image with the package installed on top
  (`requirements-git-flextab.txt`), not in the main image.
- **GRANDE** (`GRANDE`): gradient-based decision tree ensembles (Marton et al., ICLR 2024), classification and regression,
  TabArena default configuration, GPU tier. Install: `pip install -r requirements-git.txt` (pinned to a commit of
  `s-marton/GRANDE`, MIT).
- The RamanBench logo (`assets/logo/`: spectrum on a bench line, horizontal and stacked lockups in light and dark, a
  one-colour lockup, the symbol, favicons, and a 1280x640 social preview image), shown at the top of the README and the
  docs index.

### Changed

- `tabarena` is pinned to `b55bcfd8` (2026-12-18, was `54351caf`) for EXAONE Tabular 1.5, and the AutoGluon floor is
  `>=1.6.4b20261109,!=1.6.4` (was `1.6.3b20260917`): the 1.5 wrapper uses AutoGluon's shared-weights API, which stable 1.6.4 lacks.
  TabArena moved `tabarena.benchmark`, `tabarena.end_to_end` and `tabarena.nips2025_utils` into `tabarena.legacy`; the old names still
  import (with a `DeprecationWarning`), so RamanBench's imports are unchanged. Results of every model already run stay as they are.
- The leaderboard ranks models and systems apart. A system (`raman_bench.systems.SYSTEMS`: Chakra-Tab, TabFM+, TabLDM+, TabPFN v3.5 Thinking, TabPFN v4 and v4 Thinking, LightGBM-Prep-FTE25) does its own validation and
  ensembling and is fit once per outer fold, so its Elo against models that go through the protocol's bagging is not a fair comparison.
  `scripts/plot_results.py` writes `leaderboard_models_*.csv` and `leaderboard_systems_*.csv` next to `leaderboard_*.csv` (both together): each pool is scored on its
  own, with Random Forest = 1000 and the AutoGluon references kept in every pool, and the rows carry an `is_system` column. Every figure
  draws the models pool only, so no figure compares a model with a system. `raman_bench.plotting.results.pool_results` and `score_pools` do the split.
- `scripts/run_experiment.py` and `run_experiment_batch.py` default to `--num-bag-folds 3`, the value in `protocol.json` (it was 8). A run without the flag
  now uses the protocol's bagging; 8 folds fail on datasets whose smallest class has fewer than 8 samples (`comfile_stroke`,
  `serum_alzheimer_disease`, `cspp_serum_metabolites`) and score differently from the published sweep. Pass `--num-bag-folds 8` for the old setting.
  Results already cached with another value are not refit (the cache key does not encode it).
- The hosted-API models no longer have "(API)" in their display name (Chakra-Tab, TabPFN v3.5 Thinking, TabPFN v4); the ‡ mark after the name says it. The default thinking effort (high) has no suffix either: "TabPFN v3.5 Thinking" and "TabPFN v3.5 Thinking max".
- `TABPFN-V3.5-THINKING-MAX` is out of the leaderboard scope: only the default effort (high) of the thinking system is listed. The system and its results stay.
- The bundled v1 reference (`data/precomputed/v1/`) is rebuilt from the full sweep: 92 models (was 72) on 135 tasks, adding Causilo 1.5 and
  1.5 (Light), EpICL, EXAONE Tabular 1.5, FlexTab, FTFM, GRANDE, Hyperbox, InPriora, LATTICE and LATTICE-Tiny, LightGBM-Prep-FTE25, LightPFN-2, LimiX-2M,
  LimiX-2-1016, TabPack, TabPFN v3.5 Thinking, TabPFN v4 and v4 Thinking, and TabSil 1.5. Models with unfinished or failed folds
  (FlexTab 342 of 405 folds, GRANDE 376, EpICL 342 since it is regression only, FTFM 60 since it is classification only, EXAONE Tabular 1.5 402: the three `bacteria_identification` folds failed in both attempts) keep
  the folds they have; the missing ones are documented failures, not imputed.
- **TabAbax** was rerun after a fix of the run setup (the `context_subsample` option was missing from the installed package); its 405 folds replace
  the earlier ones in the leaderboard and the reference.

## [1.7.0] — 2026-12-05

### Fixed

- The group id kept for the inner group folds (`inner_group_folds`, default since 1.5.0) was part of the table the
  preprocessing recipe was fitted on and the augmentation worked on. Models drop it before training, but the Raman
  deep-learning models augment their training spectra: their noise was scaled by a standard deviation that included the
  group codes, and a missing code made it NaN. PLS could fail with "array must not contain infs or NaNs". Results of
  augmenting models on grouped datasets made with the earlier code are affected.

### Changed

- Benchmark v1 keeps the published LiMiX-2 and LiMiX (16M, with retrieval); `main` was restored (#242). Benchmark v2 runs
  their successors instead: `LIMIX2-1016` and LiMiX without retrieval (`RamanBench-LimiX-NoRetrieval`).

- Benchmark v2 reads the HF mirror's branch `v2` (`raman_bench.benchmark.MIRROR_REVISION`). On it,
  `head_neck_cancer` (subject ids) and `bacteria_identification` (sample and patient ids) are grouped; their
  earlier v2 results were computed on ungrouped folds and are redone (#161).
- Benchmark v1 reads the HF mirror at its tag `v1` instead of the branch `main` (`raman_bench.benchmark.MIRROR_REVISION`),
  and `raman-data` is pinned to `==1.9.0`, so later dataset changes (made for benchmark v2) cannot change v1's data.
  Existing split caches are rebuilt once under `datasets_processed/seed_*/revision_v1/`.

### Added

- **EpICL** (`EPICL`, PyPI `epicl>=0.1.0`, BSD-3-Clause, arXiv:2612.04473) as a model, regression only (like `NORI`; a
  classification task is skipped): a pretrained in-context regressor that keeps NVIDIA's Kumo-Tabular trunk frozen and retrains
  its last layers, run with the package defaults (large, not latent, 16 estimators, exact conditioning) through the protocol's
  bagging, scored on its predictive mean. The weights are read from the Hugging Face Hub repo `PotoSacho/epicl` at a fixed
  commit (the one the tag `v1.0.0` points to). `epicl` is added to the `models` extra.
- `tests/test_configs_v2.py`: v2's target list, exclusions, dataset lists and scope agree with each other, and its v1 targets are those of v1 unchanged.
- **LimiX-2-1016** (`LIMIX2-1016`, Stable AI, released 2026-11-10; `stable-ai/LimiX-2-1016`, classification and regression) replaces
  LimiX-2 on the leaderboard. It is TabArena's LimiX-2 model with its own results folder. `LIMIX2` leaves the v1 scope; its
  results stay on disk as history.
- The LimiX package pin moves from `774aa3e` to `a917fa0`, the commit TabArena's wrapper is written against. With the old one,
  preprocessing was fitted on training and test rows together, so a prediction depended on the other test rows; the earlier
  `LIMIX2` results were made that way. `tests/models/test_limix_query_independence.py` checks it with real fits.
- **TabSil 1.5** (`TABSIL-V1.5`, PyPI `tabsil>=0.2.2`, Apache-2.0, released 2026-12-04) as a model: one pretrained network
  for classification and regression, run with its default inference (8 preprocessing members, at most 768 columns per
  member, no tuning) through the protocol's bagging, with no per-model row cap or time-limit override. The weights are read
  from the Hugging Face Hub repo `aiden-jeon/tabsil-1-5` at a fixed commit (the one the tag `v1.5` points to). `tabsil`
  is added to the `models` extra.
- **TabPFN-4 Thinking** (`TABPFN-V4-THINKING`, Prior Labs) on the hosted API, the `TABPFN-V3.5-THINKING` setup with the model pinned
  to `v4_default`: one thinking fit per outer fold at effort `high`, not through AutoGluon's bagging, paced to the account's
  thinking limit, with the API's own timeout cap for TabPFN-4 (`TabPFN35ThinkingSystemModel` takes an `api_version` for it).
  Results in `TabPFN-V4-Thinking-high`. The data of every fold is sent to Prior Labs.
- **TabPFN-4** (`TABPFN-V4`, Prior Labs) as a system on Prior Labs' hosted API (`tabpfn-client >= 0.11.0`, key in `TABPFN_TOKEN`).
  One plain fit per outer fold, not through AutoGluon's bagging (the API ensembles 4 estimators itself), with the model
  pinned to `v4_default` so a later change of the API's default cannot change results. No group column and no sample weights
  are sent, as for every v1 model. The data of every fold is sent to Prior Labs; the open weights are announced for 2027.
  `TabPFN35ThinkingSystemModel` gained hooks for this (`api_name`, `paced`, `_estimator_kwargs`); its behaviour is unchanged.
- **LimiX-2M** (`LIMIX-2M`, Stable AI, 2M parameters, classification and regression; `stable-ai/LimiX-1_2M`), next to LimiX (16M):
  TabArena's LimiX data handling and retrieval-free configs with upstream's 1.0 network and predictor (`inference.v1_0` of the LimiX package
  used for LimiX-2), because the code vendored in TabArena cannot build this checkpoint. It runs without retrieval: LimiX's retrieval
  groups the test rows, so a prediction depends on the other test rows (and the 2M network crashes in it). Needs Python >= 3.12 and a
  GPU, like LimiX-2.
- **LimiX** (`LIMIX`, 16M) runs without retrieval, under the new result name `RamanBench-LimiX-NoRetrieval`; its results are
  rerun. With retrieval, a prediction depended on the other test rows.
- Benchmark v1 lists LimiX-2-1016 as its own entry next to the published LiMiX-2; v2 runs only the 1016 checkpoint.
- **FTFM** (`FTFM`, Grabocka group, arXiv 2610.25558, classification only) is in the v1 scope: the model was already wired, but never run.
  Its own coding for more than ten classes failed in TabArena's wrapper (each sub-ensemble refit on all classes); fixed in `Prep_FTFM`.
- `tests/test_configs_v1.py`: the v1 scope, target list, core target list, exclusions and dataset lists agree with each other (same targets, exclusion reasons, datasets and models).
- Failure labels and a setup record for every fold (`raman_bench.run_record`). A fold that raises leaves a `failure.json` with a
  uniform label (`oom_gpu`, `oom_cpu`, `timeout`, `error`); a finished fold leaves a `setup.json` with the package versions, the hardware,
  whether it was a bagged or a system run, and the time limit, bag folds and row cap it ran under. `aggregate_results.py` writes
  `failures.csv` and logs the failed folds per model (`missing` for a fold that left no record). `compare()` warns when it cannot check
  that results follow the protocol's bagged fit. `docs/protocol.md` describes models and systems, failures and the setup record.
- **Causilo 1.5** (`CAUSILO-1.5`) and **Causilo 1.5 (Light)** (`CAUSILO-1.5-LIGHT`, the library's `mode="light"`) (Nums AI, PyPI `causilo>=1.5.0`, released 2026-11-25) as a new model next to Causilo 1.0
  (`CAUSILO`, results unchanged): the package's new default network with the full training context and the library's own
  ensemble size. The `causilo` pin is now `>=1.5.0`; the `CAUSILO` wrapper passes `model_version="1.0"` when the installed
  causilo has that argument, so the 1.0 key keeps meaning Causilo 1.0. Row cap 30000 (above the 5000 of `CAUSILO`; the benchmark-wide 10000 cap on mlrod, wheat_lines and bacteria_identification still applies) and the same time-limit overrides as `CAUSILO`.
- **LightGBM-Prep-FTE25 as a system** (`LGBM-PREP-FTE25`, `raman_bench.systems.lgbm_prep_fte`, run with `scripts/run_system.py`):
  Yandex Research's PriorTune system, a portfolio of 26 LightGBM configs (8 with TabPrep features), each an 8-fold bag, combined by
  greedy ensemble selection. This is the BeyondArena portfolio, whose bags use group-aware inner splits. Copied from the open
  autogluon/tabarena#746 (head b1f728ae) until the TabArena pin has it; only the import paths and the bag budget differ: every bag
  gets the protocol's 600 s, as a model config does, where upstream splits the budget over the bags. CPU only.
- Spotlight figures (`raman_bench.plotting.spotlight`): Elo vs. time with the Pareto front, and Elo vs. release date with the
  running best, with one or two models in the foreground (callout with Elo and rank, halo markers) and the other front or
  record models named in grey. `plot_results.py --highlight A B` writes them as `spotlight_elo_vs_time` and
  `spotlight_elo_vs_release_date`; `plot_spotlight_tradeoff` takes `per_spectra` and `time_col`, `plot_spotlight_release`
  takes `hide` (a model released the same day).
- **TabPFN-3.5-Thinking as a system** (`TABPFN-V3.5-THINKING`, `raman_bench.systems`, run with `scripts/run_system.py`): Prior Labs'
  hosted model, one thinking fit per outer fold as Prior Labs asked, not through AutoGluon's bagging (about four API fits per
  fold). Effort `high`, the key from `TABPFN_TOKEN`. It waits out the API's rate limit (10 fits a minute, 30 an hour; refused
  fits are repeated after the server's wait) and does not send the group column. Based on the system in autogluon/tabarena#732.
  `scripts/run_tabpfn_thinking.py`, which goes through `evaluate_estimator` and so bags, gives a different variant.
  The API's own timeout cap for the effort (7200 s at `high`) is sent as `thinking_timeout_s`, and the system has no outer
  time limit (`System.unlimited_time`), so no fit is cut off by the 600 s protocol budget. Spectra wider than the API's 23,000
  columns would be binned (none are; the widest task has about 11,700). Fits from parallel workers are spaced through a lock
  file (`TABPFN_FIT_INTERVAL_S`, 125 s) to stay under 30 an hour. All 405 folds ran with 0 failures.
- `TABPFN-V3.5-THINKING-MAX`: the thinking system at the API's highest effort (`max`), results in `TabPFN-V3.5-Thinking-max`;
  in the leaderboard scope next to `TABPFN-V3.5-THINKING` (`high`). All 405 folds ran with 0 failures.
- Plots: with an explicit highlight list (`highlight=` in `compare` and `generate_all`, `--highlight` in `plot_results.py` and
  `plot_tradeoff_100k.py`), the Pareto-optimal models of the trade-off plots stay coloured instead of turning grey.
- The footnotes under the leaderboard figures are one short line per mark (`‡ API`) instead of a sentence naming every model.
- `CITATION.cff`: the software's metadata with the NeurIPS paper as the preferred citation, so GitHub shows
  "Cite this repository"; its version is part of the release steps.
- Four models from upstream TabArena main, all GPU, all with binary, multiclass and regression: **Inpriora**
  (`INPRIORA`, Ant Group, Apache-2.0), **TabPack** (`TABPACK`, Yandex Research, Apache-2.0; an ensemble of MLPs),
  **Lattice** and **Lattice-tiny** (`LATTICE`, `LATTICE-TINY`, Nanjing University). The Lattice weights are
  CC-BY-NC-4.0, non-commercial. Inpriora and TabPack install with `pip install -r requirements-tabarena-git.txt`;
  Lattice needs `pip install --no-deps -r requirements-lattice-git.txt` because it pins `torch==2.7.1`, which cannot
  be resolved together with the `nori` extra.
  They are in `configs/v1/scope_default.json`; no results yet.

### Changed

- Renamed `raman_bench.model` to `raman_bench.prep_hyperparameters` (it only holds `build_prep_model_hyperparameters`), moved
  `get_seeds` from `raman_bench.seeds` into `raman_bench.seeding` (`raman_bench.get_seeds` is unchanged), and renamed
  `scripts/plot_v1_results.py` to `scripts/plot_per_model_results.py`.
- Docstrings and script headers no longer say "v1" where they apply to both benchmark versions, and no longer point at the
  removed v0.1 pipeline or at plan documents that do not exist.
- Interactive figures: the Elo ranking is one figure with a "Tasks" switch (all tasks, classification, regression) instead of an all-tasks
  and a stacked classification/regression version (the static `elo_ranking_combined` stays); the pairwise win-rate matrices and the
  efficiency figure get the same category and best-per-provider / best-per-category filters as the other figures ("best" by Elo).
  The critical difference diagrams have no filter bar: their significance bars belong to a fixed set of models.
- `leaderboard_*.csv` gain a `provider` column, for the filters of the leaderboard tables on the Space.
- Interactive figures: every figure with a filter bar (Elo ranking, Elo and improvability vs. time, Elo vs. release date, efficiency, both
  pairwise win-rate matrices) has a "Tasks" row: all tasks, classification or regression. They are single-panel figures now (the two-panel
  classification / regression layout of the trade-off figures is gone), and "best per provider / category" uses the Elo of the chosen
  task group. The critical difference diagrams stay as they are.
- Interactive figures: the model filter has "Every model", "Best per provider" and "Best per category" (the best model of each category:
  one tabular foundation model, one gradient booster, ...). Lattice and Lattice-tiny share a provider, as do the three aeon time series
  classifiers (HIVE-COTE 2, ROCKET, Hydra).
- Interactive Elo ranking: every model is sorted by Elo (models rated on one task type only used to be appended on the right, out of
  order, and dropped out of the order after a filter change). The bars keep a minimum width (40, 36 or 32 px by screen width): the figure
  is as wide as the models shown need, and the page scrolls sideways.
- `configs/` has one folder per benchmark version. The loose v0.1 files moved into `configs/v0.1/` (`benchmark_v0.1.json` is now `benchmark.json`; `datasets/` and `models/` came with it), and `configs/v1/quality_exclusions.json` is now `configs/v1/exclusions.json`, the name benchmark v2 uses. `configs/README.md` says what each folder is.
- Benchmark v2 `configs/v2/datasets/` files are `all.json` and `new.json` (were `v2_all.json`, `v2_only.json`).
- The k8s submit scripts share one `submit_job.submit_k8s_job` (ConfigMap, then `kq submit`). `submit_dataset_sweep.py`
  used `kubectl apply` for the Job and now queues it through `kq`.
- **Five requirements files became two.** `requirements-tabarena-git.txt`, `requirements-models-git.txt` and
  `requirements-tabomics-git.txt` are now `requirements-git.txt` (one `pip install -r`; the combined set resolves
  on Python 3.11, checked with `uv pip compile`). `requirements-lattice-git.txt` and `requirements-limix2-git.txt`
  are now `requirements-git-nodeps.txt`, installed with `pip install --no-deps -r` because their torch pins clash
  with the rest; the LimiX line only applies on Python 3.12. The Dockerfile, CI and docs use the new names.
- Aggregation prints progress: the fold check (per loaded task and every 5000 results, with ETA), the fold metrics (every
  5000 files), and a line before and after TabArena's recycling step, which has no output of its own.
- **Inner bagging folds of grouped classification tasks stratify over the groups when every group holds a single class**
  (`PER_GROUP` in TabArena's validation metadata; `_group_label_type` in `splitting.py`). Before, sklearn's
  `StratifiedGroupKFold` split the rows, which stratifies only approximately, and a class with few groups could be left
  out of one inner training part entirely (TabArena then stops with "Missing Train Stratification Values"; found on
  RamanSTS, where all 7 pleomorphic liposarcoma maps landed in one inner fold). Groups that mix classes, and regression
  tasks, keep the row-wise split. Results computed with the old split on single-class-group tasks are not comparable.
  Of the stored results, only the 96 folds of Inpriora, TabPack, Lattice and Lattice-tiny on `alzheimer`,
  `comfile_stroke`, `covid19_salvia`, `cspp_serum_metabolites`, `locust_phase_hemolymph`, `parkinson`,
  `serum_alzheimer_disease` and `serum_prostate_cancer` used it; they are rerun.
- `scripts/run_system.py` gives every fold its own OpenML cache directory. Parallel workers (`--workers`) shared one, and one
  worker could read a dataset file another was still writing ("Unknown file type for file 'ignored'").
- The README is now a short overview (146 lines instead of 859). The details moved to `docs/`: installation,
  comparing a model, the preprocessing interface, models, protocol, architecture, running the benchmark and the
  contributor agents, indexed in `docs/README.md`. The preprocessing transformers and recipes have their own page,
  `docs/preprocessing.md`.
- The `tabarena` pin moves from `bfa8c50c` (2026-11-13) to `39c3b4a8` (2026-11-20), for the four models above; the
  extras `inpriora` and `tabpack` join the install line. The other commits in between change how TabArena stores
  results only for bags fit with `oof_per_fold` (which RamanBench does not use) and touch its audit and reporting tools;
  no model RamanBench already runs changes.
- `recipe_description` spells the step "rubberband baseline" (was "rubber-band baseline"), as the Raman
  preprocessing paper does; the step itself is unchanged.
- Benchmark v2: one row cap, `max_train_samples = 30000`, for every dataset and every model (scope and protocol), instead of the
  dataset-keyed `max_train_samples_overrides` of 10000 on eight datasets. The per-model caps (`model_max_train_samples_overrides`)
  are removed from the v2 scope and protocol: every model gets the same row cut. `raman_bench.compare.row_cap` reads either form.
- Benchmark v2: the optimization budget (`time_limit`, 600 s as in v1) is separate from `max_run_time` (10800 s), the wall-clock after which a fold is cancelled. `run_experiment.py --max-run-time` (default: env `MAX_RUN_TIME`, set by the sweep scripts from the scope) runs the bag under the longer limit and caps each bagged model at 0.8 x the budget, the child budget a 600 s bag gave in v1. This replaces the single 10800 s limit.

### Removed

- `scripts/invalidate_v2_results.py` (one-off, nothing used it) and `tests/test_v2_config.py`, whose tests moved into
  `tests/test_configs_v2.py`.
- Benchmark v2 runs every model, LimiX-2 included, from one image: `Dockerfile.v2` (Python 3.12; `requirements-git-nodeps.txt` installs LimiX-2 without its `torch==2.9.1` pin). The separate `:py312` LimiX-2 image, its `image_overrides` entry and the special case for it in `cluster/model_progress_report.py` are gone from the code and docs.
- `requirements-{lattice,limix2,models,tabarena,tabomics}-git.txt`: every pin in them is already in `requirements-git.txt` or
  `requirements-git-nodeps.txt`, which the Dockerfile and CI install; no build used the five files.
- `cluster/run_autogluon_baseline.sbatch` (unused SLURM script) and `docs/PLAN_feat-tabarena-models-2026-11.md` (finished plan).
- `cluster/opportunistic_scheduler.py` (SLURM backlog scheduler), its tests, `cluster/scope.example.json`, and the scheduler
  section of the cluster-agent definitions. Submit with `cluster/submit_job.py` or `cluster/submit_full_benchmark.py`.
- Seven one-off cluster scripts (`resubmit_limix2_*`, `resubmit_tabpfn_wide_b200`, `submit_autogluon_1h_*`,
  `submit_compare_model_speed`), `cluster/run_system_k8s.yaml` and `scripts/compare_model_speed.py`.
- The bagged TabPFN-thinking runner: `scripts/run_tabpfn_thinking.py` and `raman_bench.models.api`. The system
  (`TABPFN-V3.5-THINKING`, one fit per outer fold) is the only thinking variant.
- Unused code: `raman_bench.evaluation` (`compute_metrics_from_predictions`, the v0.1 pipeline's scorer),
  `raman_bench.dataset_categorization`, `run_file_logger`, `metrics.utils.compare_metrics`, the private
  `_build_leaderboard_from_metrics`, and the config-gated filter wrappers in `raman_bench.filters`
  (`get_trivial_keys`, `get_unlearnable_keys`, their `*_from_dir` variants and the two config dataclasses;
  `compute_*_keys` and `filter_trivial_keys` stay).

### Fixed

- TabPack failed on every grouped task with `KeyError: '_group_id'`. The preprocessing mixin dropped the group column from
  `X`, but the feature metadata still listed it, and TabPack builds its categorical list from the metadata. The mixin now
  removes the column from the metadata too.

## [1.6.0] — 2026-11-20

The preprocessing as scikit-learn transformers, the 26 named recipes of the preprocessing study, spectral-axis
pooling (`avgpool`, `decimate`), and GCU seeded everywhere. 1.5.1 was not published on PyPI; its changes ship
with this release.

### Changed

- GCU is seeded everywhere: the mixin passes `prep_gcu_random_state` (new, default 0, not tuned) to `gcu_fit`
  (before, it relied on `gcu_fit`'s default 0, which could not be changed), the `GCU` transformer takes
  `random_state` (default 0), and `RamanPFNModel` defaults to `random_state=0` instead of `None` (TabPFN's own
  default; `None` left GCU and both TabPFN backbones unseeded when the model is used outside the benchmark,
  where the AutoGluon bridge sets each bag child's seed). Benchmark results are unchanged.
- `PyWavelets` moves from the `autogluon` extra to the core dependencies, so every named recipe (`wavelet_bc_snv`
  among them) runs with the core install.
- `raman_bench.preprocessing.mixin` imports AutoGluon and TabArena only where they are used (HPO search space,
  AutoGluon's auxiliary params, the group column), so the preprocessing runs with the core install. The
  `search_params` of `_PREP_STEP_DEFINITIONS` are now functions of `autogluon.common.space`.
- The `raman-data` requirement rises from `>=1.6.6` to `>=1.9.0`, the first release with `soft_tissue_sarcoma`, `slopp`,
  `slopp_e`, `vcl_pvcl_water` and `citric_acid_citrates`. Benchmark v1 does not use these keys.
- The `tabarena` pin moves from `0642914d` (2026-11-08) to `bfa8c50c` (2026-11-13). The 13 commits in between
  change LightPFN (1.5: regression, a categorical adapter, faster GPU inference), the LimiX-2 inference
  configuration for LimiX-2-1016, and Seldon (regression); no new model is added. The extras in
  `requirements-tabarena-git.txt` all still exist at the new commit. Results already in `results/v1` were
  produced with the old pin; rerunning LightPFN or LimiX-2 may give different numbers.
- `cluster/submit_autogluon_baseline.py` creates its Job with `kq submit` instead of `kubectl apply`, and takes
  `RB_KQ_AFTER` like `submit_job.py`.

### Added

- `scripts/plot_tradeoff_100k.py`: Elo vs. median time per 100K spectra (train + predict, and inference only), log
  x-axis, with only the models given in `--highlight` coloured. Reads a `leaderboard_*.csv` from `plot_results.py`.
- Named preprocessing recipes (`raman_bench.preprocessing.recipes`, also importable from
  `raman_bench.preprocessing`): the 26 recipes of RamanBench's preprocessing study (`none`, `snv`, `msc`, `emsc`,
  `bc_sg_snv`, `airpls_snv`, `sg_d1_snv`, `bc_snv_avgpool`, `gcu_lvse`, `prep_ensemble`, ...). `recipe(name)` gives
  a `RamanPreprocessor`, `recipe_hyperparameters(name)` the `prep_*` hyperparameters of a benchmark model,
  `recipe_steps`/`recipe_description` the steps in the order they run (`STEP_ORDER`, checked against the code by
  chaining the one-step transformers).
- scikit-learn transformers for the preprocessing (`raman_bench.preprocessing.transformers`, also importable
  from `raman_bench.preprocessing`): `RamanPreprocessor` applies a recipe given in the recipe-config schema
  with the mixin's own fit/transform code, and one transformer per step (`SNV`, `MSC`, `EMSC`, `AsLSBaseline`,
  `AirPLSBaseline`, `ArPLSBaseline`, `RubberbandBaseline`, `SavitzkyGolaySmoothing`, `WaveletDenoising`,
  `SavitzkyGolayDerivative`, `CosmicRayRemoval`, `VectorNormalization`, `AveragePooling`, `Decimation`, `Crop`,
  `PhysicalCrop`, `GCU`, `LVSE`). A test fits real `Prep_PLS` and `Prep_RF` models for 16 recipe forms and checks
  that the transformer's parameters and output equal theirs.
- Preprocessing steps `avgpool` and `decimate` (spectral-axis pooling; opt-in, after vector normalization and
  before scaling and GCU/LVSE).
- `max_train_samples` for `folds.task_folds` and `folds.export_folds` (as `fold_assignment` already had): `None`
  gives the folds of all rows, for studies that ran the protocol's tasks without its row sample.
- **TabOmics** (`TABOMICS`): a tabular foundation model for wide omics tables (Bote-Curiel, GPL-3.0-or-later),
  classification only, up to 10 classes natively and output-coded above that, as TabPFN-Wide is. Install with
  `pip install -r requirements-tabomics-git.txt`; the weights (`lbotecur/tabomics-v2.5`) download from Hugging Face.
  On the leaderboard (`configs/v1/scope_default.json`) with the 21 classification tasks, as classification only (Elo 1174
  on the all-tasks scale, Random Forest = 1000).
- **Chakra-Tab through YHat Labs' library** (`CHAKRA_TAB_SDK=1`, `raman_bench.systems._chakra_tab_sdk`): the library sends
  tables past the API's direct size as an async job and waits for it, which the plain `requests` client cannot, and
  spectra have hundreds of columns. Tables above 8 MB as parquet are sent in the request body (`_refs={}`), since the
  library's upload reference made `/v1/table/predict` answer 422 for them. `yhatlabs` is not a dependency; install it
  to use this path.
- `RB_KQ_AFTER` for the Kubernetes submission (`cluster/submit_job.py`): `kq submit --after` for the Jobs it creates,
  so a long list of models can run as a few chains of pods. `kq` itself only limits the Jobs waiting for a node.

## [1.5.1] — 2026-11-14

### Added

- **v1 reference results of the seven 1.5.0 models**: TabH2O, Seldon, Seldon-Mini, TabAbax, MLP-A, TabM-A and
  TabSTAR-v1.1 are in the bundled reference (`data/precomputed/v1/`, 72 models with TabOmics), so `compare()` and `leaderboard()` rank
  against them. Seldon and Seldon-Mini have all 63 classification folds, TabAbax, TabSTAR-v1.1, MLP-A, TabM-A and TabH2O
  all 405 (see Fixed and Changed). The reference covers all 135 tasks and is built from the aggregate of 2026-11-13: the six
  subject-grouped tasks (`alzheimer`, `parkinson`, `covid19_salvia`, `comfile_stroke`, `serum_alzheimer_disease`,
  `serum_prostate_cancer`) were rerun for every model on their group-aware folds, and Chakra-Tab full's six folds that had
  failed with HTTP 422 were rerun (#201).

### Changed

- **`evaluate_estimator` hands group ids to estimators that take them.** On tasks with a group column, an estimator
  whose `fit` / `predict` / `predict_proba` has a `groups` argument now receives the group ids
  (`models/sklearn_estimator.py`); other estimators are called as before. The hosted TabPFN thinking runner
  (`scripts/run_tabpfn_thinking.py`) sends them to the API (`use_groups=True`), so its results are a grouped
  variant that the other v1 models do not have.
- **Models with a feature cap bin wider spectra instead of skipping them.** TabSTAR-v1.1 takes at most 4,000
  features; the 18 targets above that (54 folds) were skipped. Their spectra are now averaged in runs of
  neighbouring columns down to 4,000 (`raman_bench.preprocessing.raman_preprocessing.bin_columns`, applied
  after the preprocessing recipe in `RamanPreprocessingMixin._bin_to_feature_cap`). The binning depends only on
  the column count, so training and test rows are treated alike and no label is used. Targets at or below
  the cap are untouched. `wrapped_models.MAX_FEATURES_MODELS` and the skip in `run_experiment.py` are gone:
  the cap is the class attribute `_max_input_features`. The TabPFN thinking runner uses the same helper.

### Fixed

- **TabAbax** (15 classification folds: `cancer_cell_cooh`, `cancer_cell_nh2`, `rruff_mineral_raw`, `mlrod`,
  `bacteria_identification`) failed with a device mismatch in upstream's `_predict_hierarchical`; fixed upstream in
  tababax-research/TabAbax#1 and verified on these folds with the patched code. The other upstream releases are unchanged.
- Seldon's `mlrod`, `bacteria_identification` and `cancer_cell_cooh` folds, which hit time limits on A100/H100 nodes in
  1.5.0, ran on a B200 node and are complete.

## [1.5.0] — 2026-11-10

### Added

- **Seven models from upstream TabArena**, with v1 results: TabH2O (`TABH2O`, non-commercial
  weights), Seldon (`SELDON`) and Seldon-Mini (`SELDON-MINI`), TabAbax (`TABABAX`), MLP-A
  (`MLP-A`), TabM-A (`TABM-A`), and TabSTAR-v1.1 (`TABSTAR_V1P1`, replaces `TABSTAR`, see Changed).
  Seldon and Seldon-Mini are classification-only; the others cover binary, multiclass and
  regression. Gaps in the v1 results, all documented limits and not silent failures:
  - TabSTAR-v1.1 skips the 18 targets with more than 4,000 features (351 of 405 folds).
  - TabAbax fails on 15 classification folds from a device mismatch in upstream's
    `_predict_hierarchical` (390 of 405).
  - Seldon and Seldon-Mini have all 63 classification folds. Seldon first timed out on `mlrod`,
    `bacteria_identification` and fold 2 of `cancer_cell_cooh` on A100 and H100 nodes (time limits of 10800 s,
    600 s and 3600 s); on a B200 node every fold took about 5 minutes, so the rerun completed them all.
  - MLP-A, TabM-A and TabH2O have all 405 folds.
- TabSTAR-v1.1, TabH2O, MLP-A, TabM-A and Seldon need images other than the main one (transformers 4,
  Python 3.12, neuralk-oss 0.2.3); the BHT profile pins them by digest through `image_overrides`.
- Plot metadata for the new models, and `--highlight` in `plot_results.py` to colour only a given list of models.
- **`scripts/run_tabpfn_thinking.py`** runs the hosted TabPFN thinking model on every v1 task through
  `evaluate_estimator` (effort is a required argument, groups are off). The API wrapper keeps to the
  API's limit of 10 thinking fits per minute, retries its "Retry in N s" refusals up to 3 times, and
  takes `--max-columns` for the spectral binning width (default 20000, the server ceiling). The daily
  and monthly token limits are not retried: rerun the script, finished folds are skipped.
- **Group-aware inner bagging folds** (`build_task(inner_group_folds=True)`, `run_experiment.py
  --inner-group-folds`): on grouped tasks, the inner folds that bagging builds inside each training
  split keep each group on one side, so inner validation scores are no longer inflated by replicate
  spectra. On by default (see Changed below). Every model drops the group column itself
  (`RamanPreprocessingMixin._preprocess`).
- `data-foundry` in the `benchmark` extra: TabArena's grouped splitter imports it.

### Changed

- **TabArena is pinned to upstream `autogluon/tabarena` main** (`0642914d`) instead of a personal fork;
  everything the fork carried has merged upstream. `TABSTAR` (tabstar 1.1.15) is replaced by
  `TABSTAR_V1P1` (tabstar 1.2.0), with the 4,000-feature cap carried over. `perpetual>=2.2.0` (2.1.0 has the
  host-RAM OOM of perpetual#91).
- Kubernetes submissions create their Jobs with `kq submit` instead of `kubectl apply`.
- **Group-aware inner bagging folds are on by default for benchmark v1** (issue #162). On grouped
  tasks, the inner folds that bagging builds inside each training split keep each group on one side.
  `build_task`, `bag_experiment_kwargs` and `run_experiment.py` default to it. `--no-inner-group-folds`
  gives the old plain folds. **This changes the v1 results of every grouped task.** Results computed
  before this change are not comparable with results computed after it, and the bundled v1 reference
  (`data/precomputed/v1/`) still holds the old numbers until those tasks are rerun.

### Fixed

- The `prep_*` hyperparameters are also hidden from the wrapped model at predict time (before: only at
  fit time), which broke models that validate their parameters at predict (Seldon).
- **Torch models are reproducible** (issue #171): the Raman deep models (DeepCNN, ReZeroNet, CoAtNet,
  FCResNeXt, RamanFormer, RamanNet, RamanTransformer, SANet) and RamanPFN drew weight init, shuffling
  and augmentation from unseeded numpy and torch generators. Each fit now seeds them from its
  AutoGluon child seed, and RamanPFN takes that seed as its `random_state`. Two fits of the same cell
  now give identical predictions (before: differences up to 0.2 in the probabilities of one cell).
  **This changes the numbers of these models.** Existing v1 results of these models stay as they are
  until they are refitted. Non-torch models that draw from numpy's global generator also become
  deterministic; their numbers can change too.

## [1.4.1] — 2026-11-06

### Added

- **`mirror_revision`** for `RamanBenchmark`, `configure_benchmark` and `load_dataframe`: the
  branch, tag or commit hash of the HF mirror, passed to every mirror download. The default,
  `main`, keeps the current behaviour. A commit hash makes a run reproducible, and with that
  commit's files already in the Hugging Face cache at `<cache_dir>/datasets_mirror` it loads
  without contacting the Hub.
- **`fallback_to_source`** for the same three: `False` raises the mirror's error instead of
  falling back to the original source. It also raises when `metadata.json` cannot be read
  (instead of using the parquet column names as targets) and in `get_target_names` (instead
  of returning `[]`). The default, `True`, keeps the current behaviour.
- **Batch runner** (`scripts/run_experiment_batch.py`): runs a JSON Lines jobspec of
  `run_experiment.py` jobs in one process, so imports, CUDA start-up, dataset loading and model
  checkpoints are paid once per process instead of once per fit. Results go where
  `run_experiment.py` writes them. Several runners can share one GPU and one jobspec
  (`--claim-dir`, `--worker-index`/`--n-workers`); `--exclusive-models` runs memory-hungry
  models alone on the GPU. Per-stage timings per job with `--timings-out`. Exit code 2 means
  some jobs failed and the rest ran.
- **Per-spectrum preprocessing cache** (`raman_bench.preprocessing.spectrum_cache`): the
  row-wise recipe steps (crop, cosmic-ray removal, Savitzky-Golay, wavelet, AsLS/airPLS/arPLS,
  rubberband) are computed once per spectrum and parameter set, in memory. Off unless the
  runner switches it on.
- **`--prep-workers`** (`raman_bench.preprocessing.parallel`): runs the row-wise steps in a
  process pool. Results equal the serial ones, except Savitzky-Golay, which can differ in the
  last bits.

- **Branch model for benchmark v2** (RELEASING.md, "Branches"): `main` stays benchmark v1 and
  gets new models; the long-lived `v2` branch gets new datasets. `main` is merged into `v2`,
  never the other way.
- Cluster submissions pass a scope's `min_groups_per_class` (default 0) to every pod, via the
  SLURM, k8s per-model and k8s by-dataset paths.

- **Benchmark v2 dataset candidates** (`configs/v2/`): the 40 raman_data keys added after
  1.6.6, with the targets that are not run and why (too few spectra per class, duplicates,
  glaucoma targets outside the severity measures). v1 is unchanged.
- **`--min-groups-per-class`** for `run_experiment.py` and `build_target_list.py`: drops classes
  with fewer distinct groups than this. Off (0) by default, so v1 is unchanged; v2 uses 3,
  since grouped 3-fold CV otherwise can test a class that no training fold contains.
- `build_target_list.py` marks classification targets that keep fewer than 2 classes after
  the class filters as excluded (`too_few_classes`), with a warning. Before, they were listed
  as runnable and every job then skipped without a result.

- **Version comparison figures** (`scripts/version_comparison/`): two benchmark versions compared
  on their own metrics (who wins per category and family, winner flows, Elo rank changes), plus
  looks at the newer version (progress by release date, headroom, ties, cost, regret, licences).
  Model families keep one colour across all figures. First used for v0.1 vs. v1.

### Changed

- **`scripts/aggregate_results.py` and `scripts/compute_fold_metrics.py` read the result files with threads**
  (`--workers`, default 16), and `aggregate_results.py --scan-cache-dir DIR` keeps each model's loaded results
  in one pickle, keyed by the paths, sizes and modification times of its result files, so a later run re-reads
  only the models that changed. The tables are identical to those of a run without either. On the 88k results of
  the 2026-11-13 aggregation, reading took 35 min cold and 12 min from the cache; the fold check and TabArena's
  aggregation (about 60 min) are unchanged.
- The fallback from a failed mirror load to the original source logs a warning, not a debug
  message.
- **raman-data ≥ 1.6.6**, which adds the glioma datasets `glioma_methylation` and `glioma_idh`
  (Lita et al. 2024; 257,904 tumour spectra from 46 patients). They are on the HF mirror for
  test runs but not in `configs/v1/target_list.json`, so the leaderboard is unchanged.
- **Dataset inclusion criteria** (`CONTRIBUTING.md`): non-commercial licences are accepted, and
  data without a licence of its own takes its paper's, as already done for `marine_pathogens`
  and `mlrod`.

### Fixed

- **`import raman_bench` no longer loads a `.env` file** (#165). It searched upward from the
  package's install location, so it could load an unrelated `.env` into the caller's process.
  The `raman-bench` CLI, the run scripts and the tests now call `raman_bench.env.load_env()`,
  which loads the first `.env` found from the working directory upward. Code that imports
  `raman_bench` and needs the tokens calls it, or loads its own `.env`.
- **Interactive figures switch between the desktop and phone layout when the window is
  resized**, not only on load. Each switch also resizes the embedding iframe.
- **Model progress over time (Figure 1b, `elo_vs_release_date`) colours one record per release
  date.** Variants released the same day (Kumo-Tabular S/M/L) were each counted as a new state
  of the art; now only the best of them is.

## [1.4.0] — 2026-10-14

A leaderboard release: six new models on the v1 leaderboard and in the bundled
reference results. The benchmark protocol is unchanged, so earlier scores stay comparable.

### Added

- **Six new models on the leaderboard** (`configs/v1/scope_default.json` and the bundled
  reference results, now 64 models and 24,317 rows):
  - **Chakra-Tab** (`CHAKRA-TAB`, `CHAKRA-TAB-FULL`), YHat Labs' closed-source tabular
    model, run through its hosted API as a system. The full preset is #3 over all tasks
    (Elo 1512), the medium preset #4 (1507).
  - **TabFM+** (`TABFM-PLUS`), the first system on the leaderboard: TabFM through its
    ensemble interface, #8 (Elo 1487).
  - **HIVE-COTE 2** (`HIVECOTEV2`), classification only, with a 21,600 s budget (see
    the README's "Departures from the protocol"). Second-best model outside the tabular
    foundation models, behind RamanPFN. No result on `mlrod`, which is imputed.
  - **LightPFN** (`LIGHTPFN`), classification only.
  - **PrismBoost** (`PRISMBOOST`).
- **LightPFN and PrismBoost** (`LIGHTPFN`, `PRISMBOOST`), TabArena's two newest models
  ([#655](https://github.com/autogluon/tabarena/pull/655),
  [#629](https://github.com/autogluon/tabarena/pull/629)). LightPFN is a 4.6M-parameter
  in-context classifier (GPU, also runs on CPU; classification only); label sets wider than
  its 10-class head are output-coded ([#659](https://github.com/autogluon/tabarena/pull/659)).
  PrismBoost is gradient boosting with SEFR oblique splits (CPU).
- **TabFM+ on datasets with more than ten classes**, output-coded like TabFM
  ([#657](https://github.com/autogluon/tabarena/pull/657)).
- **Single-panel Elo vs. time figures**: `elo_vs_time_all`, `elo_vs_time_classification`
  and `elo_vs_time_regression`, next to the two-panel `elo_vs_time`
  (`static.plot_tradeoff_per_group`). The same four figures as `elo_vs_time_new*` colour only
  the Pareto-optimal models, the best model per category and the new models
  (`models.NEW_MODELS`: TabDPT-1.3, LightPFN, PrismBoost, TabFM+, Chakra-Tab and HIVE-COTE 2).

### Changed

- **Figures mark closed-source API models with ‡** (Chakra-Tab), with a footnote that the
  model and its code are not public (`raman_bench.plotting.models.CLOSED_API`). The † note
  on RamanPFN is shorter.
- **TabArena pin** moves to `66198aba` (`mario-koddenbrock/tabarena`, branch
  `ramanbench/lightpfn-prismboost`): `9d771c3` plus LightPFN, PrismBoost and the many-class
  support for LightPFN and TabFM+, cherry-picked from upstream. The code behind every other
  model, Kumo-Tabular included, is unchanged.

### Known issues

- **PrismBoost models above 2 GiB** (wide spectra with oblique splits) can't be loaded
  again with `prismboost` 0.5.0: its model length is stored as int32. The fix
  ([PrismBoost#4](https://github.com/PrismBoost/PrismBoost/pull/4)) isn't released yet;
  the v1 PrismBoost results used a build with it.

### Fixed

- **Chakra-Tab requests on mlrod** timed out after TabArena's fixed 7,200 s while the fit
  budget there is 10,800 s, so a long fit would have been cut off and retried. The request
  timeout is now the fit budget plus an hour (at least 7,200 s).

## [1.3.0] — 2026-10-13

### Added

- **Systems: self-contained methods on the v1 protocol** (`raman_bench.systems`,
  `scripts/run_system.py`, `cluster/run_system_k8s.yaml`). A system does its own validation
  and ensembling, so it is fit once per outer fold through TabArena's
  `ExternalSystemExperiment` instead of AutoGluon's bagging, on the same tasks, folds, row
  sample and time budgets as every v1 result. Its results store their test predictions like
  the other models', so the fold check and the per-fold metrics cover them. First entry:
  **Chakra-Tab** (`CHAKRA-TAB`, `CHAKRA-TAB-FULL`), YHat Labs' hosted, closed-source tabular
  API; the client is copied from TabArena's
  [#654](https://github.com/autogluon/tabarena/pull/654) until our TabArena pin includes it.
  Running it sends each fold's training and test data to the provider's API and needs its key
  (`CHAKRA_TAB_KEY`).
  Second entry: **TabFM+** (`TABFM-PLUS`), TabArena's own system running TabFM through its
  heavier `ensemble` interface (GPU; `run_system.py --num-gpus`).

### Fixed

- **Stateful preprocessing (`StandardScaler`, MSC, EMSC, GCU, LVSE,
  `crop_physical`) could crash or silently misalign on a constant feature
  column.** AutoGluon's `drop_unique=True` auxiliary-param default drops
  columns that are constant within a bagged fold child's own (small)
  training partition, after `RamanPreprocessingMixin` has already fit a
  stateful step on the wider, pre-drop column set — raising e.g. `ValueError:
  X has 1896 features, but StandardScaler is expecting 1897 features as
  input.` for the scaler/MSC/EMSC/GCU/LVSE case, or a silently shifted/
  mismatched crop window for `crop_physical` (whose wavenumber axis is
  captured from the same pre-drop columns). Most likely on datasets with
  small bag-fold partitions (e.g. `fuel_handheld`), fold-content-dependent
  elsewhere. `RamanPreprocessingMixin._get_default_auxiliary_params` now
  disables `drop_unique` only for model instances with one of these stateful
  steps actually enabled (including inside a `prep_ensemble_blocks` entry);
  models with no prep recipe keep AutoGluon's default behavior unchanged.

## [1.2.1] — 2026-10-13

### Fixed

- **Regression targets with inferred replicate groups failed to build** (about 78 of the
  135 tasks: sugar_mixtures, fuel, bioprocess and the acid-species sets). Since 1.2.0,
  `prepare_task_dataframe` appended the inferred `_group_id` column after the target, so
  every caller that takes the last column as the label (`build_task`, the fold export in
  `raman_bench.folds`) took the group ids as the label, and building the task stopped
  with `KeyError: ['_group_id'] not found in axis`. The column now goes before the target.
  It only ever crashed, so no stored result is affected (#138).

## [1.2.0] — 2026-10-11

### Added

- **Rank by other metrics** (`raman_bench.fold_metrics`). Every result's stored test
  predictions give 20 metrics per fold: accuracy, balanced accuracy, F1 (macro/weighted),
  precision, recall, MCC, Cohen's kappa, ROC AUC, log loss and Brier score for
  classification; RMSE, MAE, median and max absolute error, R², explained variance,
  Pearson/Spearman correlation and RPD for regression. `compare()` and `leaderboard()`
  take `classification_metric=`/`regression_metric=` (CLI: `raman-bench compare
  --classification-metric ...`, `raman-bench metrics` lists them). The bundled reference
  results get one column per metric (`scripts/compute_fold_metrics.py`, then
  `scripts/build_reference_results.py --fold-metrics`).

- **The v1 outer folds as plain spectrum ids** (`raman_bench.folds`, `raman-bench
  folds`). `export_folds()` writes, for every protocol task, which outer fold's test
  set each used spectrum lies in, keyed by its row in the dataset, so the protocol can
  be run in another framework without TabArena or AutoGluon. `train_test_ids()` gives
  one fold's training and test ids. The row cleaning before the split moved from
  `build_task` into `experiment_utils.prepare_task_dataframe`, which both use; no
  change to `run_experiment.py`'s behaviour.

- **`TABSTAR` back in the sweep with a 3600 s budget** (`configs/v1/scope_*.json`,
  `model_time_limit_overrides`). At 600 s it was always cut off after ~9-10 epochs,
  before its own early stopping, and was excluded on 2026-09-25. 3600 s is
  TabArena's per-config budget. Its three 600 s results are archived and rerun.

- **HIVE-COTE 2 and its components (aeon).** Five classification-only models in
  `models/custom/aeon/`, wrapping [aeon](https://www.aeon-toolkit.org)'s classifiers
  (new dependency `aeon>=1.6,<1.7` in the `models` extra):
  - `HIVECOTEV2`: aeon's `HIVECOTEV2` as one model, under a time contract taken from
    the fit's time limit. The scope files give it 21,600 s instead of the protocol's
    600 s, a deliberate departure: at 600 s HC2 would run heavily truncated.
  - `STC`, `DRCIF`, `ARSENAL`, `TDE`: HC2's four components with HC2's default
    settings, on the normal protocol. A time contract can only shrink them, never
    grow them past those defaults.
  - `scripts/assemble_hivecote.py` builds `HIVECOTEV2-ASSEMBLED` from the four
    components' cached results without fitting anything: each component is weighted
    by its out-of-fold accuracy to the power 4 (HC2's CAWPE weighting).
  - `scripts/run_experiment.py` now also finds a model's generator through its
    `ModelInfo` when one package holds several models.

- **Compare a new model against the v1 leaderboard without rerunning it.** The
  per-fold results of all 55 leaderboard models (plus `DUMMY` and the two AutoGluon
  reference systems) on all 135 tasks now ship with the package as
  `data/precomputed/v1/reference_results.parquet` (2.3 MB), with the protocol they
  were produced with in `protocol.json`: folds, bagging, time budget, row caps,
  tasks, and each model's enabled preprocessing.
  `scripts/build_reference_results.py` rebuilds both after a sweep.
  - `raman_bench.compare`: `load_reference()`, `load_protocol()`, `leaderboard()`, and
    `compare(results)`. `compare` scores your results together with the leaderboard
    models using the leaderboard's own scoring (Elo with Random Forest = 1000, win rate,
    imputation for missing tasks), and optionally writes the leaderboard CSVs and every
    figure with your model in it. `tasks="own"` scores every model on only the tasks you
    ran.
  - `raman_bench.evaluate.evaluate_estimator(name, classifier=..., regressor=...)` runs
    any scikit-learn estimator through the same bagged TabArena experiment as the
    leaderboard models, caching one `results.pkl` per fold. RamanBench preprocessing
    steps can be switched on with `hyperparameters={"prep_snv_enabled": True, ...}`.
    `protocol_commands(key)` gives the `scripts/run_experiment.py` calls for a
    registered model.
  - CLI: `raman-bench compare <results>` and `raman-bench protocol <MODEL>`.
  - Leaderboards (from `compare`, `leaderboard()`, and `scripts/plot_results.py`) get a
    `preprocessing` column: the RamanBench preprocessing steps each model was fit with
    (`none` for most; PLS: baseline correction, denoising, SNV).
  - Notebooks 01-03 rewritten for v1 (they used the v0.1 `Leaderboard`).
- **`raman_bench.aggregation`**: `scan_cached_results`, `build_task_metadata`, and
  `aggregate` moved from `scripts/aggregate_results.py` into the package (the script
  imports them), plus `enabled_preprocessing`/`preprocessing_by_model`.
- **Shared runner helpers in `raman_bench.experiment_utils`**: `load_dataframe`,
  `bag_experiment_kwargs`, and `run_cached`. Both `scripts/run_experiment.py` and
  `evaluate_estimator` use them, so the dataset loading, experiment settings, and
  result caching are one implementation. No behaviour change for `run_experiment.py`.
- **Phone layouts for the interactive figures.** Below 700 px each figure page
  switches layout: side-by-side panels stack, legends move below, margins shrink,
  and figures that list every model by name (Elo ranking, win rates, efficiency,
  CD diagrams) keep a readable width and scroll sideways. The page then resizes
  its embedding iframe. Desktop rendering is unchanged.
- **Critical difference diagrams** for classification and regression, as the last
  leaderboard figure (static and interactive). Mean rank per target with Friedman
  test and Nemenyi post-hoc via `autorank`, as in TabArena's
  `plot_critical_diagrams`; bars join models that are not significantly different.
  `autorank` joins the `plots` extra.
- **Leaderboard figures for v1 results** (`raman_bench.plotting`,
  `scripts/plot_results.py`, new `plots` extra). Replaces the figure pipeline
  that lived in the private paper repo and only read v0.1 prediction CSVs.
  Reads `hpo_results.csv` from `scripts/aggregate_results.py` and scores it with
  TabArena's own evaluator (`bencheval`): Elo with bootstrap CIs calibrated to
  Random Forest = 1000, win rate, improvability, the pairwise win-rate matrix,
  plus the TabRepo normalized score. Missing runs are imputed with Random Forest
  and flagged, as in TabArena; models over 50% imputed are left out. A model
  that never ran a task type (e.g. Nori on classification) is never imputed on
  it: the all-tasks ranking lists it as "(reg. only)"/"(clf. only)", with its
  Elo fit jointly from comparisons on the tasks it ran (same Random Forest =
  1000 scale) and its other columns from its own task type's leaderboard. Only non-excluded targets and the scope's
  `n_repeats` x `n_splits` folds are scored. Figures: Elo ranking (all tasks,
  and classification/regression panels), normalized score / improvability /
  Elo vs. time per 1K spectra with the Pareto front, Elo vs. release date,
  pairwise win rates, efficiency overview, plus three dataset figures
  (`raman_bench.plotting.overview`): samples vs. features against TabArena,
  TALENT, UCR and UEA next to model progress over time, example spectra per
  domain, and the benchmark composition donuts. RamanPFN is marked † as known
  contamination: it was developed and evaluated on the RamanBench v0.1
  datasets (arXiv:2608.02157); figures with a marked model carry the
  explanation as a footnote, and the leaderboard CSVs a `contamination` column. Each is written as PNG and PDF plus an interactive
  Plotly HTML twin. In the scatter figures a focus mode draws
  the top-k models per category (plus, in the "vs. time" plots, every
  Pareto-optimal model) in colour and greys out the rest (`--focus-top-k`,
  default 2); the HTML pages toggle between both views. The Elo ranking and the
  efficiency overview always colour every model. The pairwise win-rate matrix
  shows the top-k models per category plus the Pareto-optimal and near-Pareto
  models (within 0.1 normalized score
  of the front, normalized score vs. time, classification or regression), with
  that rule in its caption; `pairwise_win_rates_all` has every model. AutoGluon (extreme, 5 min / 1 h) is scored in the same
  tournament but drawn as a labelled reference line in the Elo ranking and the
  "vs. time" plots. The `DUMMY` baseline is left out (`--exclude-models`).

### Removed

- **Weights & Biases tracking removed.** RamanBench no longer logs to W&B, and the
  RamanBench projects on wandb.ai (`raman-bench*`, 88 projects) were deleted.
  Results always lived in the `results.pkl` caches, and the leaderboard is built from
  those, so nothing depends on W&B. Removed:
  - the per-task logging in `scripts/run_experiment.py` and
    `scripts/run_autogluon_baseline.py`;
  - the `WANDB_*` pod environment in `cluster/submit_job.py`, and `wandb_secret` /
    `wandb_project` / `wandb_entity` in the k8s profile. Older profiles may still carry
    these keys; they are ignored;
  - the `tracking` extra, and the Dockerfiles' installs of it;
  - `scripts/backfill_wandb.py` and `scripts/setup_wandb_views.py`;
  - `scripts/write_gpu_hardware_files.py`, `cluster/submit_gpu_hardware_recovery.py`,
    `scripts/backfill_cpu_legacy_gpu_json.py` and `cluster/submit_backfill_cpu_legacy.py`.
    These were one-off scripts that rebuilt older results' `gpu.json` files from W&B runs.
    New results get their `gpu.json` from `write_hardware_info`, and the files already on
    disk stay as they are.
- **`TABICL` removed from the scope** (`configs/v1/scope_default.json`,
  `scope_core.json`) as a duplicate of `TABICLV2`. AutoGluon's own
  `TabICLModel` (the `TABICL` key) defaults to the same TabICLv2 checkpoints
  since AutoGluon 1.6, so the leaderboard showed one model twice (Elo 1329 vs.
  1328 over all 135 tasks). `TABICLV2` (TabArena's wrapper) is kept: it runs
  without `TABICL`'s 5000-row cap, and older `TABICL` results may come from
  TabICL v1, AutoGluon's earlier default. Existing `TABICL` results stay on disk.
- **`TABSTAR` excluded from the routine sweep** (`configs/v1/scope_default.json`,
  down to 42 models) — confirmed too slow for the 600s/3-bag-fold budget: it
  trains up to 10,000 epochs at ~58s/epoch, so every fit runs until the time
  budget cuts it off after ~9-10 epochs, never converging. Also hits a real
  `torch.OutOfMemoryError` mid-backward-pass on several datasets (a
  text-embedding-based model whose memory scales with dataset vocabulary/
  feature complexity, not just row count). Existing results stay as
  historical data, same convention as `TABPFN-WIDE`'s earlier removal.

### Changed

- **Versions follow the benchmark.** The major version is now the benchmark version, so
  this release, still benchmark v1, is 1.2.0 and follows 2.0.1. 2.0.1 is yanked on PyPI
  (`pip install raman-bench` gives 1.2.0; an exact `==2.0.1` pin still installs it). 2.0.x
  had the same benchmark and API as this line; 1.2.0 contains everything in 2.0.1.
  Benchmark v2 will start at 2.1.0.

- **`raman_bench.plotting` no longer forces matplotlib's Agg backend** when
  `MPLBACKEND` is set (Jupyter sets it), so `plt.show()` works in notebooks that
  import it. Scripts still render headless.
- `load_results` accepts an `hpo_results` DataFrame as well as a path;
  `generate_from_results` draws the figures from tidy results directly.
- `pyarrow` is now a declared dependency (it already came in through `raman-data`).
- **`Dockerfile.limix2` renamed to `Dockerfile.py312`** — named after the
  Python version it provides, not the one model that currently needs it, so
  the next model requiring Python >=3.12 can potentially reuse this same
  image (if its dependencies don't conflict with what's already installed)
  instead of getting its own dedicated Dockerfile. Same naming axis this repo
  already uses for `Dockerfile.v100` (GPU architecture, not model name). Pure
  rename — the package-install section is still LIMIX2-specific (only one
  real consumer so far); `cluster/submit_job.py`'s `resolve_k8s_image`,
  `cluster/profiles/k8s_example.yaml`, and every LIMIX2 reference updated to
  match. Image retagged `:py312` (previously `:limix2`).

- **Tiny datasets (<50 rows) now use `num_bag_folds=3` instead of the
  configured value** (`run_experiment.py`'s `run_one`) — reverses the
  2026-09-25 "no small-dataset bag-fold scaling" decision for genuinely tiny
  datasets, per explicit instruction. Confirmed concretely for
  `diabetes_skin_vein`/`diabetes_skin_ear_lobe` (20 rows, 9/11 class split):
  `num_bag_folds=8` on their ~13-14-row training partition gave each of
  AutoGluon's 8 internal bag-folds only ~1.6-1.75 held-out rows on average,
  so individual bag-folds routinely held out a single, trivially-one-class
  sample, crashing AutoGluon's ROC AUC computation — a structural mismatch
  between a fixed `num_bag_folds` and a tiny train partition, not a
  class-imbalance problem (9/11 is nearly balanced). Verified end-to-end with
  a real local fit (`PLS` on `diabetes_skin_vein`): previously raised
  `ValueError: Only one class present in y_true`, now completes cleanly.
  Inconsistency with already-cached 8-fold results for these same tiny
  datasets is accepted, not reconciled (explicit instruction) — the existing
  cache-key comment a few lines below already means a changed
  `num_bag_folds` only applies to genuinely new, not-yet-cached work anyway.
  AutoGluon-extreme (`run_autogluon_baseline.py`) bags through its own
  `presets="extreme"` path rather than this `ValidationProtocol`, and hit the
  same failure there ("No models were trained successfully" on both datasets,
  5m and 1h budgets), so it gets the same rule: `num_bag_folds=3` is passed to
  its fit below 50 rows. Both datasets' AutoGluon-extreme results were
  recomputed with it and now complete.

- **`TABPFN-WIDE` no longer fails fast on wide many-class datasets**
  (`tabpfn_wide/model.py`) — it already wrapped with `ManyClassClassifier`
  (ECOC) above `many_class_threshold` classes, but a separate guard
  pre-emptively raised instead of attempting ECOC when the feature count also
  exceeded 2000 (`_ECOC_MAX_FEATURES`, now removed), after a real OOM was once
  observed combining ECOC with wide Raman spectra at a 256G container limit.
  Brought in line with `CausiloModel`'s simpler, unconditional approach (no
  width guard at all) per explicit instruction. Confirmed with a real fit at
  2001 features / 12 classes (`tests/models/test_tabpfn_wide.py::
  test_many_class_uses_ecoc_when_wide`) — no OOM. Revisit with a real width
  cap if that OOM recurs in practice (e.g. on the cluster's shared 256G tier,
  as opposed to this test's small synthetic array).

- **Per-model budgets and row caps for the remaining missing results**
  (`configs/v1/scope_default.json`) — each entry fixes an observed failure
  (TimeLimitExceeded or CUDA OOM) and is documented in the config's
  `_comment_*` fields:
  - Time limits: `PERPETUAL_BOOSTER` (5400s, 7 datasets); `LIMIX` (no cap);
    `TABFM`/`REALTABPFN-V2.6`/`REALTABPFN-V2` (7200s on their >10-class
    datasets, for the many-class coding cost); `RAMANTRANSFORMER` (5400s,
    4 datasets); `ORIONMSP` (5400s on mlrod/wheat_lines).
  - Row caps: `LIMIX` (5000; 2000 on mlrod), `ORIONMSP` (2000 on
    mlrod/wheat_lines).

### Added

- **`REALTABPFN-V2.6` added to the routine sweep** (`Prep_REALTABPFN_V26`,
  `wrapped_models.py`) — the wrapper class and registry entries already
  existed from an earlier onboarding pass but never actually resolved: the
  optional-import guard looked for `autogluon.tabular.models.RealTabPFNv26Model`,
  which never existed under that name (a bad assumption carried over from
  V2/V2.5's `RealTabPFNvNModel` naming convention). Checked directly against
  the installed `autogluon.tabular` wheel: the real class is `TabPFNv26Model`
  (no "Real" prefix), and its own `ag_key`/`ag_name` (`"TABPFN-2.6"`) also
  don't match RamanBench's `"REALTABPFN-V2.6"` naming — unlike V2/V2.5, which
  inherit matching `ag_key`s unchanged, this one needs both explicitly
  overridden, or `infer_model_cls("REALTABPFN-V2.6")` raises "Unknown
  model_cls". Also added the many-class ECOC fit/memory overrides (same as
  V2/V2.5, since `TabPFNv26Model`'s own `max_classes=10` cap matches
  `_TABPFN_OFFICIAL_MAX_CLASSES` exactly) but deliberately did NOT apply the
  `_NO_FOUNDATION_MODEL_FEATURE_CAP` override V2/V2.5 need: `TabPFNv26Model`'s
  own `_default_auxiliary_params_extra` already sets `max_features=None`
  itself (built for up to 22k columns per its docstring), and overriding
  would also reset its calibrated `max_rows=100_000`/`max_classes=10` to
  `None` for no benefit. Added the missing `generate/realtabpfn_v26.py`
  `ConfigGenerator` wiring (rebinding TabArena's own
  `tabpfnv2_5.hpo.gen_tabpfnv26` — yes, bundled under the `tabpfnv2_5`
  subpackage upstream), confirmed end-to-end: registry resolution, generator
  wiring, and a real local fit/predict against the `alzheimer` dataset.

- **`TABPFN-WIDE` re-added to the routine sweep** (`Prep_TABPFN_WIDE`,
  `models/custom/tabpfn_wide/`) — removed 2026-09-18 because every published
  `tabpfnwide` release through 0.3.0 exact-pinned an old `tabpfn`, permanently
  incompatible with the `tabpfn>=9.0.0` floor `TABPFN-V3.5` needs for its
  multitask checkpoint format. `tabpfnwide` 0.4.0 (a new release, not
  available at removal time) now exact-pins `tabpfn==9.0.0` — exactly that
  floor, not a conflict — confirmed via a real pip resolve of the entire
  `models` extras group plus `tabpfnwide==0.4.0` together, and via a real
  install of that stack passing all 10 of `tests/models/test_tabpfn_wide.py`
  plus a clean `raman_bench.models.registry.infer_model_cls("TABPFN-WIDE")`
  resolution. Model code was never deleted, only pulled from
  `pyproject.toml`'s `models` extra and `scope_default.json`'s active
  roster; `pip_extra` bumped to `tabpfnwide>=0.4.0`. Re-added to
  `cluster/gpu_models.json`. Existing historical `TABPFN-WIDE` results from
  before the removal are unaffected — this resumes new runs, it does not
  recompute old ones.

- **`TABPFN-V3.5-FAST` / `TABDPT-V1.3` onboarded** (`Prep_TABPFN_V3_5_FAST`,
  `Prep_TABDPT_V13` — thin rebinds of
  `tabarena.models.tabpfn_3_5.model.TabPFN35FastModel` and
  `tabarena.models.tabdpt.model.TabDPTv13Model` respectively). Both already
  present at the currently-pinned `tabarena` commit
  (`bd22348ac1b895c54728d59edc37454f83c054c4`, PR #625's branch) — no
  dependency-pin change needed.
  - `TABPFN-V3.5-FAST`: the smaller/faster sibling of `TABPFN-V3.5` (Prior
    Labs reports up to 6x faster inference; marked alpha upstream), released
    from the same Hugging Face repo. Subclasses `TabPFN35Model` directly —
    same limits, license and estimator surface as `TABPFN-V3.5`, only the
    checkpoint differs. GPU-only (`default_num_gpus=1`,
    `minimum_num_gpus=1`), added to `cluster/gpu_models.json`.
  - `TABDPT-V1.3`: **not** the same class as the existing `TABDPT` entry.
    `TABDPT` wraps AutoGluon-core's own (already-graduated)
    `TabDPTModel`, which leaves its checkpoint filename unset and simply
    uses whichever `tabdpt` package version is installed — it floats with
    the installed package rather than hardcoding one. `TABDPT-V1.3` instead
    wraps tabarena's own `TabDPTv13Model` (a `TabDPTTurboModel` subclass),
    which hardcodes the `tabdpt1_3.safetensors` checkpoint and needs
    `tabdpt>=1.3.1` (the first release with a separable, shared-weights
    `TabDPTEstimator._load_model` — 1.3 also renamed the network's label
    encoders, `y_encoders` -> `cls_y_encoders`/`reg_y_encoders`, making 1.2
    and 1.3 checkpoints mutually unreadable). Checked before onboarding
    whether this conflicts with the existing `TABDPT` entry: tabarena's own
    `tabdpt` extra (pinned via `requirements-tabarena-git.txt`) already
    requires `tabdpt>=1.3.1`; confirmed live on a running k8s pod that the
    installed `tabdpt` there is already `1.3.1`; and confirmed 2708+ real
    `TabDPT_c1_BAG_L1` `results.pkl` files on the cluster PVC are dated
    2026-09-24/25 (after this tabarena pin took effect), with a
    spot-checked result (`alzheimer__0/0_0`) giving a sane, non-NaN
    `metric_error` (0.0044, roc_auc) — so `TABDPT` already empirically
    works fine against `tabdpt` 1.3.1 and needed no changes. GPU-only
    (`minimum_num_gpus=0.5`, `default_num_gpus=1`, inherited from
    `TabDPTModelBase`), added to `cluster/gpu_models.json`.
  - **Smoke-tested end-to-end on the real k8s cluster** (`alzheimer`, 3-fold
    CV, default config): first attempt against the shared `:v1` image failed
    with `AssertionError: Unknown model_cls` (that image bakes in a pinned
    source checkout — no `git pull` at task start, see
    `cluster/k8s_entrypoint.sh`), so a new, separately-tagged image
    (`ramanbench:v1-onboard-tabpfn35fast-tabdpt13`) was built and pushed and
    the jobs resubmitted via a temporary per-model `image_overrides` entry
    against that tag. Both passed with sane, non-NaN `metric_error`:
    `TABPFN-V3.5-FAST` 0.0231 (fold 2, roc_auc; validation score 0.987),
    `TABDPT-V1.3` 0.0079 (fold 2, roc_auc; validation score 0.995), real
    `results.pkl` written per fold. The shared `:v1` image still needs a real
    rebuild/push with this code before either model can be submitted through
    the normal profile. Neither added to `configs/v1/scope_default.json`'s
    routine sweep yet, pending that image rebuild.
  - Both covered by structure/registration tests only (`tests/models/
    test_tabpfn_3_5_fast.py`, `tests/models/test_tabdpt_v13.py`), matching
    the existing GPU-foundation-model test posture (e.g. `test_tabldm.py`) —
    no local fit/predict test, since no local dev environment here has a
    matching `autogluon`/`tabarena` build (same pre-existing condition
    already noted for `test_tabldm.py`).

- **`KUMO-TABULAR` / `KUMO-TABULAR-MEDIUM` / `KUMO-TABULAR-SMALL` onboarded**
  (`Prep_KUMO_TABULAR{,_MEDIUM,_SMALL}`, thin rebinds of
  `tabarena.models.kumo_tabular.model.{KumoTabularModel,KumoTabularMediumModel,
  KumoTabularSmallModel}`) — NVIDIA's pretrained in-context-learning tabular
  foundation model in its three released checkpoint sizes
  (https://huggingface.co/blog/nvidia/kumo-tabular). **Provisional**: sourced
  from an unmerged upstream PR (`autogluon/tabarena#625`, branch
  `kumo-tabular`, commit `bd22348ac1b895c54728d59edc37454f83c054c4`), not a
  merged-`main` release — `requirements-tabarena-git.txt`'s tabarena pin moved
  to that PR branch (verified the fork's one cherry-picked fix is a strict git
  ancestor of it, so nothing already relied on is lost). Revisit the pin once
  #625 merges. GPU-only (`default_num_gpus=1`, `minimum_num_gpus=1` on all
  three), added to `cluster/gpu_models.json`. Neither caps `max_features`/
  `max_rows`/`max_classes` (checked directly against the installed classes and
  their shared `AbstractTorchModel` base), so no
  `_NO_FOUNDATION_MODEL_FEATURE_CAP` applied and no
  `model_max_train_samples_overrides` entry added preemptively. Own
  third-party pip package (`structured-data-models`, imported as `sdm`,
  git-pinned via TabArena's own PR-local `kumo_tabular` extra), not on PyPI;
  runs in the shared main image (Python 3.11.10, torch~=2.14) — its own
  dependencies (`requires-python>=3.11`, `torch>=2.7`) are compatible, so no
  dedicated container was needed (unlike LIMIX2). Smoke-tested end-to-end on
  the real k8s cluster (`alzheimer`, large checkpoint, 3-fold CV): all 3 folds
  passed cleanly, validation ROC AUC 0.998–0.999, `metric_error` ~0.001,
  real `results.pkl` written each time. Only the large checkpoint
  (`KUMO-TABULAR`) added to `configs/v1/scope_default.json`'s routine sweep
  for now — `-MEDIUM`/`-SMALL` are registered and import cleanly (sharing the
  same fit/predict code path via inheritance) but weren't separately
  smoke-tested on GPU, so left out of the tracked sweep pending that.

- **`TABLDM` onboarded** (`Prep_TABLDM`, thin rebind of
  `tabarena.models.tabldm.model.TabLDMModel`, ag_key `TA-XIAOMI-TABLDM` ->
  `TABLDM`) — a GPU-only tabular foundation model (dual-stream column embedder
  + MoE backbone, `occams/Xiaomi-TabLDM` HF checkpoints). Added to
  `configs/v1/scope_default.json`'s routine sweep and `cluster/gpu_models.json`.
  `tabldm` (git-pinned, not on PyPI) added to `requirements-tabarena-git.txt`'s
  `tabarena[...]` extras bracket, same mechanism as `nori`. Neither caps
  `max_features`/`max_rows`/`max_classes` (checked directly against the
  installed class and its `AbstractTorchModel` base), so no
  `_NO_FOUNDATION_MODEL_FEATURE_CAP` applied and no
  `model_max_train_samples_overrides` entry added preemptively — that list has
  so far only ever been populated reactively, after a real observed cluster
  failure.

- **`LIMIX2`** (`Prep_LIMIX2`, wrapping `tabarena.models.limix_2.model.LimiX2Model`,
  Stable AI's second-generation tabular foundation model) — thin rebind of
  TabArena's own upstream model/search space, same pattern as `LIMIX` (v1).
  Runs in a dedicated container (new `Dockerfile.limix2`, `nvidia/cuda:12.8.1-
  cudnn-runtime-ubuntu24.04` + Python 3.12), not the main image: its inference
  package (`LimiX @ git+github.com/limix-ldm-ai/LimiX`) requires Python >=3.12
  and `torch>=2.9.1`, both incompatible with the main image's Python 3.11.10
  base and shared `torch~=2.14` floor (forced by Causilo). `cluster/submit_job.py`
  gained `resolve_k8s_image()` / a profile-level `image_overrides` dict (same
  shape as `mem_tiers`) so a k8s job can route a specific model to a different
  image; every other model is unaffected, still resolving to `profile["image"]`.
  GPU-tier (`cluster/gpu_models.json`).

- **`model_max_train_samples_overrides` extended to MITRA, TABFM, REALTABPFN-V2,
  REALTABPFN-V2.5, TABICL** (5000 rows each) — all confirmed `TimeLimitExceeded`
  on `wheat_lines`/`mlrod` even at the global 10000-row cap; unlike
  `PERPETUAL_BOOSTER`'s OOM, these are genuinely row-count-driven
  (foundation/transformer models whose per-fit cost scales with training-set
  size). `TABICL`'s `NotEnoughCudaMemoryError` is the same driver from a
  different angle — an in-context transformer whose GPU memory scales with
  training rows held in context.

- **Per-model row-subsampling override** (`configs/v1/scope_default.json`'s
  `model_max_train_samples_overrides`, `cluster/submit_job.py`'s
  `resolve_max_train_samples`) — on top of the existing global, dataset-keyed
  `max_train_samples_overrides`, a model can now get its own cap (flat, across
  every dataset, or dataset-keyed, mirroring `model_time_limit_overrides`'s
  shape). When both apply, the smaller cap wins. Applied to
  `PERPETUAL_BOOSTER` (3000 rows) after a real `OOMKilled` crash on
  `wheat_lines` — already capped to 10000 rows, only 1738 features/44MB, yet
  OOMKilled a 256GB pod within ~27s, pointing to a per-fit memory blowup in
  the `perpetual` library itself rather than anything row-count-driven; this
  is a cheap mitigation attempt, not a confirmed fix.

- **`MITRA` and `TA-MITRA-V2` now handle >10-class datasets**
  (`preprocessing/many_class_mitra.py`) — both checkpoints have a fixed
  10-class head, so bacteria_identification, cancer_cell_cooh/nh2, mlrod and
  rruff_mineral_raw either were skipped or hit an `AssertionError` in Mitra's
  preprocessor. A new eager ECOC wrapper takes the codebook, row weighting and
  decoding from `tabpfn_extensions`' `ManyClassClassifier`, but fine-tunes
  each per-row sub-model once at fit time. The library class re-fits on
  every `predict_proba`, which is free for in-context TabPFN but would mean
  dozens of fine-tunes per bagged Mitra task. Sub-model labels are re-encoded
  to `0..k-1`, since Mitra keeps no `classes_` and maps output column j to
  label j. Smoke-tested on cancer_cell_cooh fold 0 (12 classes): log loss
  0.033 (TA-MITRA-V2, 58 min) and 0.039 (MITRA, 1h50), against 0.043 for
  RealTabPFN-v2.6 and 2.48 for Dummy. Their many-class datasets get 10800s
  (MITRA) and 7200s (TA-MITRA-V2) in `scope_default.json`.

### Fixed

- **Grouped classification folds no longer depend on the scikit-learn version.**
  scikit-learn 1.9 changed how `StratifiedGroupKFold` assigns groups to folds, so the
  two grouped classification tasks (`cspp_serum_metabolites`, `locust_phase_hemolymph`)
  got different folds on different machines. `splitting.stratified_group_kfold` is a
  copy of 1.9's algorithm and is used instead; 1.9's folds are the canonical ones, since
  most v1 results used them. Results computed with the older folds are being rerun.
- `protocol.json` now records the per-model row caps (`model_max_train_samples_overrides`).
- **`cluster/submit_full_benchmark.py` applies the scope's time budgets.** Both backends
  ran every task at the flat `--time-limit`, ignoring `time_limit_overrides` (e.g. mlrod
  10,800 s) and `model_time_limit_overrides` (e.g. LR 800,000 s); each task now gets its
  own budget (`submit_job.resolve_time_limit`). `--time-limit` and `--num-bag-folds`
  default to the scope's values (600 s, 3) instead of 3600 s and 8.
- **`aggregate_results.py` checks every result's folds.** Before aggregating, each
  result's stored test rows are compared with its task's canonical outer fold
  (`raman_bench.folds.check_result_folds`; a fold on a per-model row sample counts as
  matching). Mismatches are left out and every result's status is written to
  `fold_check.csv` (`--keep-mismatched-folds`, `--no-fold-check`). Nothing checked this
  before, which is how the stale folds below went unnoticed.
- **Every reference result now uses the same folds.** An audit of the stored test
  indices against the canonical folds found 1,005 of ~22,800 folds computed on other
  rows: runs from before the NaN-row drop or the 10,000-spectrum sample, the old
  grouping of `bioprocess_substrates`/`ecoli_fermentation`, and the scikit-learn change
  above. The 242 affected (model, task) pairs were rerun and the bundled
  `reference_results.parquet` rebuilt from them, now with the per-fold metric columns.
  The folds of a few models with their own row cap (`model_max_train_samples_overrides`)
  differ by design. The README and `02_benchmark_new_model` now describe the 10,000-spectrum
  sample correctly (drawn before splitting, not a cap on training rows), and
  `03_explore_results` shows how the ranking moves under accuracy, balanced accuracy, MAE
  and R².

- **`Dockerfile.v100` missing `tabarena`/`requirements-models-git.txt`/`build-essential`**
  — confirmed as a real production failure via a real single-target ILTM smoke test
  on an actual V100 pod: every task failed with `ModuleNotFoundError: No module
  named 'tabarena'`, since this file never had the two-step install the main
  `Dockerfile` has (see its own comment). Also missing `build-essential`
  (needed for triton JIT on torch>=2.13, same class of bug the main Dockerfile
  already documents fixing) and the `torchaudio` uninstall. Rebuilt+repushed
  `registry.datexis.com/mkoddenbrock-ext/ramanbench:v1-v100`; a real GPU-kernel
  smoke test (`sm_70` present, real matmul) had already confirmed the CUDA/torch
  side works, this fixes the application-layer gap on top of that.

- **`kubectl apply --validate=false`** (`cluster/submit_job.py`'s k8s configmap/Job
  applies, `cluster/sync_results.py`'s helper-pod apply) — client-side `kubectl apply`
  downloads the full OpenAPI schema on every call to validate against it; this
  cluster's API server has repeatedly timed out on that specific request
  (`failed to download openapi: ... TLS handshake timeout`) while a plain
  `kubectl get` against the same server succeeds immediately, causing real,
  recurring submission failures across multiple models in one session. These
  manifests are generated by the script itself from a fixed, already-correct
  shape, not hand-written, so skipping client-side schema validation trades no
  real safety for reliability.

- **`Prep_NORI` now wraps `Nori30MModel`, not the base `NoriModel`**
  (`src/raman_bench/preprocessing/wrapped_models.py`) — confirmed as a real
  production failure on the k8s cluster: `NoriModel` leaves `NoriRegressor`'s
  `model=` variant kwarg unset, and `synthefy_nori`'s own auto-selection only
  resolves it for some datasets (deterministic per-dataset, not flaky —
  `alzheimer`/`cancer_cell_cooh`/`parkinson` always succeeded,
  `amino_acids_glycine`/`ecoli_fermentation`/`fuel_benchtop` always failed with
  `ValueError: download_checkpoint requires model= (...) or an explicit
  repo_id=`). `Nori30MModel` is tabarena's own fix for exactly this — its
  `_set_default_params` explicitly sets `model="nori-30m"`. Also confirmed,
  separately, that NORI's previously-suspected torch/causilo dependency
  conflict is not real in practice: both packages coexist and import fine in
  the deployed image (the declared `ResolutionImpossible` is a static
  metadata conflict that pip's two-step install never actually enforces).

- **`TABICL` no longer skipped on ~11k-feature datasets** (`wrapped_models.py`'s
  `_TABICL_MEMORY_SAFETY`) — AutoGluon's pre-fit VRAM estimate for TabICL
  assumes at least 100k prediction rows, i.e. ~259 GB on the acid-species/
  microgel targets (57 training rows), so every one of them raised
  `NotEnoughCudaMemoryError` on an idle 80 GB A100.
  `max_gpu_memory_usage_ratio=None` skips only that estimate (the CPU-memory
  guard stays); tabicl sizes its own batches from free VRAM. The affected
  tasks were recomputed on HTW and complete.

- **`REALTABPFN-V2.6` produced no results on >10-class datasets**
  (`Prep_REALTABPFN_V26`) — it inherited `TabPFNv26Model`'s `max_classes=10`,
  so AutoGluon skipped the model before its many-class (ECOC) `_fit` override
  ever ran. Now lifts `max_classes` only (`max_rows`/`max_features` keep the
  upstream values). bacteria_identification, cancer_cell_cooh/nh2, mlrod and
  rruff_mineral_raw recomputed on HTW.

### Changed

- **`max_train_samples_overrides` extended to `wheat_lines` and `bacteria_identification`**
  (`configs/v1/scope_default.json`) — same flat 10000-row cap already applied to `mlrod`,
  after the identical `TimeLimitExceeded` pattern was confirmed live for these two other
  row-count outliers in `large_datasets` (COATNET, SANET, ROCKET, TABICLV2, all on GPU).

- **`RAMANTRANSFORMER` briefly excluded, then restored the same day** (still 43
  models in `configs/v1/scope_default.json`) — initially removed as the
  worst-performing custom architecture in the v0.1 leaderboard, sharing the same
  NaN-validation-loss collapse class already tracked for RAMANFORMER/SANET (GitHub
  issue #10). Confirmed live on the v1 cluster once the GPU-tier resource-declaration
  bug was fixed (2026-09-25): RAMANFORMER alone failed 47/312 tasks with the
  identical `NaN validation loss on every epoch` error once it was actually training
  on GPU as designed (previously silently masked by running CPU-only);
  RAMANTRANSFORMER showed the same pattern. Its two running k8s jobs
  (`rb-ramantransformer-full`/`rb-ramantransformer-large`) were cancelled at that
  point. On reconsideration, outright exclusion was inconsistent with the standing
  policy already applied to RAMANFORMER for the identical failure class — "document
  the failure via the leaderboard's existing imputed-% transparency, don't chase a
  genuine model weakness further," not "remove the model." Restored to keep both
  on equal footing, now listed last in the model roster and, separately, placed at
  the end of the manual k8s resubmission queue this session is tracking — it will
  be resubmitted, just deliberately last rather than immediately.

### Fixed

- **`fastai` package missing from the `models` extra** (`pyproject.toml`) —
  `Prep_FASTAI` was referenced in a neighboring comment but the `fastai` package
  itself was never actually declared as a dependency, so every FASTAI task on the
  k8s cluster failed with `ModuleNotFoundError: No module named 'fastai'`
  (AutoGluon's own `try_import_fastai` is a lazy import, so this was silent until
  the first real fit). Added `fastai` to the `models` extra.

### Fixed (documentation)

- **Two wrong paper references on the public leaderboard** (`HF_spaces/RamanBench`'s
  `app.py`): `RamanTransformer` was linked to
  `10.1038/s41598-023-44358-2` (a copy-paste of `RamanNet`'s entry, and wrong for
  both — `RamanNet`'s own real reference is `arXiv:2307.07312`, not that DOI
  either). `DeepCNN` was linked to `10.1039/C7AN01371J`, off by one Analyst article
  ID from its real reference, `10.1039/C7AN01042G`. All three corrected to match
  each model's own docstring citation in `src/raman_bench/models/custom/*/model.py`
  (the actual source of truth). `ReZeroNet`'s link to arXiv:2003.04887 ("ReZero is
  All You Need") was checked and left as-is — that's the real underlying technique
  ReZeroNet's blocks are built on, not a mis-copy.

### Added

- **Global, dataset-keyed row-subsampling override**
  (`configs/v1/scope_default.json`'s `max_train_samples_overrides`, e.g.
  `{"mlrod": 10000}`) — mirrors `time_limit_overrides`'s shape but applies to
  every model (not per-model), and works on both the SLURM and k8s backends
  (`time_limit_overrides`/`model_time_limit_overrides` are SLURM-only —
  `submit_full_benchmark.py`'s k8s branch never read them). New
  `cluster/submit_job.py:resolve_max_train_samples`, an 8th jobspec field
  (`write_jobspec`), and matching parsing in `k8s_entrypoint.sh`/
  `run_experiment.sbatch` (empty field when no override → `--max-train-samples`
  simply omitted, matching `run_experiment.py`'s own no-subsampling default).
  Added after REZERONET's real `TimeLimitExceeded` on `mlrod` (130,061 rows)
  under the 600s/3-bag-fold compute-scaling settings — 90/93 large-pod tasks
  succeeded with confirmed real GPU utilization (the GPU-tier
  resource-declaration fix), only `mlrod`'s 3 tasks failed on time budget.
  `mlrod: 10000` is a deliberate cap (~13x fewer rows), not recalibrated
  against a measured runtime the way `time_limit_overrides`' `10800` was —
  revisit if a model still times out on `mlrod` at this cap. Needs a cluster
  image rebuild to reach `k8s_entrypoint.sh`'s new field-parsing.

### Fixed

- **All 9 GPU-tier custom PyTorch architectures (COATNET, DEEPCNN, FCRESNEXT,
  RAMANFORMER, RAMANNET, RAMANPFN, RAMANTRANSFORMER, REZERONET, SANET) never
  declared a GPU resource requirement to AutoGluon's own resource manager** —
  a real, previously-undiscovered bug, confirmed via a peer session's real
  18-task cluster test (job 188906, 2026-09-25): `AbstractModel`'s
  `minimum_num_gpus`/`default_num_gpus`/`gpu_required` all default to
  `0`/`0`/`False`, and none of RamanBench's custom architectures ever
  overrode them, so AutoGluon's `SequentialLocalFoldFittingStrategy`
  allocated `gpus=0` to every one of them regardless of the pod's actual GPU,
  `--use-gpu`, or `cluster/gpu_models.json`'s own GPU-tier tagging
  (`scripts/run_experiment.py`'s `_resolve_num_gpus` is computed and logged
  but never actually wired into the fit call). Not just a bookkeeping
  mismatch — measurably ran CPU-only (`REZERONET` took >9.75 min/fold on CPU
  vs ~1-2 min for a model that does declare GPU need). Fixed via a new
  `raman_bench.preprocessing.bridge_bases._GPURequiredBridge` mixin, added
  ahead of `SklearnAutoGluonBridge` in each affected model's own
  `_XBridge(...)` class. CPU-tier custom models sharing the same
  `SklearnAutoGluonBridge` base (PLS, ROCKET, HYDRA, ...) are confirmed
  unaffected. **Real end-to-end GPU dispatch verification is pending** — the
  local dev machine has no GPU, so only the resource-declaration mechanism
  itself was verified locally; real confirmation needs a cluster resubmission.

- **`run_one` now skips (uses as-is) an already-cached `results.pkl` instead of
  attempting to refit it**, if one already exists at that
  `(model, dataset, repeat, fold)` cache path. Real production bug: after
  `num_bag_folds` was scaled 8→3, every already-cached key from the earlier
  8-fold run started failing instantly with
  `tabarena.benchmark.validation_protocol.ValidationProtocolError` (`"was fit
  under validation protocol '8x1' ...; this run asks for '3x1'"`) — the cache
  path doesn't encode `num_bag_folds`/the validation protocol, so any
  already-computed key permanently conflicted with a differently-configured
  resubmission instead of just being skipped. Deliberate policy: an
  already-cached result stands as final for that key; a changed
  `num_bag_folds`/`time_limit` only ever applies to genuinely new
  (not-yet-cached) work — never triggers a silent refit or overwrite.

### Changed

- **Reduced `configs/v1/target_list.json`'s `n_repeats` to `1` for every non-excluded
  target**, via a new `scripts/build_target_list.py --force-n-repeats` flag that
  overrides TabArena's own dataset-size-adaptive 10/3/1 schedule
  (`raman_bench.splitting.get_n_repeats`) with one uniform value — a deliberate
  compute-scaling decision, not a change to the split protocol itself. Cuts total
  tasks/model in the routine sweep from 3,609 to 405 (88.8%). Does not touch or
  invalidate any already-completed `results.pkl` for `repeat >= 1` (cached by
  `(model, dataset, repeat, fold)`, see `scripts/run_experiment.py`) — those stay
  on disk and remain usable if repeats are ever raised again; this only changes
  what gets resubmitted going forward. See `configs/v1/README.md`.

- **Reduced `configs/v1/scope_default.json`'s `num_bag_folds` (8 → 3) and
  `time_limit` (3600s → 600s)**, alongside the `n_repeats=1` change above — a
  further deliberate compute-scaling decision. Impact differs by model class:
  compute-bound models (LIMIX/TABICL/TABFM/TabPFN-family) get a roughly
  proportional ~(3/8) compute cut per task with no real quality risk.
  Time-budget-bound models (MITRA is the confirmed case — consistently used
  ~59 of its 60 allotted minutes every fold, never early-stopping) are a real
  risk: AutoGluon's fold time-budgeting (`time_limit_fold = (time_left /
  folds_left) * 0.8`) means the new 600s total is now split across only 3
  folds instead of 8, so MITRA-class fine-tuning likely gets a meaningfully
  undertrained fit relative to its earlier (already not fully converged)
  runs. Not fixed here — flagged so a future review of MITRA/RAMANFORMER/
  REALMLP/TABM-class results interprets a score drop correctly (compute
  starvation, not necessarily a worse architecture). Pre-existing
  `model_time_limit_overrides` (EBM/ORIONMSP/LR) are unaffected — they're
  already-calibrated absolute floors well above 600s and stay in force. See
  `configs/v1/scope_default.json`'s new `_comment_compute_scaling`.

- **`num_bag_folds` no longer scales down for small/imbalanced datasets at
  all** — a deliberate 2026-09-25 policy decision: bagging stays at the
  configured value (currently 3) regardless of dataset size or class balance.
  A model that fails on a tiny dataset (e.g. an entirely-one-class validation
  fold crashing AutoGluon's ROC AUC computation, the real incident that
  originally motivated scaling folds down) is now an accepted outcome, not
  something this pipeline works around. This reverts, same day, both the
  pre-existing `min_class_count`/`n_train_est`-based crash-prevention formula
  and the TabArena tiny-regime wiring (`ValidationProtocol`'s
  `tiny_num_bag_folds`/`tiny_max_group_instances`) briefly added earlier —
  neither had actually reached the cluster yet (the running k8s image
  predates both changes), so this is a pure source-level reversal with no
  live-job impact.

### Fixed (paper-fidelity — pending real-cluster validation)

- **`RAMANFORMER` deviated from its own paper (Koyun et al. 2024, ACS Omega) in two
  places, found while investigating why it collapses to a constant NaN-loss output on
  `adenine_colloidal_silver`, `adenine_solid_silver`, and
  `synthetic_organic_pigments_raw`.** Compared the implementation directly against the
  paper's architecture description:
  - The patchify layer's linear projection had no activation applied after it. The
    paper: *"a linear transformation using a 128×256 weight matrix with ReLU
    activation."* Added the missing ReLU.
  - Regression used the shared base class's default `MSELoss`; the paper explicitly
    trains with **L1 loss**. Overridden for `RamanFormerModel` specifically (not the
    shared base other models use) — plausibly relevant to the actual collapse, since
    MSE grows quadratically with a large early-training error while L1 grows only
    linearly, and this benchmark's raw (unnormalized, `preprocessing=false`) inputs on
    these three datasets reach the low millions, with `synthetic_organic_pigments_raw`'s
    regression target additionally spanning a wide integer-coded range (0-324) — either
    is plausible to produce a very large squared error against an untrained network's
    initial predictions.

  An earlier, more speculative attempt at this fix (adding an input `BatchNorm1d` +
  switching to Pre-LN) was reverted in favor of these two paper-grounded corrections.
  Existing tests pass; the exact collapse still could not be reproduced locally (needs
  AutoGluon's real bagged k-fold pipeline at the full ~100-epoch budget) — **not yet
  confirmed fixed**. Next real cluster run against these three datasets is the actual
  test.

### Added

- **Benchmark-scope quality exclusions**: `configs/v1/target_list.json` now marks
  25 additional `(dataset, target)` keys `excluded` (on top of the pre-existing
  2 raw-`time_h`-column exclusions) for one of two reasons, tracked in the new
  `exclusion_reason` field:
  - **`"trivial"`** (8 keys) — TabArena's own dataset-curation rule
    (arXiv:2506.16791, Appendix B.1): one model scores perfectly on every seed,
    or 2+ models tie for the best score on every seed. Permanently excluded.
  - **`"not_learnable"`** (17 keys) — ports the paper's own baseline-check
    ablation (`raman_bench_paper/scripts/ablation_baseline_check.py`): no
    in-scope model meaningfully beats the `DUMMY` baseline. Not permanent — a
    future model can flip this, see the re-check process below.

  Both criteria are computed against `raman_bench_paper/results/v0_default_backup_splitfix`
  (77 datasets, 171 keys, 31 models — the most complete single snapshot with
  full model coverage available; v1's own sweep didn't have that yet). New
  registry file: `configs/v1/quality_exclusions.json`. New CLI wiring:
  `scripts/build_target_list.py --quality-exclusions` (on by default, merges
  the registry into `target_list.json`). Reduces the routine sweep from 160 to
  135 in-scope targets (15.6%), cutting total tasks/model from 4,278 to 3,609
  (config_index=0, no HPO) — roughly 29,400 fewer task submissions across the
  ~44-model v1 scope for one full sweep.

  **These exclusions are benchmark-scope only** — every dataset/target stays
  fully loadable via `raman_data`/`RamanBench` itself; only the model-comparison
  sweep skips them. Full policy, exact per-key reasons, and the periodic
  "learnability sweep" re-check process (curated top-models-only, run from time
  to time, not every routine sweep) are documented in the new
  `configs/v1/EXCLUDED_TARGETS.md`.

  New reusable machinery in `raman_bench.filters` (v1-native, off by default,
  same pattern as the existing `compute_trivial_keys`): `compute_unlearnable_keys`
  / `LearnabilityFilterConfig` / `get_unlearnable_keys` /
  `get_unlearnable_keys_from_dir` — generalizes the paper's two differently-shaped
  formulas (classification F1 margin, regression R² floor) into one metric-agnostic
  rule ("best model beats Dummy's `metric_error` by more than a margin"), since
  RamanBench's `DUMMY` model predicts the training mean for regression, making
  "beats the mean predictor" (R²>0) and "beats Dummy" the same test. Wired into
  `scripts/aggregate_results.py --learnability-filter` (mirrors the existing
  `--trivial-filter`), for re-deriving this list against real v1 results once
  full model coverage exists, and for running the periodic re-check sweep.

- **`TABICLV2` model key**, wrapping `tabarena.models.tabicl.model.TabICLv2Model`
  with Raman preprocessing (`Prep_TABICLV2`), alongside the existing `TABICL`
  (v1) wrapper — both are now separate, independently-selectable `--model`
  values. Unlike `TABICL` (which wraps the AutoGluon-core-graduated
  `autogluon.tabular.models.TabICLModel`), `TabICLv2Model` hasn't graduated
  into AutoGluon core yet and lives only in tabarena's own package (confirmed
  against the pinned commit in `requirements-tabarena-git.txt`,
  `d06f406aee0f...`), so it's imported the same defensive,
  possibly-missing way as `TabFMModel`/`TabPFN3Model`/`TabSwiftModel`/
  `ModernNCAModel` (`wrapped_models.py`'s `_OPTIONAL_TABARENA_MODEL_IMPORTS`),
  not the `_OPTIONAL_AG_MODEL_NAMES` list `TABICL` uses. Its HPO search space
  is rebound from TabArena's own `tabarena.models.tabicl.hpo.gen_tabiclv2`
  (`models/generate/tabiclv2.py`, mirroring `tabicl.py`'s `gen_tabicl`
  rebind) — both `gen_tabicl`/`gen_tabiclv2` already coexist side by side in
  that upstream module. Added to `configs/models/all.json` and
  `cluster/gpu_models.json` next to `TABICL`. Deliberately does NOT reuse
  `TABICL`'s `max_memory_usage_ratio=0.8` memory-safety cap
  (`_TABICL_MEMORY_SAFETY`, added for a confirmed live OOM on v1) — no
  equivalent incident has been observed for v2 yet, and fabricating a cap
  without one to calibrate against would just be guessing; see the comment
  above `Prep_TABICLV2` in `wrapped_models.py` for the (plausible but
  unconfirmed) risk this leaves open.

- **`TABPFN-V3.5` model key**, wrapping `tabarena.models.tabpfn_3_5.model.TabPFN35Model`
  with Raman preprocessing (`Prep_TABPFN_V3_5`) — TabArena's integration of Prior
  Labs' September 2026 TabPFN-3.5 release, which unifies classification and
  regression under one multitask checkpoint. Same shape as `TABPFN-V3`: no tunable
  HPO surface (manual-config-only), imported defensively via
  `_OPTIONAL_TABARENA_MODEL_IMPORTS` since `TabPFN35Model` isn't (yet) graduated
  into AutoGluon core, and its `ag_key` overridden from TabArena's `"TA-"`-prefixed
  form to the spelled-out `"TABPFN-V3.5"` for consistency with
  `REALTABPFN-V2.5`/`REALTABPFN-V2.6`. HPO search space rebound from
  `tabarena.models.tabpfn_3_5.hpo.gen_tabpfn_3_5` (`models/generate/tabpfn_v35.py`).
  Requires `tabpfn>=9.0.0` (the floor RamanBench already carries — see the
  `tabpfnwide` removal note in `pyproject.toml`). Added to
  `configs/models/all.json`, `configs/models/tabular_foundation.json`,
  `cluster/gpu_models.json`, and `configs/v1/scope_default.json`. TabArena's
  smaller sibling `TabPFN35FastModel`/`gen_tabpfn_3_5_fast` is out of scope here.
  Local validation was limited to a CPU smoke test on this machine: AutoGluon
  started fitting correctly (memory-estimate/CPU-fallback warnings fired as
  expected) before hitting a `NotEnoughMemoryError` on the second fold — a local
  ~11GB-RAM hardware ceiling against TabPFN-3.5's ~9.3GB-per-fold estimate, not a
  wrapper bug. Full validation happens on the cluster's GPU nodes, same as the
  other foundation models onboarded this session.

### Verified

- **TabDPT needs no many-class (ECOC) fix.** Previously documented as a
  "genuine gap" alongside LimiX; that was wrong. The `tabdpt` package's
  checkpoint has a fixed-width classification head (`max_num_classes` = 10),
  but `TabDPTClassifier` already falls back to a native digit-decomposition
  scheme above that (`_predict_large_cls`), with no wrapper needed. Verified
  live: a 15-class fit against the 10-class checkpoint produces valid,
  correctly-normalized probabilities. Added a regression test
  (`test_many_class_uses_native_digit_decomposition`) covering the
  RamanBench-native `TabDPTModel` wrapper. This closes the many-class audit
  across every tabular foundation model RamanBench uses.

### Fixed

- **The k8s Dockerfile never installed `requirements-models-git.txt`** (TabFM,
  SAP-RPT-OSS, OrionMSP/tabtune) despite that file existing specifically for
  this purpose and pyproject.toml documenting it. Confirmed as a real
  production failure: every single TABFM task on the BHT k8s cluster failed
  with `ModuleNotFoundError: No module named 'tabfm'` (100% failure rate
  across both the full and large partitions). Fixed by adding the missing
  `COPY`/`pip install -r requirements-models-git.txt` step.
- **`torchaudio` (bundled in the `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`
  base image) was left on its original 2.5.1+cu124 build after torch got
  bumped to 2.14.0+cu130** (same drift class as the already-fixed torchvision
  issue), and PyPI has published no torchaudio release compatible with
  torch>=2.12 to pin to instead. `transformers`' `is_torchaudio_available()`
  only checks that the package is *present*, not that it imports, so any
  model pulling in `transformers` (confirmed for MITRA, RAMANFORMER) hard-crashed
  with `OSError: Could not load this library: .../libtorchaudio.so` on its
  last task. Fixed by uninstalling `torchaudio` entirely in the Dockerfile --
  RamanBench has no audio use case, so the availability check now correctly
  reports "not available" and `transformers` skips the import cleanly.
- **LimiX's ECOC (`ManyClassClassifier`) branch crashed on `get_device()`.**
  Found live-testing the upstream fix
  ([autogluon/tabarena#594](https://github.com/autogluon/tabarena/pull/594)) on
  a real >10-class dataset: `get_device()`/`_set_device()` assumed
  `self.model` is always the raw `LimiXPredictor`, but it's a
  `ManyClassClassifier` (no `.device` attribute) under the ECOC branch --
  `AttributeError: 'ManyClassClassifier' object has no attribute 'device'`.
  Fixed upstream and re-verified live (`cancer_cell_(cooh)2`, 12 classes, fits
  and predicts cleanly across multiple repeat/fold splits).

### Verified

- **TabDPT needs no many-class (ECOC) fix.** Previously documented as a
  "genuine gap" alongside LimiX; that was wrong. The `tabdpt` package's
  checkpoint has a fixed-width classification head (`max_num_classes` = 10),
  but `TabDPTClassifier` already falls back to a native digit-decomposition
  scheme above that (`_predict_large_cls`), with no wrapper needed. Verified
  live: a 15-class fit against the 10-class checkpoint produces valid,
  correctly-normalized probabilities. Added a regression test
  (`test_many_class_uses_native_digit_decomposition`) covering the
  RamanBench-native `TabDPTModel` wrapper. This closes the many-class audit
  across every tabular foundation model RamanBench uses.

### Fixed

- **Causilo and TabPFN-Wide now use ECOC (`ManyClassClassifier`) for
  >10-class datasets** instead of just failing fast, matching
  `MITRA`/`REALTABPFN-V2/V2.5/V2.6`'s native pattern. Causilo unconditionally
  (verified with a real fit/predict on a 12-class synthetic dataset);
  TabPFN-Wide only below a new `_ECOC_MAX_FEATURES` (2000) guard — a real
  OOM was previously found combining ECOC's per-sub-model cost with wide
  Raman spectra even at a 256G container limit, so wide+many-class datasets
  still fail fast there. Also opened
  [autogluon/tabarena#594](https://github.com/autogluon/tabarena/pull/594)
  upstream for the identical gap in LimiX (hard 10-class cap, no ECOC
  fallback at all).

- **Native many-class (ECOC) support for MITRA and every REALTABPFN-V2/V2.5/V2.6
  model was silently broken.** `tabpfn_extensions` (a hard dependency) fails
  to import at all with a modern `setuptools` installed: its `__init__.py`
  eagerly imports `hpo`, which pulls in `hyperopt`, which still does `import
  pkg_resources` — a module setuptools has since removed entirely. This isn't
  cosmetic: `tabpfn_extensions.many_class.ManyClassClassifier` is AutoGluon
  core's own mechanism for handling >10-class datasets on those model
  families (`autogluon.tabular.models.{mitra.mitra_model,
  tabpfnv2.tabpfnv2_5_model}`) — without the fix, any many-class dataset
  hard-crashes those models (`ImportError` re-raised, not a clean skip)
  instead of using the ECOC wrapper that's already implemented for them.
  Fixed by pinning `setuptools<80`. New regression tests:
  `tests/test_tabpfn_extensions_import.py`. A misleading comment in
  `wrapped_models.py` claiming this many-class support "isn't reproduced"
  (true before AutoGluon shipped it natively; stale since) is corrected.
- **`submit_job.py`'s SLURM path aborted an entire multi-chunk submission on
  one transient `sbatch` failure.** Confirmed as a real, recurring
  production issue (not a one-off): a real multi-array submission run hit
  "Slurm temporarily unable to accept job, sleeping and retrying" on
  multiple calls in one batch — `sbatch`'s own internal retry sometimes
  gives up and exits 1 instead of eventually succeeding, even though the
  exact same command succeeds when simply re-run by hand seconds later.
  Added `_sbatch_with_retry` (8 attempts, 15s backoff) so one transient
  failure no longer aborts every later chunk/model in the same run. New
  regression tests: `tests/test_submit_job_k8s.py::TestSbatchWithRetry`.

- **Every single BHT task was failing at the post-evaluation step** with
  `ModuleNotFoundError: No module named
  'autogluon.core.models.abstract._shared_weights_registry'` — the exact
  error the `autogluon>=1.6.3b20260917` floor was supposed to prevent.
  AutoGluon cut a real stable `1.6.3` release after that floor was set, and a
  stable release sorts higher than any of its own prereleases (PEP 440), so
  the unbounded floor started resolving to stable `1.6.3` instead of staying
  on the prerelease chain — and stable `1.6.3` does not contain this module
  (confirmed by downloading and inspecting both wheels directly: present in
  `1.6.3b20260917` through at least `1.6.3b20260918`, absent in final
  `1.6.3`). Fixed with a `!=1.6.3` exclusion, not a `<1.6.3` ceiling: PEP
  440's exclusive ordered comparison has a special rule where `<V` (V not
  itself a pre-release) also excludes every pre-release of V, which would
  have blocked the very versions this fix needs to keep matching.
- **`cluster/opportunistic_scheduler.py`'s courtesy ceiling and max-pending
  checks counted this SLURM account's entire resident task footprint**, not
  just RamanBench's own (job name prefix `RB_`) — confirmed live: an
  unrelated concurrent project's own 619-task array left RamanBench (with
  zero jobs of its own resident) permanently reporting "at ceiling" and
  never submitting anything, on every tick, indefinitely. The distinct-array
  check already filtered on the same `RB_` prefix; this fixes the other two
  checks to match. New regression tests:
  `tests/test_opportunistic_scheduler_capacity.py`.

### Added

- **Two new v1 classification datasets**: `marine_pathogens` (1138 spectra, 8-class
  identification of *Urechis unicinctus* isolates, Yu et al. 2021, *Anal. Chem.*
  93(32), 11089–11098, CC BY-NC-SA/non-commercial) and `marine_pathogens_binary`
  (261 spectra, binary *Acinetobacter baumannii* vs. *Pseudomonas nitritireducens*
  classification, rehosted alongside `marine_pathogens` and attributed to the same
  paper by the source, though that specific experiment could not be independently
  confirmed against the paper's own abstract — see the dataset's `DatasetInfo`
  citation-confidence note in `raman-data`). Sourced via `raman-data>=1.6.4`. Added
  to `configs/v1/datasets/classification_all.json`; `configs/v1/target_list.json`
  regenerated (68 datasets total, 25 classification + 43 regression). Both verified
  loadable via the HF mirror and pass a PLS sanity check (near-chance-beating on
  `marine_pathogens`, near-perfect separation on `marine_pathogens_binary`,
  consistent with the source paper's own reported ~99% accuracy on that task).

## [2.0.1] — 2026-09-19

### Fixed

- **PyPI publishing (again).** The v2.0.0 PyPI upload failed with the same
  class of error fixed for `[models]` in v1.1.1 (`400 Can't have direct
  dependency`), this time for the `tabarena` git-pinned dependency in the
  `[benchmark]` and `[models]` extras — `tabarena` is core to nearly every
  `Prep_*` model and to `scripts/run_experiment.py` itself, so this wasn't
  optional to fix. Moved to `requirements-tabarena-git.txt` (`pip install -r
  requirements-tabarena-git.txt` after `raman-bench[benchmark]`/`[models]`).
  The Dockerfile and README install instructions are updated to include this
  step — without it, the k8s image would have built with no `tabarena` at
  all. Verified with a real `python -m build` + `twine check` that the built
  wheel/sdist metadata contains no `git+` requirement lines.
- The `v2.0.0` git tag and GitHub Release are left as-is (documented as
  PyPI-broken); this is the release that actually reaches PyPI.

## [2.0.0] — 2026-09-18 (breaking)

### Removed

- **The entire v0.1-era execution pipeline**: `raman_bench.model.AutoGluonModel`,
  `raman_bench.predictions` (`compute_predictions`), `raman_bench.evaluation`
  (`compute_metrics_from_predictions`), `scripts/run_benchmark.py`,
  `scripts/prepare_datasets.py`, the `raman-bench run` CLI subcommand,
  `configs/debug.json`, `configs/models/raman.json`, and
  `notebooks/05_reproduce_benchmark.ipynb`. This pipeline produced the
  already-published paper results and has been superseded end-to-end by
  `scripts/run_experiment.py` (the TabArena/AutoGluon-based, repeated-k-fold
  pipeline) since v1.0.0 — this release removes the now-unused parallel path
  rather than continuing to maintain both. Anyone needing the old pipeline's
  exact behavior should check out the last v1.x release tag.
  - **Kept**: `Leaderboard`/`from raman_bench import Leaderboard`, the
    `metrics/` module, the precomputed CSVs under `data/precomputed/`, and the
    `raman-bench leaderboard` CLI subcommand — this is a separate, still-useful
    scoring feature (score a new model against precomputed baselines), not
    part of the removed execution pipeline, even though it happens to reuse
    `metrics/` at call time.
  - `raman_bench.model` now only exports `build_prep_model_hyperparameters`
    (the `Prep_*` hyperparameter builder `scripts/run_experiment.py` already
    depended on) — `AutoGluonModel` and its `_build_foundation_hyperparameters`
    helper are gone.
  - `configs/benchmark_v0.1.json` is **kept** — `Leaderboard.evaluate_and_add()`
    defaults to it, so it's still load-bearing for the kept feature.
    `configs/models/{all,traditional_ml,tabular_foundation}.json` and
    `configs/datasets/{classification,regression}_all.json` are also **kept** —
    verified as real, active inputs to `scripts/build_target_list.py` and
    several `tests/test_generate_tabarena_*.py` consistency checks, not
    orphaned Pipeline-A artifacts despite superficially looking like them.
- **Other dead code found via a follow-up orphan-code audit** (same release):
  `src/raman_bench/seeds.py` (`get_seeds()`, zero remaining callers after the
  pipeline removal above), `notebooks/06_hpo_ensemble_ablation.ipynb` (already
  broken before this cleanup — called the now-removed `run_benchmark.py`
  against config paths that don't exist in this repo), and a local,
  never-committed `scripts/package_croissant_files.py` utility. The
  precomputed CSVs with no in-repo Python consumer
  (`data/precomputed/{leaderboard_clf,leaderboard_reg,datasets}.csv`,
  `score_params.json`) were deliberately **kept** — can't rule out an external
  reader (paper repo, HuggingFace Space) opening them by path.
- **"Pipeline B" terminology removed** from all code/docs (only `Pipeline A`'s
  historical CHANGELOG entries keep the old naming) — with Pipeline A gone,
  there's only one execution pipeline, so labeling it "B" no longer means
  anything.

### Fixed

- **`splitting.infer_group_ids_from_targets` never grouped replicates that
  shared a NaN value in the same analyte position.** The group key excluded
  `0` (the existing "not measured" convention) but not NaN, and `nan != nan`
  breaks even same-row identity — two rows with otherwise-identical target
  values, both NaN in the same column, were being treated as their own
  singleton groups instead of a genuine replicate pair, silently defeating
  the anti-leakage guarantee this function exists for. Fixed by excluding
  NaN from the key the same way `0` already is. Reported by a downstream
  session (RamanICL) that hit non-determinism from a related, already-fixed
  issue in this same key-building family (`benchmark.py`'s
  `_grouped_train_test_split`, which sorts before rendering to a string and
  turns out to already be immune to the NaN-hashing issue — confirmed via a
  new regression test, `tests/test_grouped_split.py::
  test_split_is_stable_across_processes_with_nan_in_group_key`) while
  investigating this one. New regression tests:
  `tests/test_splitting.py::test_infer_group_ids_groups_replicates_sharing_a_nan_position`
  and `::test_infer_group_ids_ignores_all_nan_rows`.
- **Five real bugs found standing up the BHT Kubernetes backend for the first
  time**, each confirmed via a live smoke test rather than static review:
  - TabArena's `AGModelBagExperiment` now requires
    `validation_protocol=ValidationProtocol(num_bag_folds=N)` instead of a bare
    `num_bag_folds=N` kwarg (an upstream API break picked up by pinning
    `tabarena` to a specific git commit). Fixed in `scripts/run_experiment.py`.
  - `cluster/submit_job.py`'s k8s pods used a mutable `:v1` image tag without
    `imagePullPolicy: Always`, so an already-warm node kept running a stale
    image after a real rebuild+push under the same tag. Fixed by always
    setting `imagePullPolicy: Always`.
  - `cluster/k8s_entrypoint.sh` used to `cd "$WORKSPACE"` before running
    `scripts/run_experiment.py`, but the k8s image bakes code into `/app`
    (the Dockerfile's `WORKDIR`) while `$WORKSPACE` is the PVC data mount,
    which holds no code — a real silent-data-loss bug once caught by a
    fail-fast check ("No such file or directory" on every task). Fixed by
    removing the `cd`/`WORKSPACE` env var entirely and resolving
    `RESULTS_DIR`/`CACHE_DIR` to absolute PVC paths in `submit_job.py` itself
    (new `_abs_under_workspace()` helper).
  - Any model with a TabPFN backbone (RAMANPFN, TABPFN-V3, TABPFN-WIDE,
    REALTABPFN-*) raised `tabpfn.errors.TabPFNLicenseError` non-interactively
    on BHT. Fixed by wiring a `tabpfn_secret`/`TABPFN_TOKEN` k8s secret,
    mirroring the existing `hf_secret` pattern.
  - `Prep_EBM`'s interaction-search threshold (`_EBM_WIDE_FEATURE_THRESHOLD =
    4000`) was proven insufficient by a real infinite hang on a
    2091-feature dataset (`cancer_cell_(cooh)2`) — well under the threshold.
    Fixed by unconditionally disabling EBM interactions
    (`self.params["interactions"] = 0`) regardless of feature count.
  - REALMLP's `torchvision` circular import and triton's "Failed to find C
    compiler" were fixed via an explicit `torchvision>=0.29.0` pin and adding
    `build-essential` to the Dockerfile, respectively.
  - `cluster/submit_job.py`'s previously-inline, kubectl-coupled k8s manifest
    construction was extracted into two pure, unit-tested functions
    (`_abs_under_workspace()`, `_build_k8s_job_manifest()`); see
    `tests/test_submit_job_k8s.py` for regression coverage of all of the
    above (`imagePullPolicy`, absolute path resolution, `tabpfn_secret`,
    `priority_class_name`, and the existing `hf_secret`/`wandb_secret`/
    `kaggle_secret`/node-affinity conditionals).

### Added

- **`TA-MITRA-V2` model.** Wraps [Mitra-v2](https://arxiv.org/abs/2609.04540)
  (Amazon/AutoGluon's second-generation Mitra tabular foundation model: the same
  12-layer 2D-attention backbone, now 77M parameters, pretrained on a larger and
  more diverse synthetic prior, deployed as a fine-tuned, bagged model -- every bag
  child fine-tunes the checkpoint on its fit fold for 50 steps and predicts in
  context) with RamanBench's tunable preprocessing recipe
  (`src/raman_bench/models/custom/ta_mitra_v2/`). TabArena already ships a full
  integration (`tabarena.models.mitra_v2`, `ag_key="TA-MITRA-V2"`) as an
  AutoGluon-native `MitraModel` subclass, so this reuses that class directly rather
  than reimplementing anything -- same pattern as `Prep_GBM`/`ta_tabpfn_3`. The
  fine-tuning recipe is frozen (no tunable search space; the default configuration
  is the method). Supports both classification and regression. `compute="gpu"`
  (`minimum_num_gpus=1`, a hard requirement when `num_gpus>0` is requested; the
  upstream wrapper also runs on CPU, just very slowly, when no GPU is requested).
  License: Apache-2.0 for both code and weights. Requires `tabarena`'s
  `models/mitra_v2/` package, which is not yet in a PyPI release of `tabarena` as
  of this change (merged upstream 2026-09-14, after the `tabarena==0.1.0` PyPI cut)
  -- `pyproject.toml`'s `tabarena` dependency was moved to a pinned upstream git
  commit that includes it.

- **`TA-EXAONE-TABULAR` model.** Wraps
  [EXAONE-Tabular](https://github.com/LGAI-Research/EXAONE-Tabular) (LG AI Research's
  Cross-axis Summary Transformer, an in-context-learning tabular foundation model,
  ~21M parameters, no per-dataset gradient training) with RamanBench's tunable
  preprocessing recipe (`src/raman_bench/models/custom/ta_exaone_tabular/`).
  TabArena already ships a full integration
  (`tabarena.models.exaone_tabular`, `ag_key="TA-EXAONE-TABULAR"`) as an
  AutoGluon-native `AbstractTorchModel`, so this reuses that class directly
  rather than reimplementing anything — same pattern as `Prep_GBM`/`ta_tabpfn_3`.
  Supports both classification and regression. `compute="gpu"` (the released
  wrapper hard-requires CUDA when `num_gpus>0` is requested, though it also runs
  correctly on CPU when no GPU is requested, confirmed by a local smoke run).
  Git-only install (`requirements-models-git.txt`, not `pyproject.toml`'s
  `models` extra — PyPI forbids direct-URL dependencies in an uploaded package).
  **License note:** the `exaonetabular` inference code is
  BSD-3-Clause-LG AI Research (commercial use permitted), but the released
  *weights* (downloaded from Hugging Face on first fit) are under the separate
  EXAONE AI Model License Agreement 1.2-NC — non-commercial research/education
  use only. Fine for RamanBench's own academic benchmarking; flag this before
  using `Prep_EXAONE_TABULAR` in any commercial context.

## [1.1.1] — 2026-09-10

### Fixed

- **PyPI publishing.** `pip install raman-bench` (and every extra) was rejected on
  upload with `400 Can't have direct dependency` because the `[models]` extra carried
  three `@ git+https://…` requirements (`tabfm`, `sap_rpt_oss`, `tabtune`). PyPI
  forbids direct-URL requirements in an uploaded package. Those three are moved out of
  `pyproject.toml` into `requirements-models-git.txt` (`pip install -r
  requirements-models-git.txt`). No PyPI-installable model is affected; `Prep_TABFM`,
  `Prep_SAP_RPT_OSS` and `Prep_ORIONMSP` degrade to the existing "not available" guard
  until the git requirements file is installed. 1.1.0 was tagged and released on
  GitHub but never reached PyPI for this reason.

Pipeline B (real repeated k-fold) preprocessing-ablation support, three new
chemometric baseline models, and a fix for a 100%-failure bug on the
representation-changing preprocessing recipes under bagging.

### Added

- **Three new custom baseline models — `SVM`, `PCR`, `PCA-LDA`.** sklearn-backed,
  on the `models/custom/<key>/{model,hpo,info}.py` convention:
  - `SVM` — RBF-kernel `SVR` (regression) / `SVC` (classification); `predict_proba`
    is a softmax of `decision_function` (no internal CV). Subsamples (seeded;
    stratified for classification) to `rbf_max_train=6000` since RBF training is
    between quadratic and cubic in `n_samples`.
  - `PCR` — PCA → OLS (regression) / PCA → one-hot OLS + argmax (PCR-DA,
    classification).
  - `PCA-LDA` (`PCALDA`) — PCA → `LinearDiscriminantAnalysis`; classification only
    (added to `CLASSIFICATION_ONLY_MODELS`; `fit()` also raises on a continuous
    target).
- **`scripts/run_experiment.py` (Pipeline B) can now specify a preprocessing
  recipe.** Previously the only way to apply a preprocessing recipe
  (`prep_*_enabled` hyperparameters) was Pipeline A
  (`raman_bench.model.AutoGluonModel`'s `preprocessing_config`); Pipeline B's
  `run_one()` had no equivalent, always running with each model class's own
  unrestricted preprocessing defaults. Added `--recipe-config`/`recipe_config`,
  accepting the *same* recipe JSON schema Pipeline A already uses (a top-level
  `"preprocessing"` dict/bool and optional `"preprocessing_params"` override),
  so an existing recipe file (e.g. `RamanPreprocessing/configs/
  preprocessing_ablation_dl/snv.json`) can be pointed at directly with no new
  format or duplication. Applies via a new shared function,
  `raman_bench.model.build_prep_model_hyperparameters`, factored out of
  `AutoGluonModel._build_model_hyperparameters`'s per-`Prep_*`-class
  restriction-application logic — both pipelines now produce identical
  `prep_*_enabled`/`prep_*` hyperparameters for the same recipe. The on-disk
  cache path gains a `__recipe_<slug>` suffix on the experiment directory
  whenever a recipe is given (omitted, and therefore unchanged, for
  `recipe_config=None`, so already-cached no-recipe Pipeline B jobs are not
  invalidated).

### Fixed

- **Shape-changing preprocessing recipes (`gcu_lvse`, `prep_ensemble`) no longer
  crash under bagging.** `RamanPreprocessingMixin` used to apply the recipe inside
  `_fit` and then re-point `self.features` at the post-transform `feature_0..N`
  names. Under bagging (`num_bag_folds >= 2`, i.e. all of Pipeline B),
  `BaggedEnsembleModel._predict_proba_internal` → `child.preprocess(X_raw,
  preprocess_stateful=False)` → `AbstractModel._preprocess_nonadaptive` →
  `X_raw[self.features]` then failed with
  `KeyError: "None of [Index(['feature_0', ...])] are in the [columns]"` — a 100%
  failure for those two recipes on every bagged run. The transform now runs in a
  new `RamanPreprocessingMixin._preprocess` override, which AutoGluon calls
  per-fold at fit and predict on the raw input; `self.features` is never touched,
  so every code path stays consistent. `_resync_autogluon_features` and
  `_preprocess_if_dataframe` are removed. `SklearnAutoGluonBridge._fit` /
  `._predict_proba` (PLS/PCR/RIDGE/SVM/RamanPFN) now call `self.preprocess(X)` —
  they previously bypassed it. Regression test:
  `test_shape_changing_preprocessing_survives_bagged_predict`. See
  `autogluon/autogluon#5898`.
- **Loader-emitted group-id columns are no longer passed to models as features
  (Pipeline A).** `ZenodoLoader`/`FigshareLoader`/GitHub loaders emit a grouping
  column that was leaking into `model.fit()`/`model.predict()` on 9 grouped
  datasets, inflating scores. Stripped by exact match on
  `raman_bench.splitting.GROUP_COL` (`_group_id`), mirroring Pipeline B's
  `RamanBenchTaskWrapper`. Scores on affected datasets will decrease (correctly).
- **NaN-carrying feature rows no longer crash `PLS`/`RIDGE`/`SVM` in Pipeline B.**
  `adenine_colloidal_silver` and `adenine_solid_silver` carry a genuine
  measurement-range gap (a block of NaN feature columns for a subset of rows),
  which sklearn's `fit()` rejects — a deterministic 100% failure for those
  (dataset, model) combos independent of recipe. Rows with a NaN in their spectral
  columns are now dropped right after `dataset.to_dataframe()`, before any recipe
  or split, applied uniformly to every dataset (drop count logged). Mirrors
  Pipeline A's existing `dropna()`. Regression test:
  `tests/test_run_experiment_nan_features.py`.
- `[benchmark]` extra now pins real PyPI releases (`bencheval>=0.1.0`,
  `tabarena>=0.1.0`) instead of git URLs, now that both packages publish to
  PyPI (github.com/autogluon/tabarena/issues/495).
- `[models]` extra now uses PyPI `tabarena[...]>=0.1.0` instead of a git URL.
  TabArena published the real `tabarena` 0.1.0 to PyPI on 2026-09-03 (declaring
  all the per-model extras used here); the git URL was only needed while the sole
  PyPI `tabarena` was a `0.0.0` placeholder. `tabfm`, `sap_rpt_oss`, `tabtune`
  remain git deps (not on PyPI).

### Changed

- Preprocessing augmentation (`prep_aug_*`, only for models that set
  `_supports_augmentation` — `NN_TORCH`/`FASTAI`/`REALMLP`) now runs on the raw
  spectra in `_fit`, and `_preprocess` transforms the augmented set. Previously
  transform-then-augment. No CPU baseline model enables augmentation.
- `src/raman_bench/__init__.py::__version__` is now bumped in step with
  `pyproject.toml` (it had been stale at `0.1.0` since before the 1.0.0 release).

---

## [1.0.0] — 2026-09-01

### Major Changes

- **Migrated core benchmark to TabArena/bencheval**: The model registry, metrics
  computation, and splitting logic now depend directly on
  `tabarena.benchmark.experiment` rather than reimplementing those patterns
  locally. This aligns RamanBench with the upstream TabArena ecosystem and
  enables shared model/metric definitions across tabular benchmarks.
- **Real repeated k-fold cross-validation**: Replaced the previous 3 independent
  80/20 holdout splits with `RepeatedStratifiedKFold`/`RepeatedKFold` (ungrouped)
  and `StratifiedGroupKFold`/`GroupKFold` (replicate-aware). Validates models
  across multiple folds per repeat, matching standard ML protocol and improving
  robustness of rankings.
- **Adaptive repeat counts**: Number of repeats now scales with dataset size
  (10 repeats for <2,500 instances, 3 up to 250,000, 1 above), following TabArena's
  own metadata. Fixes the issue where uniform 3-repeat counts were misleading
  for very large datasets.
- **Fixed bagging protocol**: Clarified and standardized `num_bag_folds=8` for
  all models (matching TabArena's default). Historical v0.1 results for 27/28
  models had bagging *disabled*, which is why v1 numbers will differ
  substantially from v0.1.

### Added

### Added

- Six new tunable preprocessing steps in `RamanPreprocessingMixin`, each with
  a pure NumPy/SciPy (or PyWavelets) implementation in
  `raman_bench.preprocessing.raman_preprocessing` and its own AutoGluon HPO
  search space:
  - **airPLS** baseline correction (`baseline_correction_airpls`) — Zhang,
    Chen & Liang, *Analyst* 135(5):1138-1146, 2010.
  - **arPLS** baseline correction (`baseline_correction_arpls`) — Baek, Park,
    Ahn & Choo, *Analyst* 140:250-257, 2015.
  - **Rubberband** (convex-hull) baseline correction
    (`rubberband_correction`) — classical, zero-hyperparameter.
  - **EMSC** (Extended Multiplicative Scatter Correction, `emsc_fit` /
    `emsc_transform`) — Martens & Stark, 1991; Liland et al., *J. Raman
    Spectrosc.*, 2016. Generalizes the existing MSC step with a polynomial
    baseline term; follows the same fold-safe fit-once/transform-reuse
    pattern as MSC.
  - **Savitzky-Golay derivative** preprocessing (`savgol_derivative`) — 1st
    or 2nd derivative, distinct from the existing SG smoothing step.
  - **Wavelet-threshold denoising** (`wavelet_denoise`) — universal
    soft-threshold (Donoho & Johnstone) via PyWavelets; new optional
    `PyWavelets` dependency (imported defensively).
- New `_prep_restriction` / `preprocessing_config` step keys: `airpls`,
  `arpls`, `rubberband`, `emsc`, `wavelet_denoise`, `derivative`.
- New top-level `preprocessing_params` config field: a flat
  `param_name -> value` override dict (e.g. `{"prep_deriv_order": 2}`) for
  tuning a step's own hyperparameters directly from the benchmark config,
  independent of the `preprocessing`/`preprocessing_config` enable/disable
  restriction. Validated in `config.py::_normalize_preprocessing_params`
  against the pooled `prep_*` param names from `_PREP_STEP_DEFINITIONS`
  (typos raise `ValueError` at config-load time), threaded through
  `predictions.py` alongside `preprocessing_config`, and merged into each
  model's hyperparameters in
  `model.py::AutoGluonModel._build_model_hyperparameters` *after* the
  restriction's enable/disable logic — overrides win over class defaults
  and the HPO search space, but cannot flip an `*_enabled` flag the
  restriction has an explicit opinion on (the restriction alone decides
  which steps run at all).
- Two more tunable preprocessing steps, wired into `RamanPreprocessingMixin`
  and `config.py::_ALL_PREPROCESSING_STEPS` the same way as the six above:
  - **`crop`** (`crop_spectra`) — fingerprint-region cropping, implemented
    as a **fractional-index proxy** (`prep_crop_start_frac`/
    `prep_crop_end_frac`, defaults 0.15/0.75) since the real wavenumber axis
    is not threaded through this pipeline (same limitation as EMSC's
    normalized index axis). Runs first in `_preprocess_fit`/
    `_preprocess_transform` because it changes the feature count. Fixed a
    latent bug this exposed: `_fit`/`_preprocess_if_dataframe` previously
    reused the pre-preprocessing DataFrame column names unconditionally when
    rebuilding `X` after preprocessing, which raises on a length mismatch
    once a step changes `n_features`; extracted a small
    `_output_feature_cols` helper that falls back to positional
    `feature_0..feature_{n-1}` names when the width changed.
  - **`vecnorm`** (`vector_normalize`) — L2 (Euclidean) row normalization,
    no parameters beyond `prep_vecnorm_enabled`. Runs alongside SNV near the
    end of the pipeline.
- **Preprocessing ensemble** mechanism: `prep_ensemble_enabled` +
  `prep_ensemble_blocks` (a list of `preprocessing_config`-shaped dicts,
  e.g. `[{"snv": true}, {"emsc": true}, {"airpls": true, "snv": true}]`).
  Runs each block through the existing `_preprocess_fit`/
  `_preprocess_transform` pipeline independently (fold-safe: each block's
  stateful fit, e.g. MSC/EMSC reference spectra, is fit once on training
  data only, exactly like the single-recipe path) and concatenates the
  blocks' outputs column-wise into one wide feature matrix fed to the
  underlying model. New `RamanPreprocessingMixin` methods
  `_preprocess_fit_ensemble`/`_preprocess_transform_ensemble`, orthogonal to
  `_PREP_STEP_DEFINITIONS` (not one more sequential step — a parallel
  fan-out/concatenate mechanism), gated by `prep_ensemble_enabled` and
  settable via `preprocessing_params` (validated against the new
  `ENSEMBLE_PARAM_NAMES`). Trades interpretability (which single recipe
  helped?) for a strong upper-bound baseline, per prior spectroscopy
  ensembling work (PROSAC/SPORT-style block ensembles reported ~5-25% error
  reduction on NIR data).
- **GCU** (Global Compositional Unmixing, `gcu_fit`/`gcu_transform`) and
  **LVSE** (Local Vibrational Subspace Encoding, `lvse_fit`/`lvse_transform`)
  — the RamanPFN preprocessing/feature-representation steps from Pan et al.,
  "RamanPFN: learning from Raman spectral structure with a tabular
  foundation model", arXiv:2608.02157:
  - **GCU**: fits a per-dataset non-negativity shift (`X - X_train.min()`,
    clipped at 0) then `sklearn.decomposition.NMF(init="nndsvd",
    solver="cd")` with `n_components=rho` (`prep_gcu_rho`, Categorical
    8/16/32/64, default 16) on training data only; new spectra are
    projected onto the frozen `H` via `NMF.transform`. Coordinate descent
    substitutes for the paper's HALS solver (not exposed by scikit-learn);
    `rho` simplifies the paper's OOF multiresolution-rank selection to a
    single tunable hyperparameter.
  - **LVSE**: splits the feature axis into `n_regions` contiguous blocks
    (`prep_lvse_n_regions`, Categorical 8/16/24/32, default 16), and per
    region fits training-only center/scale + top-`k_per_region`
    (`prep_lvse_k_per_region`, Categorical 2/4/6/8, default 4, clipped down
    if a region is narrower) SVD components, concatenating all regions'
    scores.
  - Both are **representation-replacing** (output width != `n_features`,
    like `crop`/PCA) and, unlike every other step, are architecturally
    **terminal**: `_preprocess_fit`/`_preprocess_transform` always run them
    last (after standard scaling, before augmentation), regardless of
    `_PREP_STEP_DEFINITIONS` dict order, so no later step can ever consume
    their output. Enabling both runs them as independent blocks on the same
    input and concatenates outputs (mirrors the Task-3 ensemble's parallel
    design; not chained). A combination that wastes a fitted
    `StandardScaler` (scaling + GCU/LVSE) is logged as a warning rather than
    hard-erroring — see the design-rationale comment in `mixin.py`.
  - New `_PREP_STEP_DEFINITIONS` entries `gcu`/`lvse`, `_ALL_PREPROCESSING_STEPS`
    keys, and `_STATEFUL_PREP_ATTRS` entries so the ensemble mechanism
    (Task 3) also fold-safely isolates GCU/LVSE fit state per block.
- **RamanPFN** (`RAMANPFN`, `models/custom/ramanpfn/`) -- reproduces the
  paper's frozen-TabPFN dual-view (GCU + LVSE) architecture. Merge formula
  ported from the paper's signed triplet integration
  (`p_triplet = -lambda*p_- + lambda*p_l + p_h`), reduced to a documented
  single-triplet simplification (2 views instead of the paper's 8-candidate
  multiresolution ensemble) since this repo's `gcu`/`lvse` already simplify
  multiresolution rank selection to one tunable rank -- see `model.py`'s
  module docstring for the full paper-vs-implementation mapping, including
  what the paper itself leaves unspecified (triplet role assignment, alpha).
  Wired into the v1 rotation (`configs/v1/scope_default.json`, GPU tier,
  128G mem tier matching the other frozen-TabPFN-family models) after a real
  local `run_experiment.py` smoke test (`alzheimer`, config_index 0): 0.9998
  validation ROC AUC, `metric_error~0.001`.

### Fixed

- Fixed a `KeyError: "None of [Index([...])] are in the [columns]"` crash for
  every shape-changing preprocessing mechanism (`prep_crop_enabled`,
  `prep_gcu_enabled`, `prep_lvse_enabled`, `prep_ensemble_enabled`) whenever
  the wrapped model's own `_fit`/`_predict_proba` calls AutoGluon's
  `self.preprocess(X)` internally (e.g. `KNNModel`, tree models, `NN_TORCH`).
  Root cause: `AbstractModel.fit()` snapshots `self.features` /
  `self.feature_metadata` from the *original*, pre-preprocessing `X.columns`
  before `RamanPreprocessingMixin._fit()` ever runs; once a shape-changing
  step replaced `X`'s columns (fewer/renamed, per `_output_feature_cols`),
  any later `self.preprocess(X)` call — inside the model's own `_fit`, or
  inside `AbstractModel._predict_proba` at inference time — did `X[self.features]`
  against the *stale* original column list and raised `KeyError`. Caught
  before this preprocessing work ever ran a real experiment: reproduced
  first via `PREPROCESSED_MODELS['KNN'](...).fit(X=..., y=...)` directly, and
  confirmed identically at the full `scripts/run_benchmark.py` pipeline level
  for GCU+LVSE. Fixed by adding
  `RamanPreprocessingMixin._resync_autogluon_features`, which recomputes
  `self.features`/`self._features_internal`/`self.feature_metadata` (by
  rerunning AutoGluon's own `_preprocess_set_features`) against the
  transformed `X` whenever a step actually changed the column set, so every
  later `self.preprocess(X)` call — at fit and inference time — sees a
  column list matching what the mixin now feeds it. Verified against `KNN`,
  `PLS`, and `DEEPCNN` (a torch-based model) for all four mechanisms; added
  `tests/test_preprocessing_mixin_real_fit.py`, which exercises the real
  `AbstractModel.fit()` -> internal `self.preprocess()` path (the previous
  shape tests only covered the pure `_preprocess_fit`/`_preprocess_transform`
  functions, which never touch `self.features` and so passed throughout).

## [0.1.0] — 2026-04-14

### Added

- Initial public release of RamanBench.
- **74 datasets** across Chemical, Medical, Biological, and Material Science domains.
- **163 prediction targets** (regression and classification).
- **28 baseline models** evaluated with 3 seeds each:
  - Classical ML: PLS, KNN, LR, RF, XT, GBM, XGB, CatBoost, Dummy
  - Tabular DL: NN_TORCH, FastAI, RealMLP
  - Foundation models: TabPFN v2, TabPFN v2.5, MITRA, TabM, TabDPT, TabICL
  - Time-series: ROCKET, ARSENAL
  - Raman-specific: DeepCNN, RamanNet, SANet, RamanFormer, RamanTransformer,
    ReZeroNet, FC-ResNeXt, CoAtNet
  - AutoGluon ensemble (AUTOGLUON)
- **Leaderboard** with Elo, Score, Avg Rank, Improvability, and timing metrics.
- **Precomputed results** bundled in `data/precomputed/`.
- **`Leaderboard` class** for evaluating new models against baselines.
- **17 new datasets** released alongside the paper (see [NEW_DATASETS.md](NEW_DATASETS.md)).
- Raman preprocessing pipeline: cosmic-ray removal, baseline correction, MSC,
  denoising, SNV, standard scaling, spectral augmentation.
- AutoGluon HPO mixin (`RamanPreprocessingMixin`) for jointly optimising
  preprocessing and model hyperparameters.
- Grouped regression splits to prevent data leakage from replicate measurements.
- `raman-bench` CLI entry point.
- Example notebooks in `notebooks/`.

### Links

- raman-data: https://github.com/ml-lab-htw/raman_data | `pip install raman-data`
- raman-bench: https://github.com/ml-lab-htw/RamanBench | `pip install raman-bench`
- Leaderboard: https://huggingface.co/spaces/HTW-KI-Werkstatt/RamanBench
- Paper (under review): https://arxiv.org/abs/2605.02003

---

## Unreleased

RamanBench v1: migrates the model/metrics/splitting layer onto `tabarena`/`bencheval`
directly, rather than reimplementing patterns "inspired by" them.

### Added

- `configs/v1/`: the public, canonical definition of what the v1 benchmark runs --
  `datasets/{classification,regression}_all.json` (the curated 68-dataset scope),
  `target_list.json` (one row per (dataset, target), built by
  `scripts/build_target_list.py`; currently 156 runnable targets), `models.json` (the
  roster of models validated end-to-end on the new pipeline; started as just `PLS`, now
  also the 10 pre-existing custom architectures and TABPFN-WIDE -- see "Fixed" below), and
  `scope_default.json` (the opportunistic scheduler's default scope -- see below). No
  institution-specific values live here; only the SLURM profile
  (`raman_bench_paper/cluster/profiles/{htw,tu}.yaml`) stays private.
- `cluster/opportunistic_scheduler.py`: one tick of a capacity-aware, opportunistic
  scheduler for the routine full-benchmark sweep. Computes the backlog of not-yet-cached
  `(model, dataset, target, repeat, fold)` tasks fresh every tick (no separate state file
  to get out of sync -- a completed task just stops appearing), checks real idle cluster
  capacity (`sinfo`) and this user's own resident task count (`squeue`) against a courtesy
  ceiling, and submits exactly one modest-sized chunk if there's room, otherwise skips --
  logging every decision. Meant to be driven by a cron entry (see the private
  `raman_bench_paper/cluster/submit_v1_opportunistic.sh`), never by an agent call, since
  the routine decision itself needs no judgment. Verified end-to-end against the real HTW
  cluster in `--dry-run`: computed a real 4151-task backlog, correctly read 192 idle CPUs
  / 2 resident tasks off `sinfo`/`squeue`, and produced a correct `sbatch` command for a
  300-task chunk spanning many (dataset, target) pairs for one model in a single array.
  `.claude/agents/cluster-agent.md` extended with the human-facing control surface for
  this scheduler (out-of-cycle submit, backlog/progress "watch", pause/resume/adjust the
  cron trigger, and -- unlike the autonomous layer, which never touches submitted work --
  cancel/requeue a genuinely stuck array on explicit request).
- Real repeated k-fold cross-validation (`RepeatedStratifiedKFold`/`RepeatedKFold` for
  ungrouped datasets; a manually-repeated `StratifiedGroupKFold`/`GroupKFold` for datasets
  with physical-replicate structure, since sklearn has no repeated wrapper for those),
  replacing the previous scheme of 3 independent holdout splits with no folds.
  `StratifiedGroupKFold` also lifts the old scheme's limitation that a grouped
  classification split couldn't additionally be class-balanced.
- `num_bag_folds` (AutoGluon's bagging knob -- fit N models on N different folds of the
  training data and ensemble them, independent of the outer k-fold CV above) is now a
  fixed `8` for every model: `DEFAULT_NUM_BAG_FOLDS` in `scripts/run_experiment.py:51`,
  threaded through `cluster/opportunistic_scheduler.py`'s
  `num_bag_folds=scope.get("num_bag_folds", 8)` and `cluster/submit_job.py` (downscaled
  per-target only for very small datasets/classes -- see the `effective_bag_folds` fix
  below). This matches TabArena's own real default: `AGModelBagExperiment.__init__`
  (`tabarena/benchmark/experiment/experiment_constructor.py`, confirmed by reading the
  class directly under this repo's `ramanbench_1` env) declares `num_bag_folds: int = 8`
  as its own default.
- v0.1's bagging behavior, by contrast, was never a fixed number -- and for most models it
  was not used at all. `AutoGluonModel` (`src/raman_bench/model.py`) had
  `ensemble: bool = True` as its constructor default (docstring: "Enable AutoGluon
  bagging/stacking"), but `fit()` only ever sets an explicit fold count in the
  `ensemble=False` branch (`fit_args["num_bag_folds"] = 0`, `num_stack_levels = 0`); an
  `ensemble=True` fit passed no `num_bag_folds` at all, deferring entirely to AutoGluon's
  own `best_quality`-preset default (`presets_configs.py`:
  `{"auto_stack": True, "dynamic_stacking": "auto", "hyperparameters": "zeroshot"}`, no
  `num_bag_folds` key) -- which is itself not a fixed number but a data-size curve,
  confirmed in the currently-installed AutoGluon 1.6.1's `get_validation_and_stacking_method`
  (`autogluon/tabular/configs/pipeline_presets.py`):
  `DEFAULT_VALIDATION_SIZE_CURVES["num_bag_folds"] = [[59, 5], [69, 6], [79, 7], 8]`, i.e. 5
  folds at <=59 training rows, rising to 8 above 79. Critically, the config that actually
  produced the published v0.1.0 leaderboard, `configs/benchmark_v0.1.json` (present at the
  `v0.1.0` git tag, commit `3884c01`), sets `"ensemble": false` explicitly (`"optimize":
  false` too) -- so bagging was fully *disabled*, `num_bag_folds=0`, not any
  AutoGluon-chosen count, for 27 of the 28 published baselines. The one exception is the
  native `AUTOGLUON` baseline (`models=["AUTOGLUON"]`): `fit()` only applies the
  `ensemble=False` override inside `if not self._autogluon_native:`, so that one model's
  fit was never forced to `num_bag_folds=0` and did get `best_quality`'s auto_stack-driven
  bagging, at whichever fold count the AutoGluon version installed at the time resolved to
  -- the `pyproject.toml` pin at the `v0.1.0` tag is a floor (`autogluon.tabular>=1.5`),
  not an exact version, so that one historical count is not independently recoverable from
  this repo.
- "3 seeds each" (the v0.1.0 entry above) is a separate, unrelated mechanism from bagging,
  not a second stacked layer of ensembling on top of it: `n_repetitions: 3` in the same
  `configs/benchmark_v0.1.json` resolves via `raman_bench.seeds.get_seeds` to `[0, 1, 2]`,
  and `predictions.py`'s per-seed loop sets `config["random_state"] = seed` and rebuilds
  the benchmark from scratch each iteration -- `configure_benchmark`/`RamanBenchmark`
  (`src/raman_bench/benchmark.py`) draws one `train_test_split`/`GroupShuffleSplit` 80/20
  holdout per seed (`test_size: 0.2`), not a k-fold split. So v0.1's "3 seeds" meant 3
  independent single train/test holdouts, each running one un-bagged, un-tuned
  (`"optimize": false`) `TabularPredictor.fit()` per model -- not "3 seeds x AutoGluon
  bag-folds" for every model except `AUTOGLUON`. This is a real protocol difference, not a
  default that "used to be implicit and is now explicit": v1's per-model scores now come
  from a genuinely bagged, out-of-fold-aggregated fit (8-way, or downscaled) on every
  repeated-k-fold split, while v0.1's published numbers for 27/28 models came from single
  non-bagged fits repeated across 3 holdout splits. It is part of why v1 job durations for
  the same model differ from v0.1's, and it means v0.1-vs-v1 comparisons for any model
  other than `AUTOGLUON` are not "same bagging, different outer splitting" -- v0.1 had no
  bagging there at all. It also explains why "AutoGluon ensemble (AUTOGLUON)" was called
  out as its own distinct baseline in the v0.1.0 "Added" list above: it was the only model
  in that lineup whose published numbers ever touched AutoGluon's bagging machinery.
- `raman_bench.splitting.get_n_repeats`: dataset-size-adaptive repeat count (10 repeats
  under 2,500 instances, 3 up to 250,000, 1 above), ported directly from
  `tabarena.nips2025_utils.fetch_metadata._get_n_repeats` and confirmed against TabArena's
  own real 51-dataset curated metadata (`num_folds` is a fixed 3 for every dataset there;
  only `n_repeats` varies by size) -- a uniform repeat count for every dataset regardless
  of size is not what the actual protocol does.
- `scripts/build_target_list.py`: builds a (dataset, target) list from dataset-name JSON
  files, recording each target's real name, instance count, and size-adaptive `n_repeats`;
  `cluster/submit_full_benchmark.py` now reads each target's own `n_repeats` from this
  list instead of applying one value to every dataset.
- `add_seed="fold-config-wise"` on every generated config, matching TabArena's own real
  production default (`tabflow_slurm/setup_slurm_base_v2.py`'s `default_seed_config`) --
  the bare library default is `"static"` (every bag-fold and every HPO config shares
  internal seed 0); this gives each of AutoGluon's internal bag-folds, and each HPO config
  once HPO is opted in, a genuinely different internal random seed.
- 2 new datasets: `chlorinated_samples` (binary classification, chloroform detection in
  Raman spectra) and `locust_phase_hemolymph` (binary classification, density-dependent
  phase state in desert locusts -- the first dataset in `raman-data` with `group_ids`
  populated from real source metadata rather than inferred from target values).
- `cspp_serum_metabolites` (3-class classification, Zenodo 5644790): a serum metabolite
  SERS subset, `raman-data` v1.5.0.
- `ait_glucose_blood_sers` (regression, GitHub `AIT-brainlab/raman-for-glucose-measurement`,
  `bloodSERs/5x` subset): 35 spectra, 6 distinct glucose concentrations, `raman-data`
  v1.6.0. **Provenance caveat, please read before reusing**: no informed-consent, IRB, or
  ethics-review documentation was found anywhere associated with this real human
  blood/glucose data (source repo README, wiki, predecessor repo, or lab project pages);
  the source repo's predecessor states no journal paper was ever produced from this work,
  so this dataset does not meet `raman-data`'s own stated citable-reference inclusion
  criterion. A paper citing data matching this description (arXiv:2608.14227) attributes it
  to "AIT brainlab and MIT" -- the "MIT" half could not be verified and is likely erroneous
  (the source repo's actual copyright holder is "Future Lab", an AIT x BUPT joint facility,
  not Massachusetts Institute of Technology). Included at the explicit direction of the
  RamanBench maintainer, who intends to follow up directly with the originating lab
  regarding consent/ethics documentation -- not a routine inclusion, not a template for
  skipping the citable-reference or consent checks on future datasets. Also has a real
  scientific limitation independent of the above: a PLS smoke test returns RMSE ~230
  against a target range of only 80, a consequence of only 6 distinct concentration levels
  combined with group-aware splitting forcing extrapolation to unseen concentrations every
  fold.
- `DatasetInfo.is_grouped` (in `raman-data`): a filterable field marking whether a dataset
  has confirmed physical-replicate structure.
- Public, cluster-agnostic `cluster/` job-submission tooling: `submit_job.py`,
  `run_experiment.sbatch`, `detect_cluster.py`, `janitor.py`, `refresh_deps.py` (refreshes
  the released `raman-data` version and the `RamanBench` checkout once before a submission
  batch, rather than each job pulling for itself).
- `raman_bench.models.registry` (`raman_bench_model_registry`), built on TabArena's own
  model registry.
- Six Claude Code agents (dataset/model/cluster/leaderboard/frontend/docs) under
  `.claude/agents/`.
- Optional semi-supervised benchmarking support: `raman_bench.splitting`'s repeated
  k-fold splitting is now NaN-target-aware -- unlabeled (NaN-label) rows are never placed
  in a test fold (no ground truth to score against) but are included in every train fold
  (for grouped datasets, only when they don't share a fold's test group). `scripts/
  run_experiment.py --keep-unlabeled` (default: off, preserving every prior run's
  behavior) opts a job into this instead of the default unconditional NaN-drop. No model
  in this codebase yet fits on unlabeled training rows; this is data-layer plumbing for
  a future semi-supervised-aware model.
- `DatasetInfo.has_missing_labels` (in `raman-data`): a filterable field marking whether
  a dataset has confirmed NaN values in its target column(s), mirroring `is_grouped`'s
  True/False/None semantics.
- `raman_bench.filters` (`TrivialFilterConfig`, `compute_trivial_keys`, `get_trivial_keys`,
  `get_trivial_keys_from_dir`, `filter_trivial_keys`; `tests/test_filters.py`, 29 cases):
  a v1-native port of the trivial-dataset filter previously only implemented in the private
  `raman_bench_paper` repo (`raman_bench_paper/filters.py`), now a real feature of the
  RamanBench package itself -- usable by anyone running the benchmark against `results.pkl`
  output, not just paper plotting scripts. Flags a (dataset, target) *key* as "trivial" --
  carrying no real discriminative signal between models -- using the same two-criterion
  definition TabArena (NeurIPS 2025, arXiv:2506.16791) uses to curate its own benchmark
  suite. Appendix B.1, "Dataset Selection Criteria", quoted verbatim: "We exclude datasets
  that are trivial to solve... We define trivial datasets as datasets where one of the
  following criteria applies: (1) at least one of the models in our scope is consistently
  able to achieve perfect performance; (2) multiple models achieve exactly the same highest
  performance." (This is TabArena's own two-criterion version, confirmed against the real
  paper PDF; TabRepo, arXiv:2311.02971, has an earlier, simpler single-numeric-threshold
  ancestor of this idea -- AUC>0.999/logloss<0.001/r2>0.999 against one default Random
  Forest -- that is deliberately *not* what got ported.) TabArena applies this once, at
  dataset-curation time, deciding which datasets enter its fixed suite at all, before any
  leaderboard numbers exist. RamanBench's port applies it differently and more narrowly:
  post-hoc, per (dataset, target) key, against already-computed `hpo_results`, opt-in and
  off by default (`TrivialFilterConfig.enabled=False`). Nothing in this module excludes a
  dataset from being *run* -- it only flags keys whose results a downstream
  leaderboard/plot/table may want to drop.
  - **Data shape, not a copy-paste port.** `raman_bench_paper.filters` reads v0.1's
    `metrics/{classification,regression}_metrics.csv` and iterates per-*seed* rows. v1 has
    no such CSV or "seed" column -- `scripts/run_experiment.py` caches one `results.pkl`
    per `(model, dataset, target, repeat, fold)`, and `scripts/aggregate_results.py` turns
    every cached result into `hpo_results`/`model_results` via TabArena's own
    `EndToEnd.from_raw`. Read `tabarena.benchmark.result.baseline_result.BaselineResult`
    and `tabarena.benchmark.task.utils.get_split_idx` directly (installed under this repo's
    `ramanbench_1` env) to confirm the right mapping: TabArena's own pipeline already
    flattens `(repeat, fold)` into a single `split_idx = n_folds * n_samples * repeat +
    n_samples * fold + sample`, and writes that out as `hpo_results`/`model_results`'s
    `fold` column (`BaselineResult.compute_df_result`: `"fold": self.split_idx`) -- so that
    column is already exactly the old per-seed granularity, independently corroborated by
    `scripts/plot_v1_results.py`'s own comment ("Each (dataset, method) has one row per
    (repeat, fold)"). `compute_trivial_keys` defaults to `hpo_results` (one row per
    (key, model, fold), recycled default/tuned/tuned+ensemble) over the more granular
    `model_results` (one row per raw hyperparameter config) for the same reason
    `raman_bench_paper` iterated per-*model*, not per-config: criterion 2 needs to count
    distinct architectures, not HPO variants of the same one. `method_subtype="default"`
    (this module's own default) enforces that by restricting to one row per architecture
    per key/fold before either criterion runs.
  - **`perfect_clf`/`perfect_reg` default `0.0`/`0.0` here, not the paper config's
    `1.0`/`0.0`.** v0.1's per-seed metrics were F1 (higher-is-better, ceiling 1.0) for
    classification and RMSE (lower-is-better, floor 0.0) for regression -- opposite
    directions, hence the old asymmetric defaults. v1's `metric_error` column is *always*
    an error (TabArena/AutoGluon's own problem-type-appropriate metric -- ROC AUC for
    binary, log loss for multiclass, RMSE for regression -- via `Scorer.error()`, e.g.
    `1 - roc_auc`), uniformly lower-is-better with `0.0` as the shared theoretical perfect
    floor for both problem types. Copying the old `perfect_clf=1.0` forward would have
    silently matched nothing, since a v1 classification error essentially never sits at or
    above `1.0`. Kept as two separate config keys anyway (not one shared `perfect_error`)
    for config-shape continuity with `raman_bench_paper/configs/*.json`'s `trivial_filter`
    block and to let classification/regression thresholds still be tuned independently.
    `problem_type` itself is read using AutoGluon's own stored convention (`"binary"` /
    `"multiclass"` / `"regression"`, confirmed by reading
    `tabarena.benchmark.task.wrapper.RamanBenchTaskWrapper`'s docstring and its
    `self.problem_type = metadata.problem_type` assignment directly), not the
    `"classification"`/`"regression"` strings `run_experiment.py` uses internally before
    task construction.
  - **Tie detection (criterion 2) reuses the `tie_decimals` rounding convention from
    `autogluon/tabarena#311`, but not its code.** That PR -- by this project's own
    maintainer, already merged upstream -- added an opt-in `tie_decimals: int | None` to
    `bencheval.winrate_utils.compute_winrate_matrix`/`compute_winrate`, motivated (per the
    PR's own description) by exactly this porting effort: "While porting the
    trivial-dataset criterion to our benchmark, we noticed [strict `==` tie detection was
    too conservative for floating-point noise]". `bencheval` is already a RamanBench
    dependency (`pyproject.toml`'s `autogluon` extra), so it was evaluated as the natural
    home for tie detection here -- and rejected, deliberately: `compute_winrate_matrix`
    computes a pairwise win-rate matrix (or its per-method average) aggregated *across*
    every task in its input, a single leaderboard-style summary over many datasets at once;
    this module needs the opposite shape, an independent True/False decision *per key*,
    gated on a condition holding on *every single fold* for that key (an AND across folds,
    not an average). Reusing it would mean calling it once per key just to reverse-engineer
    "was every fold tied" out of one blended win-rate number. More fundamentally, criterion
    1 (a model reaching a perfect *absolute* score) has no equivalent in
    `compute_winrate_matrix` at all -- win-rate is purely relative, never compared against
    an absolute threshold -- so at least half of this filter needed an independent
    implementation regardless. `raman_bench.filters` therefore keeps a small,
    self-contained, directly testable groupby-round-compare implementation (mirroring
    `raman_bench_paper.filters.compute_trivial_keys`'s own structure), reusing only the
    `tie_decimals` name and round-before-compare technique from the upstream PR. Full
    reasoning recorded in the module's own "Why not bencheval" docstring section.
  - **Wired into `scripts/aggregate_results.py`** as the natural post-aggregation step
    (`--trivial-filter`, plus `--trivial-filter-perfect-clf/-perfect-reg/-min-tie-models/
    -tie-decimals/-exclude-model`): when enabled, writes `trivial_keys.csv` (key, reason)
    unconditionally, and, when any keys are flagged, additionally writes
    `model_results_nontrivial.csv`/`hpo_results_nontrivial.csv` (the same tables with
    flagged keys dropped via `filter_trivial_keys`) alongside the always-written, unfiltered
    `model_results.csv`/`hpo_results.csv` -- purely additive, default `aggregate_results.py`
    runs are byte-identical to before. Deliberately does not carry forward
    `raman_bench_paper.filters`'s process-wide `activate()`/`filter_keys()` global-state
    pattern (built for many paper plotting scripts implicitly sharing one active filter);
    explicit function calls fit a library used by arbitrary external callers better.
  - **Verified against real and realistic v1 data, not just synthetic unit fixtures.** Ran
    the real `scripts/aggregate_results.py` (unmodified default path) against the one real
    cached result in this repo (`results/v1/smoke_resource_fixes/data/TabSTAR_c1_BAG_L1/
    kaiser_ecoli_fermentation__0/0_0/results.pkl`) with `--trivial-filter` on: correctly
    wrote an empty `trivial_keys.csv` (only one model exists in that fixture, so neither
    criterion can fire). Then built a second, realistic multi-model fixture by deep-copying
    that same real `results.pkl` (preserving its real `simulation_artifacts`/`method_metadata`
    shape, rekeying the `pred_proba_dict_{val,test}` entries to each synthetic framework
    name so `ConfigResult._align_result_input_format` accepts them) into three synthetic
    (model, task) combinations -- a "tie" task (2 models at identical `metric_error` on
    every fold, 1 clearly worse), a "perfect" task (1 model at `metric_error=0.0` on every
    fold), and a "normal" task (no perfect score, no tie) -- and ran the real, unmodified
    `EndToEnd.from_raw` pipeline over all of it. Confirmed the CLI correctly flagged exactly
    `tie_task__0` (`tie:2`) and `perfect_task__0` (`perfect:ModelA`), left `normal_task__0`
    unflagged, and that `hpo_results_nontrivial.csv`/`model_results_nontrivial.csv`
    contained only `normal_task__0`'s 6 rows -- end to end through real TabArena machinery,
    not a mocked shortcut. All 29 `tests/test_filters.py` cases pass (both criteria, the
    off-by-default gate, `tie_decimals` floating-point-noise absorption, `method_subtype`
    filtering, `exclude_models`, empty/`None`/single-model/missing-column/mixed-problem-type
    edge cases), and the full existing `tests/` suite was re-run afterward to confirm no
    regressions.

### Changed

- `cluster/submit_job.py`'s jobspec format extended: each line now carries
  `DATASET TARGET_IDX REPEAT FOLD CONFIG_INDEX N_REPEATS` instead of just
  `REPEAT FOLD CONFIG_INDEX` (with dataset/target/n_repeats fixed `--export` env vars for
  the whole array). This lets one SLURM array span many (dataset, target) pairs for the
  same model, not just many (repeat, fold, config) tuples for one fixed target -- the
  mechanism the opportunistic scheduler needs to "combine as much as possible into
  arrays." `MODEL` (and thus GPU/memory tier) stays array-wide, since a single `sbatch`
  call's resource flags apply to every task in it -- an array never mixes models.
  `run_experiment.sbatch` reads the extra fields from its jobspec line instead of env
  vars. The single-(dataset,target) CLI path (`submit_job.py`'s own `submit()`, used by
  model-agent/cluster-agent for one-off submissions) is unaffected -- it just repeats the
  same three values on every line now. New shared `submit_jobs()` helper factors out the
  actual chunking/sbatch-invocation logic so both that path and the opportunistic
  scheduler's multi-target case go through one code path.
- `tabarena`/`bencheval` dependencies now point at upstream `autogluon/tabarena`
  (`packages/{tabarena,bencheval}`, since upstream's monorepo restructure) instead of a
  personal fork. Verified end-to-end by installing `packages/tabarena[benchmark]` fresh
  (per upstream's own quickstart) and running its full quickstart script.
- The `models` extra now depends on `tabarena[tabicl,ebm,search_spaces,realmlp,tabdpt,tabm]`
  instead of hand-listing a subset of the same per-model packages a second time -- that
  hand-listed subset had drifted out of sync with upstream and was missing `tabicl`/`tabm`
  (both import fine from `autogluon.tabular.models` -- the model class is always
  discoverable -- but actually fitting either failed on a missing package, since
  AutoGluon's own model classes import their backing library lazily inside `_fit()`, not
  at class-definition time). Deliberately not tabarena's full `[benchmark]` union: that
  also pulls `[tabpfn]` (`tabpfn>=8.0.8`), which conflicts with `tabpfnwide` (every
  release exact-pins an older `tabpfn`) -- confirmed via a real pip resolve
  (`ResolutionImpossible`). RamanBench keeps its own, more permissive `tabpfn`/
  `tabpfn-extensions` floor instead, which every `tabpfnwide` release's exact pin already
  satisfies. Installing `bencheval` needs `uv pip install` (resolves its
  `[tool.uv.workspace]`-only reference to its sibling package automatically) or a manual
  `pip install bencheval @ git+...#subdirectory=packages/bencheval` before `pip install
  raman-bench[...]` -- plain pip cannot resolve tabarena's own bare `bencheval`
  dependency in one shot (confirmed via a real pip resolve: "No matching distribution
  found for bencheval").
- Model onboarding: new models should follow the `models/custom/<key>/{model.py,hpo.py,
  info.py}` per-directory convention (auto-discovered via
  `raman_bench.models.discover.discover_custom_models`), matching upstream TabArena's own
  post-restructure onboarding pattern (`ModelInfo`/`discover_models`). `ridge` migrated as
  the reference implementation; other already-integrated models are unaffected and keep
  working via the previous flat-file convention.
- All remaining models migrated to the per-directory convention: PLS, DeepCNN, RamanNet,
  SANet, RamanFormer, RamanTransformer, ReZeroNet, FC-ResNeXt, CoAtNet, ROCKET, Arsenal,
  TabPFN-Wide, GBM, TA-TABPFN-3. `wrapped_models.py` now only hand-lists the built-in-
  AutoGluon-backed `Prep_*` classes that have no separate "pure model" class of their own;
  every Raman-specific architecture's `Prep_*` class, search space, and metadata now lives
  next to its model code. `models/generate/` is kept as an empty package purely as a
  fallback import path for any future model added the old way before being migrated --
  `scripts/run_experiment.py::_import_generator` tries the new per-model `hpo.py` location
  first, falling back to the old `generate/<key>.py` location. Verified via the full test
  suite (152 passed, same 3 pre-existing unrelated TabPFN-license failures) and by
  confirming `PREPROCESSED_MODELS` resolves all 33 keys, including migrated ones, to the
  exact same classes as before.

- Metrics now use TabArena/AutoGluon's own problem-type-appropriate defaults (ROC AUC for
  binary classification, log loss for multiclass, RMSE for regression) instead of
  RamanBench's earlier bespoke metric computation.
- The job unit changed from (model, dataset, target, seed, config) to (model, dataset,
  target, repeat, fold, config), matching TabArena's own `tabflow_slurm`
  `--repeat`/`--fold` interface rather than a single `--seed`.
- `microgel_size_*` reduced from 14 curated entries to 1 (`microgel_size_raw_global`) --
  the other 13 were preprocessing-variant or spectral-range-subset duplicates (different
  baseline-correction/normalization already applied upstream, or a fingerprint-region
  subset) of the same 235 samples, redundant given RamanBench's own preprocessing
  pipeline.

### Fixed

- LR crashed with `autogluon.core.utils.exceptions.TimeLimitExceeded` on
  `wheat_lines`/`bacteria_identification` (~530-560s/fold x 8 sequential bag
  folds, past the 3600s default -- AutoGluon's fold-fitting strategy
  extrapolated from an early fold and aborted before the slower-than-guessed
  but finite remaining folds got a chance, same failure mode already known
  for PLS on `mlrod`). Since `pick_chunk()` picks models in strict priority
  order and only advances past one once its backlog hits zero, these 18
  permanently-failing tasks silently starved every model listed after LR
  (~30,000+ backlog across NN_TORCH/FASTAI/DUMMY/...) for 19+ consecutive
  hourly ticks despite a fully idle second node the whole time. Fixed at the
  root: `cluster/submit_job.py::resolve_time_limit` and
  `cluster/opportunistic_scheduler.py::effective_time_limit` now accept a
  bare number (not just a dataset-keyed dict) for a `model_time_limit_overrides`
  entry, applied regardless of dataset; `configs/v1/scope_default.json` sets
  `"LR": 800000` (~9.3 days, comfortably under the real backstop -- the SLURM
  array's own 10-day `--time`) since no HPO search runs under the routine
  config_index=0 backlog, so a time cap on LR doesn't bound anything
  meaningful in the first place.
- Added general defense against the same starvation pattern recurring for
  any other model, for any other reason: `cluster/opportunistic_scheduler.py`
  now tracks each task's recent failed SLURM attempts (`sacct`, resolved back
  to `(dataset, target_idx, repeat, fold)` via the jobspec file) in a
  persistent per-profile JSON state file
  (`cluster/.scheduler_state/<profile>_failures.json`); `compute_backlog()`
  excludes any task with >= 3 distinct failures within the last 24h from the
  backlog instead of resubmitting it forever, logging a clear warning so it's
  investigated rather than silently looping. A single transient failure (a
  real cluster hiccup) does not get excluded after just one occurrence --
  only persistent, repeated failure does. New `--failure-state` CLI flag
  (`opportunistic_scheduler.py`), defaults on automatically, disable with
  `--failure-state ""`.
- `cluster/opportunistic_scheduler.py`'s `compute_backlog()` only excluded targets with an
  on-disk `results.pkl`, never targets that already had a queued/running SLURM task for
  them. Since `pick_chunk()` deterministically takes the first `chunk_size` items, any tick
  firing before the previous array finished (an out-of-cycle tick, or an array that takes
  close to an hour against the hourly cron cadence) recomputed and resubmitted the
  identical slice. Confirmed in practice: three duplicate 300-task PLS arrays (26454,
  26527, 26671) got submitted within about 40 minutes for the same targets. Now also
  excludes targets with a live SLURM task, found by matching `squeue`/`sacct` job names
  (`submit_jobs` always names a job `RB_{model}_{part_slug}`) back to that submission's
  jobspec file and reading the tasks it covers -- no new state file, same
  recomputed-fresh-every-tick design as the disk-cache check. Verified against the live
  HTW cluster: backlog dropped from the stale 4158 to 3858, with zero overlap between the
  newly picked chunk and the 300 targets already covered by the three duplicate arrays.
- `cluster/opportunistic_scheduler.py`'s `load_scope()` left `results_dir`/`cache_dir` as
  given -- relative paths from `scope_default.json`, resolved against whatever cwd the
  calling process happened to have. Fine for a manual invocation from inside the workspace,
  but the routine cron tick invokes this script from cron's default cwd (`$HOME`), never
  the workspace, so every on-disk `results.pkl` check in `compute_backlog()` silently
  looked in the wrong place and found nothing -- the backlog on the real cron path never
  shrank even as completions piled up. This is why the in-flight dedup fix above didn't
  fully stop duplicate submissions there: that fix only excludes still-queued targets, and
  once an array finishes and drops out of `squeue`, the cache check was the only remaining
  signal, and it was cwd-blind. Both paths now resolve relative to `submit_job.REPO_ROOT`,
  the same anchor `submit_job.py` already uses for `JOBSPEC_DIR` and the `--chdir` it
  passes every SLURM submission -- no new workspace-root concept. Verified: a dry-run from
  `$HOME` (matching cron's actual invocation cwd) against the unpatched script reported the
  stale backlog of 4158; the patched script reports 3855 from both `$HOME` and from inside
  the workspace.
- `cluster/submit_job.py` now passes an explicit `--chdir <workspace>` to every `sbatch`
  call. `run_experiment.sbatch`'s `#SBATCH --output=.logs/...`/`--error=.logs/...` are
  relative paths, resolved by SLURM against the directory `sbatch` was invoked *from* --
  not the benchmark workspace the script itself later `cd`s into. This was invisible as
  long as every submission happened to run from the workspace root (the normal case for a
  developer manually calling `submit_job.py`), but the opportunistic scheduler's first real
  submission (run from a login shell's home directory, matching what a cron job's default
  cwd would also be) failed **every single task** immediately (exit code 2, no log file
  ever written -- SLURM couldn't create the output file) until this fix. Re-verified after
  the fix with a real submission: tasks reached `RUNNING` and then `COMPLETED`, with a real
  `results.pkl` landing in the expected cache path.
- `run_experiment.sbatch` now propagates the real Python exit code -- previously a crashed
  job could still report SLURM/`sacct` success, hiding real failures.
- Regression targets with missing (NaN) values are now dropped before fitting instead of
  crashing the whole job (found on datasets where not every sample was characterized for
  every analyte, e.g. `fuel_benchtop`'s target 1: 157/179 NaN).
- `num_bag_folds` now scales down for small datasets/classes, avoiding AutoGluon's internal
  bagging producing a single-class validation fold and crashing ROC AUC computation.
- `_build_foundation_hyperparameters()` in `src/raman_bench/model.py` pinned CatBoost to
  CPU via `ag_args_fit={"ag.num_gpus": 0}` alone. Upstream AutoGluon 1.6.1 (and current
  `autogluon/autogluon` master) has a real, unguarded `ZeroDivisionError` in
  `autogluon/core/hpo/executors.py`'s `HpoExecutor.register_resources()`: when only
  `num_gpus` is set in `ag_args_fit` and it's `0`, it unconditionally computes
  `num_gpus // user_specified_trial_num_gpus` to infer the per-trial cpu count, dividing
  by zero -- reachable any time the AUTOGLUON meta-preset runs with HPO enabled (the
  default). Sidestepped locally by also setting `"ag.num_cpus": 1`, which makes both
  user-specified fields non-`None` and skips the buggy inference branch entirely.
  Reproduced directly against `HpoExecutor.register_resources()` before/after the change
  (crashes pre-fix, succeeds post-fix); a proper zero-guard fix is being prepared for
  upstream `autogluon/autogluon` (not yet released, so the local sidestep stays).
- LIMIX crashed on every run, right after training completed, with `AttributeError: Can't
  pickle local object '_nan_clean_encoder_cls.<locals>._NaNCleanEncoder'` -- confirmed on
  4/4 real cluster runs (classification and regression alike). Real bug in upstream
  `tabarena`: `tabarena.models.limix.model._nan_clean_encoder_cls()` builds its NaN-
  sanitizing `nn.Module` wrapper as a class local to the factory function (deliberately, to
  keep `torch` off that module's import path for lightweight consumers), which gets the
  default qualname `_nan_clean_encoder_cls.<locals>._NaNCleanEncoder` -- unresolvable by
  `pickle`, which AutoGluon's bagged-ensemble `save_child()` triggers on every fold right
  after it finishes training. Already reported and fixed upstream in
  https://github.com/autogluon/tabarena/pull/468 (open as of 2026-08-10). Sidestepped
  locally by `raman_bench.preprocessing.wrapped_models._patch_limix_pickle_bug`, which
  reproduces that exact upstream fix at runtime (rewrites the produced class's
  `__qualname__` and adds a module-level `__getattr__` (PEP 562) that rebuilds/returns the
  same, `functools.cache`-stable class on demand) and is applied automatically at import
  time. Verified end-to-end with a real `TabularPredictor.fit()`/`.save()`/`.predict()`
  run (bagged, 2 folds, CPU): crashes pre-patch at exactly `save_child()`, succeeds
  post-patch, and a saved predictor loads and predicts correctly in a cold process that
  never called the factory. Remove the patch call once RamanBench's `tabarena` pin
  includes the merged upstream fix.
- Fixed 6 real breaks against current upstream `tabarena` (written against the personal
  fork, never updated as upstream's post-fork restructure moved on 224 commits) --
  found by actually installing from upstream fresh and running the real pipeline, not
  just reading source:
  - `models/registry.py`: `tabarena.benchmark.models.model_registry` no longer exists ->
    `tabarena.benchmark.exec_models.registry`.
  - `splitting.py`: `GroupLabelTypes` moved from `tabarena.benchmark.task.user_task`
    (now a type-checking-only import there, invisible at runtime) to
    `tabarena.benchmark.task.metadata`.
  - `models/generate/gbm.py`, `models/generate/ta_tabpfn_3.py`: TabArena's own per-model
    `generate.py` modules were renamed to `hpo.py` (same function names).
  - `scripts/run_experiment.py`: `Experiment.run()` gained a new required `cache_task_key`
    keyword argument (the task's canonical cache identifier); now passed as `task_name`
    (matching `UserTask.cache_key`'s semantics for our tasks).
  - `scripts/aggregate_results.py`: three separate breaks -- `CacheFunctionPickle` now
    gzip-compresses cache writes by default (a raw `pickle.load` no longer works; use
    `tabarena.utils.pickle_utils.load_pickle`, which handles both transparently);
    `EndToEnd.from_raw` no longer accepts a legacy `task_metadata` DataFrame directly
    (wrap it in `TaskMetadataCollection.from_legacy_df`, which needs a fuller column set
    than this repo's frame used to carry -- `n_folds`/`n_repeats` are now derived
    accurately from what was actually run per task, other per-dataset stats not tracked
    in the results cache are explicit placeholders); `EndToEnd.from_raw` now returns
    `EndToEndResults` directly, with `get_results(use_model_results=True/False)`
    replacing the old `.to_results().model_results`/`.hpo_results`.
  - Verified end-to-end, not just import-checked: a real `run_experiment.py` ->
    `aggregate_results.py` round trip reproduced the same `metric_error` through both
    the raw cache and the aggregated `hpo_results` row.
- None of the 16 "built-in" TabArena-native models listed in `configs/models/all.json`
  (RF, CAT, XGB, XT, KNN, LR, NN_TORCH, FASTAI, DUMMY, REALMLP, MITRA, TABM, TABDPT,
  TABICL, REALTABPFN-V2, REALTABPFN-V2.5) could actually be submitted through the real v1
  pipeline: `scripts/run_experiment.py::_import_generator` requires every model key to
  resolve to a `ConfigGenerator` under `models/custom/<key>/hpo.py` or
  `models/generate/<key>.py`, and neither existed for any of them -- the "Migrate remaining
  14 models" per-directory migration only ever covered RamanBench's own bespoke
  architectures, never the plain AutoGluon-backed `Prep_*` classes already hand-listed in
  `preprocessing/wrapped_models.py`. Fixed by populating `models/generate/<key>.py` for all
  16 (a new `raman_bench_model_registry` key, `XT`, was pulled in by the exact same gap and
  fixed alongside the reported 15) as thin one-liners around a new shared
  `models/generate/_tabarena_adapter.py::rebind_tabarena_generator()`, which reuses TabArena's
  own maintained search space (`tabarena.models.<key>.hpo.gen_<key>`, installed via the
  `tabarena[...,search_spaces,...]` extra) and just retargets it at RamanBench's `Prep_*`
  class instead of hand-writing 16 near-duplicate HPO configs. Two models needed bespoke
  handling instead of a straight rebind: `KNN`'s upstream generator turned out to be bound to
  a different, incompatible TabArena-only model subclass (`KNNNewModel`, with `scaler`/
  `cat_threshold` knobs plain AutoGluon `KNNModel` doesn't accept) -- reuses only the subset
  of the search space genuinely shared with plain `KNNModel`; `DUMMY` and `REALTABPFN-V2`
  have no upstream TabArena generator to reuse at all (`DummyModel` isn't part of TabArena's
  benchmarked roster; TabArena's own package has moved past plain TabPFN v2 in favor of
  v2.5/v2.6) and get an empty (default-config-only) search space instead, matching the same
  convention TabArena itself uses for its own HPO-less models (e.g. Mitra). Verified
  end-to-end, not just import-checked: real `run_experiment.py` runs against a small real
  dataset for KNN, XGB, TABICL, and DUMMY (one simple/classical, one boosted-tree, one
  foundation model, one bespoke-empty-search-space case), plus a `_import_generator()` +
  `generate_all_bag_experiments()` smoke check for all 16 keys confirming each resolves the
  exact same `Prep_*` class the registry does.
- 3 resource-tuning issues found during batch-3 verification of the 14-model
  onboarding effort, before rolling those models into the opportunistic
  scheduler's routine rotation (rollout itself tracked separately):
  - **TabSTAR memory scaling.** Confirmed OOM-killed (`RuntimeError("OOM even
    with batch size 1!")`) on `microgel_synthesis` (11,084 features) -- it
    builds a per-column LM text embedding, so memory scales with feature
    count, not row count, matching upstream's own documented warning about
    >200-column datasets. Characterized against RamanBench's real, current
    dataset distribution (`configs/v1/target_list.json` cross-referenced with
    `data/precomputed/dataset_stats.json`): there's a completely dataset-free
    gap between the widest confirmed-safe target
    (`pharmaceutical_ingredients`, 3,276 features) and the next-widest target
    (`bioprocess_analytes_kaiser`, 5,472 features), above which sits the
    acid-species/microgel cluster (9 targets, 11,084-11,689 features) that
    produced the OOM. Fixed both ways: (a) `Prep_TABSTAR` now carries
    `max_features=4,000` (`wrapped_models._TABSTAR_MAX_FEATURES`, sitting in
    that real gap) via AutoGluon's own constraint mechanism -- the opposite
    direction from `_NO_FOUNDATION_MODEL_FEATURE_CAP`, which LIFTS this same
    cap for Mitra/TabDPT/TabICL/RealTabPFN -- plus a job-level clean skip
    (`wrapped_models.MAX_FEATURES_MODELS`, consumed by
    `scripts/run_experiment.py::run_one()`) since RamanBench's cluster jobs
    fit exactly one model at a time, so AutoGluon's own
    `raise_on_no_models_fitted=True` default would otherwise turn a clean
    `ConstraintViolationError` skip into a job-crashing `RuntimeError`
    (confirmed with a real local run); (b) `cluster/profiles/htw.yaml`'s
    `mem_tiers` gets a `TABSTAR: "128G"` entry (matching
    MITRA/TABDPT/TABFM/TABSWIFT) for headroom on the sub-cap-but-still-large
    remainder (`pharmaceutical_ingredients`, the `diabetes_skin_*` family).
    Verified: a genuinely-too-wide dataset (`microgel_synthesis`) now skips
    cleanly in 3.6s (exit 0, no results.pkl, no model load attempted) instead
    of OOM-crashing.
  - **EBM interaction-detection blowup.** `interpret`'s own default
    (`interactions="3x"`) triggers a FAST interaction-ranking pre-scan over
    essentially every candidate feature-pair combination -- confirmed via a
    real local timed run (`microgel_synthesis`, 11,084 features): the
    pre-scan alone produced millions of per-pair log lines and hadn't
    finished after 9+ minutes, well before boosting itself even starts, and
    -- unlike the boosting rounds, which do respect AutoGluon's own
    `time_limit`/`EbmCallback` -- this pre-scan isn't bounded by the time
    budget at all, so a bigger `time_limit` alone can't fix it (this is what
    was producing the reported `TimeLimitExceeded`, even under a reduced
    smoke-test budget). `Prep_EBM._fit` now forces `interactions=0` above
    4,000 features (same threshold/gap as TabSTAR's cap) -- confirmed a small
    positive count (e.g. `20`) does NOT avoid this: `interpret`'s own
    `rank_interactions` has to rank every candidate pair before it can keep
    only the top-N, and only literal `interactions=0` skips the ranking loop
    entirely (`interpret.glassbox._ebm._ebm.py`: `if interactions == 0:
    break`, before the ranking call). Verified: a real post-fix run on
    `microgel_synthesis` (11,084 features, 2 bag folds) now finishes in 426s
    wall time (400s training) with `metric_error` a sane finite number, well
    inside even the unmodified 3600s default budget -- no flooding, no
    timeout.
  - **Opportunistic scheduler time-budget mechanism.**
    `cluster/opportunistic_scheduler.py`'s `time_limit_overrides` was
    dataset-keyed only, unable to express "this model needs more time on this
    dataset, but other models sharing it are fine" (EBM's fix above; also
    real evidence that ORIONMSP -- classification-only, so it never actually
    reaches the ultra-wide regression cluster -- OOM-crashed on
    `pharmaceutical_ingredients`, its own widest reachable dataset: fitting
    finished in ~175s but the process crashed right after with ~25-27GB
    peak RSS on a 36GB machine, i.e. more a memory problem than a time one
    there). `effective_time_limit()` now also accepts
    `scope["model_time_limit_overrides"]` (model -> dataset -> seconds),
    composed with the existing flat dataset-keyed overrides (max of whatever
    applies). `configs/v1/scope_default.json` carries real,
    evidence-calibrated values (EBM: 5,400s headroom on the 10-target wide
    cluster -- comfortably above the ~1,700s extrapolated full-8-bag-fold
    worst case; ORIONMSP: 7,200s on `pharmaceutical_ingredients`, mostly
    insurance given the real risk there is memory) even though neither model
    is in the routine rotation yet (`"models": ["PLS"]`, unchanged --
    rollout is separate). `cluster/profiles/htw.yaml` also gets an
    `ORIONMSP: "128G"` mem tier for the same reason.
- **10 pre-existing custom architectures verified against the v1 pipeline.** RamanBench's
  own bespoke models (as opposed to the TabArena-native ones onboarded above) predate
  `scripts/run_experiment.py` and had never actually been exercised through it -- only
  through the older `raman_bench.predictions`/v0.1 path. Real local smoke tests
  (`diabetes_skin_ear_lobe`, classification, 20 samples/2,803-3,160 features after
  feature pruning) confirmed all 10 run cleanly end-to-end with a sane finite
  `metric_error`: ARSENAL, ROCKET (sktime-based, classification-only --
  `wrapped_models.CLASSIFICATION_ONLY_MODELS`), DEEPCNN, FCRESNEXT, RAMANFORMER,
  RAMANNET, RAMANTRANSFORMER, REZERONET, SANET, COATNET (from-scratch PyTorch, GPU-tagged
  but auto-fall back to CPU on this dev machine via `BaseRamanEstimator._setup_device()`
  -- correctly so, unlike TABPFN-WIDE below). No code changes needed; all 10 added to
  `configs/v1/models.json`. On this CPU-only dev machine, several of the transformer-family
  models (RAMANTRANSFORMER, COATNET, SANET) only completed 1-10 epochs within a 60s smoke
  budget before AutoGluon's own `time_limit` cut them off -- expected on CPU, not a bug;
  real cluster runs get the GPU node these are tagged for.
  - Investigated (not integrated) two side-leads on ARSENAL/ROCKET, at the user's request,
    to check for a faster/regression-capable alternative to the current sktime-based
    wrapper: (a) `aeon` (sktime's actively-maintained TSC/TSER fork) ships
    `RocketRegressor` but no Arsenal or HIVE-COTE regressor -- sktime already has the
    identical `RocketRegressor` (`sktime.regression.kernel_based`), so `aeon` adds a new
    dependency without adding regression coverage sktime doesn't already offer; (b)
    `sktime.classification.hybrid.HIVECOTEV2` (the full 4-component meta-ensemble Arsenal
    is one part of) is real and already installed, but confirmed genuinely heavy even at
    trivial scale -- a real local timed run (20 synthetic samples, 500 features, a 1-minute
    `time_limit_in_minutes` budget) still took 42s, and its ShapeletTransformClassifier
    component alone defaults to a 2-hour contract with no budget set; classification-only,
    no regression variant in sktime or aeon either. Neither integrated; recommendation
    (aeon: skip, no net new capability; HIVE-COTE: skip for routine rotation, cluster-budget
    heavy for a 4x-the-cost-of-Arsenal-alone ensemble) reported back rather than applied
    unilaterally, since it's an architecture-replacement decision, not a wiring fix.
- **TABPFN-WIDE re-added after fixing a real CPU-fallback bug** (previously removed in
  `e726176` for being "extremely slow", no root cause recorded at the time). Root-caused
  via `cProfile` on a real local fit/predict (`diabetes_skin_ear_lobe`): wall time is
  genuinely dominated by `torch._C._nn.scaled_dot_product_attention` inside the
  transformer's attention-between-features layers (3.7s of a 6.3s predict call) --
  legitimate model compute, not a Python-level bug (no accidental O(n^2) loop, no
  redundant recomputation/reloading found). The actual bug: unlike every other GPU-tagged
  model in this codebase (from-scratch DL models auto-detect CUDA via
  `BaseRamanEstimator._setup_device()`; TabArena-native foundation models thread
  AutoGluon's allocated `num_gpus` through `AbstractTorchModel`), both
  `custom/tabpfn_wide/model.py` classes hardcoded `device="cpu"` as their constructor
  default -- and `SklearnAutoGluonBridge._fit()` (this model's bridge) never reads or
  forwards AutoGluon's `num_gpus` resource kwarg at all. So despite `info.py` tagging
  `compute="gpu"` (reserving a GPU node on the cluster), the model silently ran on CPU
  every time. Fixed: `device` now defaults to `None` ("auto"), resolved at fit time via
  the same CUDA-availability check `_setup_device()` uses elsewhere
  (`raman_bench.models.custom.tabpfn_wide.model._resolve_device`); explicit
  `"cpu"`/`"cuda"` still accepted. Verified no regression on this CPU-only dev machine
  (before: 1.01s fit/4.49s predict; after, same data: 1.08s fit/4.63s predict -- within
  noise, both resolve to `device="cpu"` since there's no CUDA here) and a real
  `run_experiment.py` end-to-end run (`metric_error=0.5`, sane). A synthetic scaling probe
  (still CPU-only, no accidental blowup found: 20 total rows -> 5.7s, 120 rows -> 28.9s,
  350 rows -> 88.2s, roughly linear in this range) combined with real dataset sizes in
  `data/precomputed/datasets.csv` (three classification datasets -- `mlrod` 130,061 rows,
  `bacteria_identification` 78,500 rows, `wheat_lines` 53,134 rows -- far larger than any
  smoke test) makes CPU-forced fitting on one of those a plausible real-world explanation
  for "extremely slow", on top of simply never getting the GPU it's tagged for. The actual
  GPU speedup this fix should produce could not be verified locally (this dev machine has
  no CUDA GPU) -- flagged as a follow-up to confirm on an actual HTW/TU GPU node. Re-added
  to `configs/models/all.json` and `configs/v1/models.json`; new
  `tests/models/test_tabpfn_wide.py` covers `_resolve_device()` plus fit/predict on
  synthetic data.

### Still planned

- Sphinx documentation site
- Contribution templates for new datasets and models
