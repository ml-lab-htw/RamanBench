# Plan: LimiX-2-1016, LimiX-2M and FTFM (branch `feat/limix2-1016-limix2m-ftfm`)

Agreed with the maintainer on 2026-11-27, from `ramanbench-new-models-papers.csv`.

## What

1. **LimiX-2-1016** (`LIMIX2-1016`): the 10 Nov 2026 checkpoint of LimiX-2 (`stable-ai/LimiX-2-1016`, 400M, classification and
   regression). **It replaces the old LimiX-2 run** on the leaderboard: `LIMIX2` leaves the v1 scope and the reference results, its
   result folders stay on disk as history (same convention as `TABICL` and `TA-TABPFN-3`).
2. **LimiX-2M** (`LIMIX-2M`): the 2M-parameter LimiX (`stable-ai/LimiX-1_2M`), classification and regression, retrieval config.
   Added next to LimiX (16M) and LimiX-2.
3. **FTFM** (`FTFM`): already wired (`Prep_FTFM`, classification only), not yet in the v1 scope. Put it in the scope and on the
   leaderboard (Grabocka group, arXiv 2610.25558).

## How

- `LIMIX2-1016`: subclass of TabArena's `LimiX2Model` that downloads the 1016 checkpoint at a pinned revision; own `ag_key` /
  `ag_name` so results never share a cache folder with the old LimiX-2. Same image, same Python 3.12 routing as `LIMIX2`.
  **Check first** that the pinned inference package (`LimiX@774aa3e`) loads the 1016 checkpoint; the upstream repo has since
  been repackaged as `ldm-limix`.
- `LIMIX-2M`: subclass TabArena's `LimiXModel` (data handling, `cls/reg_default_2M_retrieval.json`) with the 2M checkpoint, own
  `ag_key` / `ag_name`. Changed 2026-11-28 after the first GPU fit: the vendored network cannot build the 2M checkpoint, so the
  predictor is upstream's `inference.v1_0` (LimiX package, Python 3.12).
- `FTFM`: scope entry, display name, provider, release date, tests. No new code.
- Plot registry (`plotting/models.py`): display names, category, release dates, provider.
- Scope (`configs/v1/scope_default.json`), `cluster/gpu_models.json`, docs, CHANGELOG, tests.

## Not in this change

- Running the sweeps. The BHT cap is 3 GPU pods and the v2 rerun holds them; the runs wait for free slots and an explicit go.
- Aggregation, reference rebuild, Space refresh and release 1.7.0 (after the runs).
- Seldon+ (hosted API only) and the classification-only time-series models from the CSV.

## Update 2026-11-29 (agreed with the maintainer)

- LimiX package pin `774aa3e` -> `a917fa0`: the old package is transductive. `LIMIX2-1016` is TabArena's model unchanged (its
  checkpoint file equals the one pinned above); only `ag_key` / `ag_name` stay ours.
- The old LimiX-2 results come off the leaderboard once the 1016 results are in.
- Runs need a new v2 image with the new package; before releasing the 2M sweep, check retrieval predictions (2M and 16M) for
  dependence on other test rows on a GPU.
- LimiX-2M runs **without retrieval** (TabArena's `*_default_noretrieval.json`): retrieval depends on the other test rows and
  crashes for the 2M network. LimiX (16M) too, after the GPU control run confirmed the dependence: rerun as `RamanBench-LimiX-NoRetrieval`.
- FTFM gets a 10800 s cancel limit on all datasets, as in v2 (`model_time_limit_overrides`); it does not read
  `time_limit`, so only the cancel time changes. The 6 datasets that hit 600 s are rerun.
- 2026-11-29, after the merge of #239: published v1 results must not change, so v1 gets LiMiX-2 (`LIMIX2`) and LiMiX 16M (with
  retrieval) back; `LIMIX2-1016` and the retrieval-free LiMiX move to benchmark v2. LiMiX-2M and FTFM stay in v1.
