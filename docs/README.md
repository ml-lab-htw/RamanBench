<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/logo/logo-dark.svg">
    <img src="../assets/logo/logo.svg" alt="RamanBench" width="320">
  </picture>
</p>

# RamanBench documentation

The [README](../README.md) is the short version. These pages hold the details.

| Page | What it covers |
|---|---|
| [Installation](installation.md) | The three install levels, extra requirements files, versions |
| [Compare your model](compare-your-model.md) | Score a model against the v1 leaderboard, other metrics, the v1 folds as plain ids |
| [Preprocessing interface](preprocessing.md) | scikit-learn transformers and 26 named recipes, the same code the benchmark models run |
| [Models](models.md) | The leaderboard models, standalone scikit-learn wrappers, how both paths share code |
| [Protocol](protocol.md) | Datasets, ranking protocol, departures from it |
| [Architecture](architecture.md) | How v1 is built on TabArena, repository structure, what changed since v0.1 |
| [Running the benchmark](running-the-benchmark.md) | One experiment, systems, cluster sweeps, leaderboard figures, notebooks |
| [Contributor agents](contributor-agents.md) | The Claude Code agents that handle model, dataset and cluster work |

Also in the repository root: [CONTRIBUTING.md](../CONTRIBUTING.md) (add a model or a dataset),
[NEW_DATASETS.md](../NEW_DATASETS.md), [RELEASING.md](../RELEASING.md) and
[CHANGELOG.md](../CHANGELOG.md).
