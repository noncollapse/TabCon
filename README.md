# TabCon: Can Tabular Foundation Models Amortize Statistical Inference?

[![arXiv 2609.33114](https://img.shields.io/badge/arXiv-2609.33114-b31b1b)](https://arxiv.org/abs/2609.33114)
[![Hugging Face model Kyleyee/TabCon](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Kyleyee%2FTabCon-007ec6)](https://huggingface.co/Kyleyee/TabCon)

TabCon constructs confidence intervals for the regression function **E[Y | X]**. It combines a frozen TabPFN backbone with three residual experts. A task-level router selects two experts for each query set.

This repository contains the implementation and experiments from the paper by Kai Ye, Shijin Gong, Hongyi Zhou, Valentina Zangirolami, and Chengchun Shi. [Read the paper on arXiv](https://arxiv.org/abs/2609.33114).

## 🗺️ Project Roadmap

The figures below show the model architecture and how TabCon is trained.

![The router selects Global and Expansion from three residual experts. The histogram marks the 2.5th and 97.5th percentiles of their mixture.](figures/roadmap-architecture.png)

The architecture has three components.

1. A frozen regression head produces point estimates of the regression function.
2. Three trainable residual heads (a global head and two specialists) model the distribution of estimation errors.
3. A trainable router determines how the residual heads are combined.

![Pre-training fits the Global expert and specializes two copies for undercoverage and overcoverage. Post-training fits the router with supervised fine-tuning followed by reinforcement learning.](figures/roadmap-training.png)

## 🤗 Resources

- **TabCon paper.** [Read the PDF on arXiv](https://arxiv.org/pdf/2609.33114).
- **TabCon checkpoints.** The paper release includes the Global, Shrink, and Expand heads and both the SFT and final RL routers. [Download the checkpoints](https://huggingface.co/Kyleyee/TabCon/resolve/9ef3761e1d4888a1ea59089e68567a1811dc233e/TabPFN-TabCon-paper-checkpoints.tar.gz)
- **TabPFN backbone.** Obtain the official backbone weights separately. The package pins the TabPFN code revision and includes the custom EpiHead. [TabPFN](https://github.com/PriorLabs/TabPFN/tree/cafab9846ae8a8a68b55625fd8a75421360d40fd)
- **CC18 data.** The cache builder downloads features from OpenML. The evaluator uses the official folds and generates targets with the benchmark oracle. [OpenML-CC18](https://www.openml.org/search?id=99&study_type=task&type=study) · [Cache builder](src/tabcon/data/prepare_cc18.py)
- **CTR23 data.** The preparation script fits a CatBoost teacher on the training split of each of the 35 OpenML regression tasks. [OpenML-CTR23](https://www.openml.org/search?id=353&study_type=task&type=study) · [Preparation script](src/tabcon/data/prepare_ctr23.py)

## 🧩 Installation

Run these commands from the repository root. TabCon requires Python 3.11 or later. The default training and neural evaluation configurations use CUDA.

```bash
conda create -n tabcon python=3.11 -y
conda activate tabcon
python -m pip install -e '.[evaluation]'
```

## 🚀 Quick Start

### 1. Predict confidence intervals

Download the paper checkpoint archive from Resources and extract it in the repository root. The example loads the three heads and the final RL router from `checkpoints/`.

```bash
tar -xzf TabPFN-TabCon-paper-checkpoints.tar.gz
python examples/quickstart.py --checkpoint-dir checkpoints --device cuda
```

For your own data, pass numerical context and query arrays to the same interface. The result has one row per query and two columns holding its lower and upper bounds.

```python
from tabcon import TabConRegressor

model = TabConRegressor("checkpoints", device="cuda")
model.fit(X_context, y_context)
lower, upper = model.predict_interval(X_query, coverage=0.95).T
```

### 2. Train the experts and router

Run the stages in order. The specialists share one training run. The final RL stage starts from the SFT router selected on validation.

```bash
python scripts/train.py global
python scripts/train.py calibrate
python scripts/train.py calibrate_size
python scripts/train.py calibrate_difficulty
python scripts/train.py specialists
python scripts/train.py sft
python scripts/train.py rl
```

The launcher writes to `outputs/`. After training, create the following links in a fresh `checkpoints/` directory to use the selected weights with the inference example and the default evaluation configuration.

```bash
mkdir -p checkpoints
ln -s ../outputs/training/global/best checkpoints/global
ln -s ../outputs/training/specialists/best_pair checkpoints/specialists
ln -s ../outputs/training/rl/best checkpoints/router
```

### 3. Run the benchmarks

Choose a benchmark below. Both commands in each row evaluate the same tasks. The evaluation files use `Native` for the paper's PI baseline. Model paths are set in the [system configuration](configs/tabcon.json).

| Benchmark | TabPFN-based methods | Linear and RFF Wald baselines |
|---|---|---|
| Synthetic ID/OOD1 | `synthetic` | `wald_synthetic` |
| OOD2 held-out functions | `ood2` | `wald_ood2` |
| Stress tests | `stress` | `wald_stress` |
| CC18 semi-synthetic | `cc18` | `wald_cc18` |
| CTR23 CatBoost teacher | `ctr23` | `wald_ctr23` |

Run each suite with `python scripts/evaluate.py <suite>`. OOD2 generates 32 mechanisms from five function families. Each mechanism uses 64 context draws and 16 fixed queries. The `ood2` suite evaluates TabCon, PI, AMP, and Bootstrap.

```bash
python scripts/evaluate.py ood2
python scripts/evaluate.py wald_ood2
```

For CC18, prepare the OpenML feature cache once and run both suites.

```bash
python -m tabcon.data.prepare_cc18 --output-dir data/cc18_x
python scripts/evaluate.py cc18
python scripts/evaluate.py wald_cc18
```

For CTR23, prepare the 35 OpenML regression tasks once. For each task, the preparation script fits a CatBoost teacher on the official training fold and adds noise to its training predictions. Both suites evaluate coverage against the teacher's noiseless predictions on the full test fold. The `ctr23` suite evaluates TabCon, Global, PI, and AMP.

```bash
python -m tabcon.data.prepare_ctr23 --output-dir data/ctr23
python scripts/evaluate.py ctr23
python scripts/evaluate.py wald_ctr23
```

The evaluators save per-task metrics in `raw_metrics.csv` and method summaries in `summary.json`. OOD2 writes these files and its per-query metrics under `outputs/evaluation/<suite>/conditional_on_x/`. CTR23 writes to `outputs/evaluation/<suite>/`. Its `overall` summary gives each dataset equal weight, and `overall_query_weighted` weights datasets by their test row counts. The timing experiments are available as `runtime` and `shared_executor`.

<a id="-cc18-results"></a>

## Our results

### Coverage and interval length at 95%

![Table 1. Coverage probability and interval length for six methods at 95% nominal coverage across ID, OOD, stress tests, and CC18. TabCon achieves 0.9654 coverage and 1.0686 mean length on CC18.](figures/table-1-main-results.png)

### Coverage and interval length across ten stress tests

![Figure 2. Coverage probability and interval length across ten stress-test data-generating processes, with the 95% target marked in the coverage panel.](figures/figure-2-stress-tests.png)

### Median runtime in seconds

![Table 2. Median runtime over 30 repetitions for seven methods across 15 context and query size combinations.](figures/table-2-runtime.png)

## 📝 Citation

```bibtex
@article{ye2026tabcon,
  title   = {Can Tabular Foundation Models Amortize Statistical Inference?},
  author  = {Ye, Kai and Gong, Shijin and Zhou, Hongyi and Zangirolami, Valentina and Shi, Chengchun},
  journal = {arXiv preprint arXiv:2609.33114},
  year    = {2026}
}
```

## 🙋 Support

For questions and issues:
- Open an issue on GitHub
- Check existing issues for solutions
- Email us

## License

The original TabCon code uses the MIT License. **TabPFN-TabCon** is the released model. **Built with PriorLabs-TabPFN.** The weights are subject to the TabPFN-3 non-commercial license. OpenML datasets retain their individual licenses. [MIT License](LICENSE) · [TabPFN-3 model license](https://huggingface.co/Kyleyee/TabCon/blob/9ef3761e1d4888a1ea59089e68567a1811dc233e/LICENSE) · [Prior Labs code license](https://github.com/PriorLabs/TabPFN/blob/cafab9846ae8a8a68b55625fd8a75421360d40fd/LICENSE)
