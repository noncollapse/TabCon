# TabCon: Can Tabular Foundation Models Amortize Statistical Inference?

[![arXiv 2609.33114](https://img.shields.io/badge/arXiv-2609.33114-b31b1b)](https://arxiv.org/abs/2609.33114)
[![Hugging Face model Kyleyee/TabCon](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Kyleyee%2FTabCon-007ec6)](https://huggingface.co/Kyleyee/TabCon)

TabCon constructs confidence intervals for the regression function **E[Y | X]**. It combines a frozen TabPFN backbone with three residual experts. A task-level router selects two experts for each query set.

This repository contains the implementation and experiments from the paper by Kai Ye, Shijin Gong, Hongyi Zhou, Valentina Zangirolami, and Chengchun Shi. [Read the paper on arXiv](https://arxiv.org/abs/2609.33114).

## 🗺️ Project Roadmap

The figure below shows the model architecture and how TabCon is trained and used for inference.

![Figure 1. TabCon architecture, expert pretraining, router post-training, and inference.](figures/figure-1-architecture.png)

The architecture has three components.

1. A frozen regression head produces point estimates of the regression function.
2. Three trainable residual heads (a global head and two specialists) model the distribution of estimation errors.
3. A trainable router determines how the residual heads are combined.

## 🤗 Resources

- **TabCon paper.** [Read the PDF on arXiv](https://arxiv.org/pdf/2609.33114).
- **TabCon checkpoints.** The paper release includes the Global, Shrink, and Expand heads and both the SFT and final RL routers. [Download the checkpoints](https://huggingface.co/Kyleyee/TabCon/resolve/9ef3761e1d4888a1ea59089e68567a1811dc233e/TabPFN-TabCon-paper-checkpoints.tar.gz)
- **TabPFN backbone.** Obtain the official backbone weights separately. The package pins the TabPFN code revision and includes the custom EpiHead. [TabPFN](https://github.com/PriorLabs/TabPFN/tree/cafab9846ae8a8a68b55625fd8a75421360d40fd)
- **CC18 data.** The cache builder downloads features from OpenML. The evaluator uses the official folds and generates targets with the benchmark oracle. [Cache builder](src/tabcon/data/prepare_cc18.py)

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

Choose a suite and run `python scripts/evaluate.py <suite>`. The evaluation files use `Native` for the paper's PI baseline. Model paths are set in the [system configuration](configs/tabcon.json).

| Benchmark | TabCon, PI, Bootstrap, AMP, Global | Linear and RFF Wald baselines |
|---|---|---|
| Synthetic ID/OOD | `synthetic` | `wald_synthetic` |
| Stress tests | `stress` | `wald_stress` |
| CC18 semi-synthetic | `cc18` | `wald_cc18` |

For CC18, prepare the OpenML feature cache once and run both suites. The timing experiments are available as `runtime` and `shared_executor`.

```bash
python -m tabcon.data.prepare_cc18 --output-dir data/cc18_x
python scripts/evaluate.py cc18
python scripts/evaluate.py wald_cc18
```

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

## License

The original TabCon code uses the MIT License. **TabPFN-TabCon** is the released model. **Built with PriorLabs-TabPFN.** The weights are subject to the TabPFN-3 non-commercial license. OpenML datasets retain their individual licenses. [MIT License](LICENSE) · [TabPFN-3 model license](https://huggingface.co/Kyleyee/TabCon/blob/9ef3761e1d4888a1ea59089e68567a1811dc233e/LICENSE) · [Prior Labs code license](https://github.com/PriorLabs/TabPFN/blob/cafab9846ae8a8a68b55625fd8a75421360d40fd/LICENSE)
