# Deep Learning Lab_USN

## Continuous Evaluation Program 1

This lab demonstrates batch, stochastic, and mini-batch gradient descent on a
small regression dataset, then compares MLP training choices on a stratified
subset of Fashion-MNIST. It records validation curves and test metrics so that
optimizer, regularization, early-stopping, and architecture comparisons can be
reviewed rather than inferred from a single score.

### Setup

Use Python 3.10 or later. A CPU-only PyTorch installation is sufficient:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first Fashion-MNIST run downloads the dataset into `data/`. The default
experiment uses 1,200 training images, 300 validation images, and 500 test
images; it trains up to five epochs with a batch size of 64. This is intended
as a quick, reproducible lab run, not a benchmark. Set `--train-samples`,
`--val-samples`, `--test-samples`, and `--epochs` to explore larger runs.

### Run the program

Run the standalone gradient-descent demonstration without downloading data:

```powershell
python lab1.py --task gd-demo
```

Run all experiments:

```powershell
python lab1.py --task all
```

Fashion-MNIST comparisons can be run separately:

```powershell
python lab1.py --task fashion --experiment optimizers
python lab1.py --task fashion --experiment regularization
python lab1.py --task fashion --experiment architectures
```

Results are written to `results/program1/` by default: `gd_demo.json`,
`fashion_results.json`, and `fashion_summary.csv`. Each Fashion-MNIST result
contains the best validation epoch, restored-best-model test metrics, and
per-epoch training/validation loss and accuracy. Use `--output-dir` to choose a
different destination and `--seed` to reproduce a run.

### Experiments

* **Gradient descent:** full-batch, one-example stochastic, and mini-batch
  updates on the same small linear-regression dataset; reports update counts,
  learned parameters, and final mean-squared error.
* **Optimizer and learning rate:** SGD with momentum and Adam, each with a
  constant rate and a StepLR-decayed rate. The default rates are 0.05 for SGD
  and 0.001 for Adam; override them with `--sgd-learning-rate` and
  `--learning-rate`, respectively.
* **Overfitting and regularization:** training/validation curves for an
  unregularized baseline, dropout, L2 weight decay, and training-only random
  translation augmentation. The train/validation gap makes overfitting
  observable.
* **Early stopping:** every Fashion-MNIST run selects and restores the
  checkpoint with the lowest validation loss, stopping after two
  non-improving epochs (configurable with `--patience`).
* **Architecture:** plain and residual MLPs trained with the same data split,
  seed, optimizer, learning-rate policy, batch size, and stopping rule.

These are controlled, small-subset comparisons. Results can vary slightly
across hardware and library versions; compare trends and validation curves,
not just the final test score.

### Validation

```powershell
python -m unittest discover -s tests
```
