# Getting Started

## Installation

```bash
pip install hgp-lib
# with the development tools
pip install "hgp-lib[dev]"
```

Editable install:
```bash
git clone https://github.com/fii-optim-lab/hgp-lib.git
cd hgp-lib
# Create a python virtual environment first, and activate it
pip install -e ".[dev]"
# Now you are able to change the code and run the tests
python -m pytest
```

Using the PyTorch backend requires PyTorch 2.0 or later.

## A first run

The fastest way to train an interpretable model is
[`BooleanRuleClassifier`](api/trainers.md#hgp_lib.trainers.boolean_rule_classifier.BooleanRuleClassifier).
It binarizes a raw `pandas.DataFrame` for you, evolves a rule, and applies the same
binarization when predicting. The example runs as-is on the scikit-learn
`breast_cancer` dataset.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from hgp_lib import BooleanRuleClassifier

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=0
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, stratify=y_train, random_state=0
)

clf = BooleanRuleClassifier()  # 1000 epochs, F1 score, StandardBinarizer by default
clf.fit(X_train, y_train, X_val, y_val)  # validation data is binarized internally too

predictions = clf.predict(X_test)  # raw data is binarized internally
print(clf.postprocess_to_str())    # the rule, simplified, as plain logic
```

Validation data is optional; when supplied it is binarized with the same fitted binarizer and used to track a validation score during training.

For a rigorous estimate over multiple runs and folds, use
[`GPBenchmarker`](api/benchmarkers.md#hgp_lib.benchmarkers.gp_benchmarker.GPBenchmarker),
which handles binarization, splitting, and aggregation for you:

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from hgp_lib.configs import BenchmarkerConfig
from hgp_lib.benchmarkers import GPBenchmarker

X, y = load_breast_cancer(return_X_y=True, as_frame=True)

config = BenchmarkerConfig(
    data=X,
    labels=y.to_numpy(),
    num_runs=30,
    n_folds=5,
    n_jobs=-1,
)
result = GPBenchmarker(config).fit()
print(f"Mean test F1: {np.mean(result.test_scores):.3f}")
print(result.best_rule.to_str(result.best_run.feature_names))
```

## Where to go next

- [Theory](theory.md): how the GP search works and why it beats greedy trees
- [Interpretability](interpretability.md): readable rules and explainable models
- [Binarization](guide/binarization.md): how the binarizers work, their parameters, and avoiding leakage
- [Training](guide/training.md): [`GPTrainer`](api/trainers.md#hgp_lib.trainers.gp_trainer.GPTrainer) and run configuration
- [Configuring HGP](guide/configuring.md): factories and hierarchical GP settings
- [Evaluation](guide/evaluation.md): predicting and scoring, the NumPy and PyTorch backends, scorer optimization and custom scorers
- [Benchmarking](guide/benchmarking.md): aggregated runs over splits and folds
- [Postprocessing](guide/postprocessing.md): simplifying a rule, reading it over the original columns, and canonical DNF and CNF
- [Rule Trees](guide/rule-trees.md): the rule data structure
- [Extending HGP](guide/extending.md): custom strategies, backends, mutations, and low-level use
- [Experiments](experiments/index.md): reproducing dataset experiments
- [Performance](performance.md): benchmark reports of the backends and versions
- [API Reference](api/index.md): full module documentation
