# Evaluation

Rules only describe the logical structure (see [Rule Trees](rule-trees.md)).
An evaluation backend evaluates them on data: during training, during validation, and in every `predict` method.
The backend is set in `BooleanGPConfig.backend`; the default is [`NumpyBackend()`](../api/evaluation.md#hgp_lib.evaluation.numpy.backend.NumpyBackend).

## Evaluating rules

[`predict`](../api/evaluation.md#hgp_lib.evaluation.api.predict) evaluates a rule on binarized data: a 2D boolean array, with instances on rows and features on columns.
[`score`](../api/evaluation.md#hgp_lib.evaluation.api.score) also scores the predictions.

```python
from hgp_lib.evaluation import predict, score

y_pred = predict(rule, X_bin)       # one boolean prediction per row
f1 = score(rule, X_bin, y)          # fast_f1_score by default
```

The data must be the binarized boolean matrix, with the same columns the rule was trained on.
Both functions raise a `TypeError` for a DataFrame or a non-boolean array.
For raw data, use [`BooleanRuleClassifier.predict`](../api/trainers.md#hgp_lib.trainers.boolean_rule_classifier.BooleanRuleClassifier) or [`GPBenchmarker.predict`](../api/benchmarkers.md#hgp_lib.benchmarkers.gp_benchmarker.GPBenchmarker), which binarize it with their fitted binarizer first.

A literal indexes its column once and returns the boolean vector for all instances at once.
Operators combine these vectors with boolean array operations, so a whole rule resolves without Python-level loops over instances.

## Choosing a backend

```python
from hgp_lib import BooleanGPConfig
from hgp_lib.evaluation import NumpyBackend, TorchBackend

# Score 50 rules per call instead of one.
gp = BooleanGPConfig(backend=NumpyBackend(batched=True, batch_size=50))

# Evaluate on a CUDA GPU (needs PyTorch).
gp = BooleanGPConfig(backend=TorchBackend(device="cuda"))
```

The default values of the backend options were chosen based on benchmarking; see [Performance](../performance.md).
To write a backend of your own, see [Custom evaluation backends](extending.md#custom-evaluation-backends).

## The NumPy backend

[`NumpyBackend`](../api/evaluation.md#hgp_lib.evaluation.numpy.backend.NumpyBackend) is the default backend.

```python
from hgp_lib import BooleanGPConfig
from hgp_lib.evaluation import NumpyBackend

BooleanGPConfig(backend=NumpyBackend(evaluation="block"))
BooleanGPConfig(backend=NumpyBackend(batched=True, batch_size=50))  # 50 rules per batch
BooleanGPConfig(backend=NumpyBackend(dtype="float64"))  # float64 scores
```

- `order` is the memory layout of the training data.
  Rules read feature columns, which are contiguous in `"F"` (column-major) order.
- `evaluation` chooses between three implementations:
    - `"block"` gathers the literal children of an operator into one block with a single fancy index, applies their negations with one XOR, and reduces the block with `all` or `any`.
      It needs few NumPy calls, and a temporary block per operator.
    - `"inplace"` keeps one result buffer per operator and updates it in place with each child.
      A negated literal child is negated into a temporary first.
    - `"fused"` is `"inplace"` with the negation fused into the update.
      For booleans, `a & ~b` is `a > b` and `a | ~b` is `a >= b`, so a negated literal child takes one comparison ufunc that writes into the buffer.
- `batched` stacks the predictions of several rules into one boolean block, one row per rule, and scores the block with one call instead of one call per rule.
  `batch_size` is the number of rules per batch; `None` (the default) scores the whole population in one batch.
  A batch holds `batch_size` times the number of training rows booleans, so a smaller `batch_size` bounds the memory on large data.
  The built-in scorers are batched, and so are scoring functions with a `batched` method (see [Custom scorers](#custom-scorers)).
- `dtype` is the float type of the scores, `float32` by default.
  Counts stay exact: when the training rows stand for more original rows than `dtype` counts exactly (16,777,216 for `float32`), weighted counts switch to `float64`.

## The PyTorch backend

[`TorchBackend`](../api/evaluation.md#hgp_lib.evaluation.torch.backend.TorchBackend) evaluates rules with PyTorch, on the CPU or on a GPU.

```python
from hgp_lib import BooleanGPConfig
from hgp_lib.evaluation import TorchBackend

BooleanGPConfig(backend=TorchBackend())                # on the CPU
BooleanGPConfig(backend=TorchBackend(device="cuda"))   # on the default CUDA GPU
BooleanGPConfig(backend=TorchBackend(device="mps", batched=True, batch_size=50))
```

- `device` is where the training rows are stored and rules are evaluated. `None` (the default) means `"cpu"`.
- `evaluation`, `batched`, `batch_size` and `dtype` work as for the NumPy backend, with tensors on `device`.
  MPS has no `float64`.

The training rows are stored once, on `device`, as a [`TorchDataset`](../api/evaluation.md#hgp_lib.evaluation.torch.dataset.TorchDataset).
Predictions and scores stay tensors on `device` until they reach NumPy code: once per generation for the scores, and at the end of the public `predict` and `score` functions.
A custom scoring function receives tensors, so it must work with tensors.

With a GPU, [`GPBenchmarker`](../api/benchmarkers.md#hgp_lib.benchmarkers.gp_benchmarker.GPBenchmarker) runs each of its `n_jobs` worker processes on the same device, and each one holds its own copy of the training rows.
Keep `n_jobs` small enough for the data to fit in GPU memory.
On Linux, worker processes are forked by default before Python 3.14, and a forked process cannot use CUDA when its parent already did.

## Scoring during training

During training, the backend binds the scoring function to the training rows once, and scores every rule of every generation with it.
Binding computes constants such as the number of positive labels once, and picks the kernel for the dataset (for example the case without positive labels) once, not per rule.
The built-in scorers, [`fast_f1_score`](../api/evaluation.md#hgp_lib.evaluation.scorers.fast_f1_score) and [`fast_accuracy_score`](../api/evaluation.md#hgp_lib.evaluation.scorers.fast_accuracy_score), get dedicated kernels in both backends.
Validation rows are bound the same way, once, with the scoring function of the training population.

## Scorer optimization

Training and validation rows with the same features and label can be merged into one row with an integer sample weight.
Rules are then evaluated on fewer rows, and the counts are exact, so the scores are those of the original rows.

`optimize_scorer` in [`BooleanGPConfig`](../api/configs.md#hgp_lib.configs.boolean_gp_config.BooleanGPConfig) decides when rows may be merged:

- `None` (default): for the built-in scorers, never for a custom `score_fn`.
- `True`: also for a custom `score_fn`, which must then accept `sample_weight`. If it does not, a `ValueError` explains how to fix it.
- `False`: never.

A custom scorer that supports sample weights must give the same score for a row with weight `k` as for `k` copies of that row, like most scikit-learn metrics:

```python
from sklearn.metrics import balanced_accuracy_score

gp_config = BooleanGPConfig(score_fn=balanced_accuracy_score, optimize_scorer=True)
```

## Custom scorers

A scoring function takes `(y_true, y_pred)`, and `sample_weight` when rows are merged, and returns a finite float.
It never returns NaN: selection and best-rule tracking compare scores, and every comparison with NaN is false.
With [`TorchBackend`](../api/evaluation.md#hgp_lib.evaluation.torch.backend.TorchBackend), the arguments are tensors.

A scoring function can also have a `batched` method, which scores a 2-D stack of predictions, one row per rule.
Backends with `batched=True` call it once per batch instead of calling the function once per rule:

```python
import numpy as np


class Recall:
    def __call__(self, y_true, y_pred, sample_weight=None):
        return self.batched(y_true, y_pred[None], sample_weight)[0]

    def batched(self, y_true, y_preds, sample_weight=None):
        weights = np.ones(len(y_true)) if sample_weight is None else sample_weight
        positives = weights @ y_true
        if positives == 0:
            return np.ones(len(y_preds))
        return (y_preds & y_true) @ weights / positives


BooleanGPConfig(score_fn=Recall(), backend=NumpyBackend(batched=True))
```

With `optimize_scorer=True`, both the function and its `batched` method must accept `sample_weight`; otherwise binding raises a `ValueError`.
