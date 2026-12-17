"""Helpers shared by the test modules: random rules, data, custom scorers and devices."""

import numpy as np

from hgp_lib.evaluation import fast_accuracy_score
from hgp_lib.rules import And, Literal, Or, Rule


def reference_evaluate(rule: Rule, data: np.ndarray) -> np.ndarray:
    """Straightforward evaluation, independent of the backend's algorithms."""
    if isinstance(rule, Literal):
        result = data[:, rule.value].copy()
    else:
        children = [reference_evaluate(subrule, data) for subrule in rule.subrules]
        reduce = np.logical_and if isinstance(rule, And) else np.logical_or
        result = reduce.reduce(children)
    return ~result if rule.negated else result


def random_rule(
    rng: np.random.Generator,
    num_features: int,
    depth: int,
    max_children: int = 4,
    negation: float = 0.5,
) -> Rule:
    """
    A random rule of at most ``depth`` operator levels. Operators have 2 to
    ``max_children`` children and are negated with probability ``negation``; literals
    are negated with probability 0.5.
    """
    if depth == 0 or rng.random() < 0.3:
        return Literal(
            value=int(rng.integers(num_features)), negated=bool(rng.random() < 0.5)
        )
    operator = And if rng.random() < 0.5 else Or
    count = rng.integers(2, max_children + 1)
    children = [
        random_rule(rng, num_features, depth - 1, max_children, negation)
        for _ in range(count)
    ]
    return operator(
        children, negated=bool(rng.random() < negation), copy_subrules=False
    )


def duplicated_data(
    rng: np.random.Generator, num_unique: int, num_rows: int, num_features: int
):
    """Rows drawn from a few unique rows, so merging has something to merge."""
    base = rng.integers(0, 2, size=(num_unique, num_features)).astype(bool)
    base_labels = rng.integers(0, 2, size=num_unique).astype(bool)
    pick = rng.integers(0, num_unique, size=num_rows)
    return base[pick], base_labels[pick]


def custom_weighted_f1(y_true, y_pred, sample_weight=None):
    """A custom scorer written only with operations NumPy arrays and tensors share."""
    if sample_weight is None:
        tp = float((y_true & y_pred).sum())
        predicted = float(y_pred.sum())
        positives = float(y_true.sum())
    else:
        tp = float((sample_weight * (y_true & y_pred)).sum())
        predicted = float((sample_weight * y_pred).sum())
        positives = float((sample_weight * y_true).sum())
    if positives == 0:
        return 1.0 if predicted == 0 else 0.0
    return 2 * tp / (predicted + positives)


def custom_plain_accuracy(y_true, y_pred):
    """A custom scorer without ``sample_weight``."""
    return fast_accuracy_score(y_true, y_pred)


class BatchedF1:
    """A custom scorer with a ``batched`` method, counting how it is called."""

    def __init__(self):
        self.calls = 0
        self.batched_calls = 0

    def __call__(self, y_true, y_pred, sample_weight=None):
        self.calls += 1
        return custom_weighted_f1(y_true, y_pred, sample_weight)

    def batched(self, y_true, y_preds, sample_weight=None):
        self.batched_calls += 1
        return [custom_weighted_f1(y_true, y_pred, sample_weight) for y_pred in y_preds]


def torch_devices() -> list[str]:
    """The PyTorch devices of this machine. Requires PyTorch."""
    import torch

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices
