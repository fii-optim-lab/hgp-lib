import warnings
from typing import NamedTuple

import numpy as np
import torch
from numpy import ndarray
from torch import Tensor

from ..dataset import Dataset, take_weighted


def from_numpy(array: ndarray, device: torch.device) -> Tensor:
    """
    A NumPy array as a tensor on ``device``.

    A 1-D array is made contiguous first (a copy only when it is not). A 2-D array keeps
    its layout: on the CPU, the tensor shares memory with it, and on another device the
    copy keeps its strides, so an array in ``"F"`` order gives a tensor with contiguous
    columns. The library never writes to a shared array.

    Args:
        array (ndarray): A 1-D array, or a 2-D array without negative strides.
        device (torch.device): The device of the tensor.

    Returns:
        Tensor: The array on ``device``.
    """
    if array.ndim == 1:
        array = np.ascontiguousarray(array)
    with warnings.catch_warnings():
        # Read-only arrays are shared as they are; the library only reads them.
        warnings.filterwarnings("ignore", "The given NumPy array is not writable")
        tensor = torch.from_numpy(array)
    # Keeps the strides, so column-major data stays column-major on a GPU.
    return tensor.to(device, memory_format=torch.preserve_format)


class TorchDataset(NamedTuple):
    """
    The rows of a `TorchBackend`: the `Dataset` of PyTorch.

    Same attributes and methods as `Dataset`, with tensors on the backend's device.
    ``data`` is column-major: its shape is (rows, features) and each feature column is
    contiguous. Indices passed to `take` and `select_features` are NumPy arrays, as the
    population and sampling strategies draw them.

    Attributes:
        data (Tensor): 2-D boolean tensor, rows are instances and columns are features.
        labels (Tensor): 1-D boolean labels, one per row.
        sample_weight (Tensor | None): 1-D ``int64`` row counts, or ``None``.
            Default: `None`.

    Examples:
        >>> import numpy as np
        >>> import torch
        >>> from hgp_lib.evaluation import Dataset
        >>> from hgp_lib.evaluation.torch import TorchDataset
        >>> data = np.array([[True, False], [True, False], [False, True]])
        >>> dataset = TorchDataset.from_numpy(Dataset(data, np.array([True, True, False])), torch.device("cpu"))
        >>> merged = dataset.deduplicate()
        >>> merged.sample_weight.tolist(), merged.n_rows, merged.n_features
        ([1, 2], 3, 2)
    """

    data: Tensor
    labels: Tensor
    sample_weight: Tensor | None = None

    @classmethod
    def from_numpy(cls, dataset: Dataset, device: torch.device) -> "TorchDataset":
        """Copy a NumPy `Dataset` to ``device`` (on the CPU, the data is shared)."""
        weights = dataset.sample_weight
        return cls(
            # Column-major, so that each feature column is contiguous.
            from_numpy(np.asarray(dataset.data, order="F"), device),
            from_numpy(dataset.labels, device),
            None if weights is None else from_numpy(weights, device),
        )

    def to_numpy(self) -> Dataset:
        """Copy the rows to a NumPy `Dataset`."""
        weights = self.sample_weight
        return Dataset(
            self.data.cpu().numpy(),
            self.labels.cpu().numpy(),
            None if weights is None else weights.cpu().numpy(),
        )

    @property
    def n_rows(self) -> int:
        """Number of original rows: ``len(labels)`` without weights, their sum with weights."""
        if self.sample_weight is None:
            return len(self.labels)
        return int(self.sample_weight.sum())

    @property
    def n_features(self) -> int:
        """Number of feature columns."""
        return self.data.shape[1]

    def deduplicate(self) -> "TorchDataset":
        """
        Merge rows with equal features and label, adding up their weights.

        The rows are merged on the host with `Dataset.deduplicate`, so a temporary host
        copy of the rows exists while merging. Returns the same dataset when there are no
        duplicates.

        Returns:
            TorchDataset: The merged dataset, or ``self``.
        """
        rows = self.to_numpy()
        merged = rows.deduplicate()
        if merged is rows:
            return self
        return TorchDataset.from_numpy(merged, self.data.device)

    def take(self, rows: ndarray) -> "TorchDataset":
        """
        Select original rows, by index in ``range(n_rows)``, as `Dataset.take`.

        Args:
            rows (ndarray): Distinct indices of original rows, in ``range(n_rows)``.

        Returns:
            TorchDataset: The selected rows.
        """
        device = self.data.device
        if self.sample_weight is None:
            index = from_numpy(rows, device)
            return TorchDataset(self.data.T[:, index].T, self.labels[index])
        selected, counts = take_weighted(self.sample_weight.cpu().numpy(), rows)
        index = from_numpy(selected, device)
        return TorchDataset(
            self.data.T[:, index].T,
            self.labels[index],
            None if counts is None else from_numpy(counts, device),
        )

    def select_features(self, columns: ndarray) -> "TorchDataset":
        """
        Keep only the given feature columns, as `Dataset.select_features`.

        Args:
            columns (ndarray): Indices of the columns to keep.

        Returns:
            TorchDataset: The dataset restricted to ``columns``.
        """
        index = from_numpy(columns, self.data.device)
        return TorchDataset(self.data.T[index].T, self.labels, self.sample_weight)
