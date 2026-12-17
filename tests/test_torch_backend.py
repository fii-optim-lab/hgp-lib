"""
Tests specific to hgp_lib.evaluation.torch. Skipped when PyTorch is not installed.

That the results equal those of `NumpyBackend` (scores, confusion matrices, dataset
operations, subsets, pickling and training) is checked for every option combination by
`check_backend`, in test_backend_conformance.py. The tests here check what it does not:
tensor types and devices, memory sharing, layouts and option validation.
"""

import unittest
import warnings

import numpy as np

from hgp_lib.evaluation import Dataset, fast_f1_score, predict, score
from hgp_lib.rules import Literal, Rule

from helpers import (
    BatchedF1,
    custom_weighted_f1,
    duplicated_data,
    random_rule,
    reference_evaluate,
    torch_devices,
)

try:
    import torch

    from hgp_lib.evaluation.torch import TorchBackend, TorchDataset
    from hgp_lib.evaluation.torch.kernels import count_dtype
    from hgp_lib.evaluation.torch.predict import EVALUATIONS
except ImportError:  # pragma: no cover - only without PyTorch
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestTorchBackend(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.data, self.labels = duplicated_data(rng, 25, 400, 8)
        self.rules = [random_rule(rng, 8, depth=3) for _ in range(60)]
        self.rules += [Literal(value=0), Literal(value=3, negated=True)]

    def backends(self, **options):
        for device in torch_devices():
            for evaluation in EVALUATIONS:
                yield TorchBackend(device=device, evaluation=evaluation, **options)
                yield TorchBackend(
                    device=device, evaluation=evaluation, batched=True, **options
                )
            yield TorchBackend(device=device, batched=True, batch_size=7, **options)

    def test_evaluations_match_reference(self):
        for device in torch_devices():
            data = TorchDataset.from_numpy(
                Dataset(self.data, self.labels), torch.device(device)
            ).data
            for name, evaluate in EVALUATIONS.items():
                for rule in self.rules:
                    with self.subTest(device=device, evaluation=name):
                        np.testing.assert_array_equal(
                            evaluate(rule, data).cpu().numpy(),
                            reference_evaluate(rule, self.data),
                        )

    def test_unsupported_rule_type(self):
        class Xor(Rule):
            pass

        data = torch.ones((2, 2), dtype=torch.bool)
        for evaluate in EVALUATIONS.values():
            with self.assertRaises(TypeError):
                evaluate(Xor([Literal(value=0), Literal(value=1)]), data)

    def test_scores_are_tensors_on_the_device(self):
        dataset = Dataset(self.data, self.labels)
        for backend in self.backends():
            for merge_rows in (True, False):
                with self.subTest(merge=merge_rows, backend=backend):
                    evaluator = backend.bind(dataset, merge_rows=merge_rows)
                    self.assertIsInstance(evaluator.dataset, TorchDataset)
                    self.assertIsInstance(
                        evaluator.subset(np.arange(10)).dataset, TorchDataset
                    )
                    scores = evaluator.score(self.rules)
                    self.assertIsInstance(scores, torch.Tensor)
                    self.assertEqual(scores.device.type, backend.device.type)
                    self.assertEqual(scores.dtype, torch.float32)

    def test_custom_scorers_receive_tensors(self):
        seen = []

        def spy(y_true, y_pred, sample_weight=None):
            seen.append((y_true, y_pred, sample_weight))
            return custom_weighted_f1(y_true, y_pred, sample_weight)

        for backend in self.backends():
            for merge_rows in (True, False):
                seen.clear()
                evaluator = backend.bind(
                    Dataset(self.data, self.labels), spy, merge_rows=merge_rows
                )
                evaluator.score(self.rules)
                for y_true, y_pred, weights in seen:
                    self.assertIsInstance(y_true, torch.Tensor)
                    self.assertIsInstance(y_pred, torch.Tensor)
                    self.assertEqual(y_pred.device.type, backend.device.type)
                    self.assertEqual(weights is not None, merge_rows)

    def test_custom_scorer_with_a_batched_method(self):
        for merge_rows in (True, False):
            scorer = BatchedF1()
            backend = TorchBackend(batched=True, batch_size=7)
            evaluator = backend.bind(
                Dataset(self.data, self.labels), scorer, merge_rows=merge_rows
            )
            evaluator.score(self.rules)
            self.assertEqual((scorer.calls, scorer.batched_calls), (0, 9))

    def test_data_stays_column_major(self):
        rows = np.arange(0, 400, 3)
        columns = np.array([5, 1, 2])
        for device in torch_devices():
            for data in (self.data, np.asfortranarray(self.data)):
                dataset = TorchDataset.from_numpy(
                    Dataset(data, self.labels), torch.device(device)
                )
                merged = dataset.deduplicate()
                for result in (
                    dataset,
                    merged,
                    dataset.take(rows),
                    merged.take(rows),
                    dataset.select_features(columns),
                    dataset.take(rows).select_features(columns).deduplicate(),
                ):
                    # Literals read contiguous columns.
                    self.assertEqual(result.data.stride(0), 1)

    def test_rows_are_not_copied_on_the_cpu(self):
        data = np.asfortranarray(self.data)
        evaluator = TorchBackend().bind(Dataset(data, self.labels))
        self.assertEqual(evaluator.dataset.data.data_ptr(), data.ctypes.data)
        # predict shares the data in any layout.
        for values in (self.data, data):
            tensor = TorchBackend().from_numpy(values)
            self.assertEqual(tensor.data_ptr(), values.ctypes.data)

    def test_predict_returns_tensors_and_numpy(self):
        for backend in self.backends():
            native = backend.predict(self.rules[0], backend.from_numpy(self.data))
            self.assertIsInstance(native, torch.Tensor)
            self.assertEqual(native.device.type, backend.device.type)
            result = predict(self.rules[0], self.data, backend=backend)
            self.assertIsInstance(result, np.ndarray)

    def test_score_function(self):
        rule = Literal(value=0)
        expected = score(rule, self.data, self.labels)
        for backend in self.backends():
            self.assertEqual(
                score(rule, self.data, self.labels, backend=backend), expected
            )

    def test_read_only_inputs_do_not_warn(self):
        data = self.data.copy()
        data.setflags(write=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            TorchBackend().bind(Dataset(data, self.labels))
            TorchBackend().predict(self.rules[0], TorchBackend().from_numpy(data))

    def test_device(self):
        self.assertEqual(TorchBackend().device, torch.device("cpu"))
        self.assertEqual(TorchBackend(), TorchBackend(device="cpu"))
        self.assertEqual(TorchBackend(device=torch.device("cpu")).device.type, "cpu")
        evaluator = TorchBackend().bind(Dataset(self.data, self.labels))
        self.assertEqual(evaluator.dataset.data.device.type, "cpu")
        with self.assertRaises(TypeError):
            TorchBackend(device=0.5)
        with self.assertRaises(RuntimeError):
            TorchBackend(device="not-a-device")

    def test_options_are_validated(self):
        with self.assertRaises(ValueError):
            TorchBackend(evaluation="fast")
        with self.assertRaises(TypeError):
            TorchBackend(batched="yes")
        with self.assertRaises(TypeError):
            TorchBackend(batched=True, batch_size=2.0)
        with self.assertRaises(ValueError):
            TorchBackend(batched=True, batch_size=0)
        with self.assertRaises(ValueError):
            TorchBackend(batch_size=8)
        with self.assertRaises(ValueError):
            TorchBackend(dtype=torch.int32)
        with self.assertRaises(ValueError):
            TorchBackend(dtype="not_a_dtype")
        self.assertEqual(TorchBackend(dtype="float64").dtype, torch.float64)

    @unittest.skipUnless(
        torch is not None and torch.backends.mps.is_available(), "needs MPS"
    )
    def test_mps_has_no_float64(self):
        with self.assertRaises(ValueError):
            TorchBackend(device="mps", dtype=torch.float64)
        with self.assertRaises(ValueError):
            count_dtype(torch.float32, 2**24, torch.device("mps"))

    def test_counts_switch_to_float64_when_float32_is_not_exact(self):
        cpu = torch.device("cpu")
        self.assertEqual(count_dtype(torch.float32, 2**23, cpu), torch.float32)
        self.assertEqual(count_dtype(torch.float32, 2**23 + 1, cpu), torch.float64)
        data = np.array([[True], [True], [False]])
        labels = np.array([True, True, False])
        weights = np.array([2**24, 1, 1])
        evaluator = TorchBackend()._bind(
            Dataset(data, labels, weights), fast_f1_score, True
        )
        self.assertEqual(
            evaluator.confusion_matrix(Literal(value=0)), (2**24 + 1, 0, 0, 1)
        )
        self.assertEqual(evaluator.score([Literal(value=0)]).tolist(), [1.0])

    def test_lazy_export(self):
        from hgp_lib.evaluation import TorchBackend as exported

        self.assertIs(exported, TorchBackend)


if __name__ == "__main__":
    unittest.main()
