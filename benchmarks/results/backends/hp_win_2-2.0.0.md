# hgp-lib backend report: hp_win_2, 2.0.0

Times are medians. Each scenario's result must be the same for every backend.

## Summary

| Rank | Backend | Time vs fastest (geometric mean) | Worst scenario | Fastest in |
| ---: | --- | ---: | ---: | ---: |
| 1 | `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | x1.07 | x1.65 | 8 / 17 |
| 2 | `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | x1.09 | x1.58 | 7 / 17 |
| 3 | `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | x1.15 | x1.48 | 0 / 17 |
| 4 | `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | x1.18 | x1.68 | 1 / 17 |
| 5 | `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | x2.07 | x3.55 | 1 / 17 |
| 6 | `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | x2.15 | x3.13 | 0 / 17 |
| 7 | `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | x3.48 | x30.39 | 0 / 17 |
| 8 | `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | x3.48 | x29.37 | 0 / 17 |
| 9 | `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | x3.50 | x34.96 | 0 / 17 |
| 10 | `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | x3.58 | x34.58 | 0 / 17 |
| 11 | `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | x3.93 | x37.63 | 0 / 17 |
| 12 | `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | x3.95 | x36.91 | 0 / 17 |
| 13 | `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | x9.13 | x18.25 | 0 / 17 |
| 14 | `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | x9.21 | x18.11 | 0 / 17 |
| 15 | `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | x11.33 | x23.82 | 0 / 17 |
| 16 | `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | x11.43 | x24.40 | 0 / 17 |
| 17 | `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | x18.13 | x50.96 | 0 / 17 |
| 18 | `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | x19.47 | x50.19 | 0 / 17 |

## population_scoring.banknote_authentication

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 16.67 ms | x1.00 | 0.858563 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 16.95 ms | x1.02 | 0.858563 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 18.04 ms | x1.08 | 0.858563 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 19.17 ms | x1.15 | 0.858563 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 19.40 ms | x1.16 | 0.858563 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 20.84 ms | x1.25 | 0.858563 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 20.90 ms | x1.25 | 0.858563 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 22.49 ms | x1.35 | 0.858563 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 44.29 ms | x2.66 | 0.858563 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 46.49 ms | x2.79 | 0.858563 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 50.98 ms | x3.06 | 0.858563 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 52.21 ms | x3.13 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 117.03 ms | x7.02 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 138.09 ms | x8.28 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 150.04 ms | x9.00 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 165.23 ms | x9.91 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 257.65 ms | x15.46 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 260.32 ms | x15.62 | 0.858563 |

## population_scoring.banknote_authentication.x10_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 31.39 ms | x1.00 | 0.858563 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 34.10 ms | x1.09 | 0.858563 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 40.85 ms | x1.30 | 0.858563 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 44.76 ms | x1.43 | 0.858563 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 83.86 ms | x2.67 | 0.858563 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 91.11 ms | x2.90 | 0.858563 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 138.97 ms | x4.43 | 0.858563 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 148.53 ms | x4.73 | 0.858563 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 172.69 ms | x5.50 | 0.858563 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 183.29 ms | x5.84 | 0.858563 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 187.04 ms | x5.96 | 0.858563 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 196.45 ms | x6.26 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 430.86 ms | x13.73 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 553.26 ms | x17.63 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 572.69 ms | x18.25 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 659.30 ms | x21.00 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 1.34 s | x42.61 | 0.858563 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 1.38 s | x43.96 | 0.858563 |

## population_scoring.breast_cancer

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 29.06 ms | x1.00 | 0.925490 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 30.99 ms | x1.07 | 0.925490 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 31.94 ms | x1.10 | 0.925490 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 33.61 ms | x1.16 | 0.925490 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 42.38 ms | x1.46 | 0.925490 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 44.06 ms | x1.52 | 0.925490 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 44.31 ms | x1.52 | 0.925490 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 45.97 ms | x1.58 | 0.925490 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 62.80 ms | x2.16 | 0.925490 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 64.57 ms | x2.22 | 0.925490 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 73.19 ms | x2.52 | 0.925490 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 73.96 ms | x2.54 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 245.56 ms | x8.45 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 291.27 ms | x10.02 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 299.39 ms | x10.30 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 354.95 ms | x12.21 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 395.51 ms | x13.61 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 407.77 ms | x14.03 | 0.925490 |

## population_scoring.breast_cancer.x10_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 39.92 ms | x1.00 | 0.925490 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 42.83 ms | x1.07 | 0.925490 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 47.68 ms | x1.19 | 0.925490 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 49.12 ms | x1.23 | 0.925490 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 84.42 ms | x2.11 | 0.925490 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 87.72 ms | x2.20 | 0.925490 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 208.84 ms | x5.23 | 0.925490 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 217.57 ms | x5.45 | 0.925490 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 224.91 ms | x5.63 | 0.925490 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 232.01 ms | x5.81 | 0.925490 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 238.09 ms | x5.96 | 0.925490 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 262.89 ms | x6.58 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 444.26 ms | x11.13 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 535.21 ms | x13.41 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 575.00 ms | x14.40 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 677.12 ms | x16.96 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 1.08 s | x27.13 | 0.925490 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 1.10 s | x27.61 | 0.925490 |

## population_scoring.diabetes

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 17.31 ms | x1.00 | 0.646661 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 19.26 ms | x1.11 | 0.646661 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 19.68 ms | x1.14 | 0.646661 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 21.88 ms | x1.26 | 0.646661 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 25.47 ms | x1.47 | 0.646661 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 26.26 ms | x1.52 | 0.646661 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 28.26 ms | x1.63 | 0.646661 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 28.55 ms | x1.65 | 0.646661 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 40.15 ms | x2.32 | 0.646661 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 43.48 ms | x2.51 | 0.646661 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 43.73 ms | x2.53 | 0.646661 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 46.68 ms | x2.70 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 139.05 ms | x8.03 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 146.84 ms | x8.48 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 169.26 ms | x9.78 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 177.52 ms | x10.26 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 251.94 ms | x14.56 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 285.68 ms | x16.51 | 0.646661 |

## population_scoring.diabetes.x10_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 24.49 ms | x1.00 | 0.646661 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 25.53 ms | x1.04 | 0.646661 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 27.70 ms | x1.13 | 0.646661 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 32.04 ms | x1.31 | 0.646661 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 56.44 ms | x2.30 | 0.646661 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 59.59 ms | x2.43 | 0.646661 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 100.18 ms | x4.09 | 0.646661 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 102.29 ms | x4.18 | 0.646661 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 112.45 ms | x4.59 | 0.646661 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 113.07 ms | x4.62 | 0.646661 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 122.51 ms | x5.00 | 0.646661 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 123.32 ms | x5.04 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 298.18 ms | x12.18 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 310.02 ms | x12.66 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 399.41 ms | x16.31 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 448.08 ms | x18.30 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 870.99 ms | x35.56 | 0.646661 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 980.19 ms | x40.02 | 0.646661 |

## population_scoring.ionosphere

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 13.09 ms | x1.00 | 0.909193 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 14.09 ms | x1.08 | 0.909193 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 15.71 ms | x1.20 | 0.909193 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 15.94 ms | x1.22 | 0.909193 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 17.92 ms | x1.37 | 0.909193 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 18.72 ms | x1.43 | 0.909193 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 19.25 ms | x1.47 | 0.909193 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 21.21 ms | x1.62 | 0.909193 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 23.13 ms | x1.77 | 0.909193 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 25.23 ms | x1.93 | 0.909193 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 26.81 ms | x2.05 | 0.909193 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 27.84 ms | x2.13 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 106.02 ms | x8.10 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 123.11 ms | x9.40 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 124.56 ms | x9.51 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 134.57 ms | x10.28 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 150.60 ms | x11.50 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 156.36 ms | x11.94 | 0.909193 |

## population_scoring.ionosphere.x10_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 18.81 ms | x1.00 | 0.909193 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 19.81 ms | x1.05 | 0.909193 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 20.82 ms | x1.11 | 0.909193 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 21.68 ms | x1.15 | 0.909193 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 34.08 ms | x1.81 | 0.909193 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 46.73 ms | x2.48 | 0.909193 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 81.66 ms | x4.34 | 0.909193 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 83.24 ms | x4.42 | 0.909193 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 83.30 ms | x4.43 | 0.909193 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 84.40 ms | x4.49 | 0.909193 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 85.23 ms | x4.53 | 0.909193 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 91.97 ms | x4.89 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 188.42 ms | x10.02 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 231.70 ms | x12.32 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 242.13 ms | x12.87 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 275.70 ms | x14.65 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 318.25 ms | x16.92 | 0.909193 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 338.00 ms | x17.97 | 0.909193 |

## population_scoring.spambase

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 30.57 ms | x1.00 | 0.798644 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 31.58 ms | x1.03 | 0.798644 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 32.85 ms | x1.07 | 0.798644 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 33.23 ms | x1.09 | 0.798644 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 41.74 ms | x1.37 | 0.798644 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 42.51 ms | x1.39 | 0.798644 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 113.75 ms | x3.72 | 0.798644 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 116.97 ms | x3.83 | 0.798644 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 119.38 ms | x3.91 | 0.798644 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 121.34 ms | x3.97 | 0.798644 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 124.93 ms | x4.09 | 0.798644 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 133.84 ms | x4.38 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 272.18 ms | x8.90 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 364.17 ms | x11.91 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 393.27 ms | x12.86 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 414.51 ms | x13.56 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 439.89 ms | x14.39 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 496.55 ms | x16.24 | 0.798644 |

## population_scoring.spambase.x10_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 67.07 ms | x1.00 | 0.798644 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 76.22 ms | x1.14 | 0.798644 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 105.95 ms | x1.58 | 0.798644 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 112.72 ms | x1.68 | 0.798644 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 193.63 ms | x2.89 | 0.798644 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 237.82 ms | x3.55 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 1.12 s | x16.76 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 1.21 s | x18.11 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 1.52 s | x22.62 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 1.54 s | x22.94 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 1.89 s | x28.17 | 0.798644 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 1.95 s | x29.03 | 0.798644 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 1.97 s | x29.37 | 0.798644 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 2.04 s | x30.39 | 0.798644 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 2.32 s | x34.58 | 0.798644 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 2.34 s | x34.96 | 0.798644 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 2.48 s | x36.91 | 0.798644 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 2.52 s | x37.63 | 0.798644 |

## predict.100_literals.10_000_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 189.66 ms | x1.00 | 0.563127 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 193.86 ms | x1.02 | 0.563127 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 196.04 ms | x1.03 | 0.563127 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 203.12 ms | x1.07 | 0.563127 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 257.78 ms | x1.36 | 0.563127 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 259.16 ms | x1.37 | 0.563127 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 267.72 ms | x1.41 | 0.563127 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 272.85 ms | x1.44 | 0.563127 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 277.75 ms | x1.46 | 0.563127 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 280.56 ms | x1.48 | 0.563127 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 283.00 ms | x1.49 | 0.563127 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 312.60 ms | x1.65 | 0.563127 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 464.59 ms | x2.45 | 0.563127 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 465.88 ms | x2.46 | 0.563127 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 638.69 ms | x3.37 | 0.563127 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 651.33 ms | x3.43 | 0.563127 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 1.23 s | x6.47 | 0.563127 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 1.24 s | x6.53 | 0.563127 |

## random_rule_scoring.100_literals.1_000_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 17.41 ms | x1.00 | 0.406724 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 17.51 ms | x1.01 | 0.406724 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 18.88 ms | x1.08 | 0.406724 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 19.09 ms | x1.10 | 0.406724 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 38.29 ms | x2.20 | 0.406724 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 38.50 ms | x2.21 | 0.406724 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 38.52 ms | x2.21 | 0.406724 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 38.66 ms | x2.22 | 0.406724 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 43.77 ms | x2.51 | 0.406724 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 44.34 ms | x2.55 | 0.406724 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 53.01 ms | x3.05 | 0.406724 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 53.57 ms | x3.08 | 0.406724 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 132.61 ms | x7.62 | 0.406724 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 163.34 ms | x9.38 | 0.406724 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 165.86 ms | x9.53 | 0.406724 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 204.18 ms | x11.73 | 0.406724 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 350.54 ms | x20.14 | 0.406724 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 371.66 ms | x21.35 | 0.406724 |

## random_rule_scoring.100_literals.10_000_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 25.16 ms | x1.00 | 0.415333 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 26.82 ms | x1.07 | 0.415333 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 28.27 ms | x1.12 | 0.415333 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 29.84 ms | x1.19 | 0.415333 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 61.96 ms | x2.46 | 0.415333 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 69.43 ms | x2.76 | 0.415333 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 186.85 ms | x7.43 | 0.415333 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 195.86 ms | x7.78 | 0.415333 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 250.86 ms | x9.97 | 0.415333 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 255.30 ms | x10.15 | 0.415333 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 257.09 ms | x10.22 | 0.415333 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 265.21 ms | x10.54 | 0.415333 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 411.12 ms | x16.34 | 0.415333 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 432.39 ms | x17.18 | 0.415333 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 599.46 ms | x23.82 | 0.415333 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 614.05 ms | x24.40 | 0.415333 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 1.26 s | x50.19 | 0.415333 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 1.28 s | x50.96 | 0.415333 |

## random_rule_scoring.1_000_literals.1_000_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 167.34 ms | x1.00 | 0.317348 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 171.06 ms | x1.02 | 0.317348 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 173.64 ms | x1.04 | 0.317348 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 186.70 ms | x1.12 | 0.317348 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 422.22 ms | x2.52 | 0.317348 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 427.53 ms | x2.55 | 0.317348 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 478.40 ms | x2.86 | 0.317348 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 481.66 ms | x2.88 | 0.317348 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 484.30 ms | x2.89 | 0.317348 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 487.62 ms | x2.91 | 0.317348 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 595.31 ms | x3.56 | 0.317348 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 620.90 ms | x3.71 | 0.317348 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 1.31 s | x7.81 | 0.317348 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 1.31 s | x7.84 | 0.317348 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 1.60 s | x9.54 | 0.317348 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 1.60 s | x9.57 | 0.317348 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 3.76 s | x22.44 | 0.317348 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 4.05 s | x24.21 | 0.317348 |

## random_rule_scoring.1_000_literals.10_000_rows

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 277.14 ms | x1.00 | 0.325047 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 282.19 ms | x1.02 | 0.325047 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 299.50 ms | x1.08 | 0.325047 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 303.97 ms | x1.10 | 0.325047 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 630.14 ms | x2.27 | 0.325047 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 637.61 ms | x2.30 | 0.325047 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 4.09 s | x14.77 | 0.325047 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 4.10 s | x14.81 | 0.325047 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 4.75 s | x17.15 | 0.325047 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 4.85 s | x17.48 | 0.325047 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 5.24 s | x18.91 | 0.325047 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 5.30 s | x19.11 | 0.325047 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 5.75 s | x20.73 | 0.325047 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 5.75 s | x20.76 | 0.325047 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 5.84 s | x21.06 | 0.325047 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 6.13 s | x22.14 | 0.325047 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 12.79 s | x46.15 | 0.325047 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 13.07 s | x47.16 | 0.325047 |

## training.breast_cancer.100_generations

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 515.36 ms | x1.00 | 0.967410 |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 533.19 ms | x1.03 | 0.967410 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 539.74 ms | x1.05 | 0.967410 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 574.76 ms | x1.12 | 0.967410 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 628.97 ms | x1.22 | 0.967410 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 658.64 ms | x1.28 | 0.967410 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 676.40 ms | x1.31 | 0.967410 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 681.72 ms | x1.32 | 0.967410 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 722.28 ms | x1.40 | 0.967410 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 738.52 ms | x1.43 | 0.967410 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 747.55 ms | x1.45 | 0.967410 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 765.00 ms | x1.48 | 0.967410 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 1.99 s | x3.86 | 0.967410 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 2.10 s | x4.07 | 0.967410 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 2.21 s | x4.29 | 0.967410 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 2.23 s | x4.33 | 0.967410 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 2.35 s | x4.56 | 0.967410 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 3.01 s | x5.84 | 0.967410 |

## training.spambase.100_generations

| Backend | Time | vs fastest | Result |
| --- | ---: | ---: | ---: |
| `NumpyBackend(order='F', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 807.79 ms | x1.00 | 0.843397 |
| `NumpyBackend(order='F', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 811.40 ms | x1.00 | 0.843397 |
| `NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype='float32') (default)` | 872.91 ms | x1.08 | 0.843397 |
| `NumpyBackend(order='F', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 914.76 ms | x1.13 | 0.843397 |
| `NumpyBackend(order='F', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 1.16 s | x1.44 | 0.843397 |
| `NumpyBackend(order='F', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 1.27 s | x1.57 | 0.843397 |
| `NumpyBackend(order='C', evaluation='fused', batched=True, batch_size=None, dtype='float32')` | 1.56 s | x1.93 | 0.843397 |
| `NumpyBackend(order='C', evaluation='inplace', batched=True, batch_size=None, dtype='float32')` | 1.61 s | x1.99 | 0.843397 |
| `NumpyBackend(order='C', evaluation='inplace', batched=False, batch_size=None, dtype='float32')` | 1.63 s | x2.02 | 0.843397 |
| `NumpyBackend(order='C', evaluation='fused', batched=False, batch_size=None, dtype='float32')` | 1.64 s | x2.03 | 0.843397 |
| `NumpyBackend(order='C', evaluation='block', batched=True, batch_size=None, dtype='float32')` | 1.71 s | x2.12 | 0.843397 |
| `NumpyBackend(order='C', evaluation='block', batched=False, batch_size=None, dtype='float32')` | 1.71 s | x2.12 | 0.843397 |
| `TorchBackend(device='cpu', evaluation='fused', batched=True, batch_size=None, dtype='torch.float32')` | 3.48 s | x4.30 | 0.843397 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=True, batch_size=None, dtype='torch.float32')` | 3.67 s | x4.55 | 0.843397 |
| `TorchBackend(device='cpu', evaluation='fused', batched=False, batch_size=None, dtype='torch.float32') (default)` | 4.93 s | x6.10 | 0.843397 |
| `TorchBackend(device='cpu', evaluation='inplace', batched=False, batch_size=None, dtype='torch.float32')` | 5.21 s | x6.45 | 0.843397 |
| `TorchBackend(device='cpu', evaluation='block', batched=True, batch_size=None, dtype='torch.float32')` | 7.68 s | x9.51 | 0.843397 |
| `TorchBackend(device='cpu', evaluation='block', batched=False, batch_size=None, dtype='torch.float32')` | 9.14 s | x11.32 | 0.843397 |
