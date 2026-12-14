# Top-k cross-controller transfer sweep

Selection uses repetitions 0–3; evaluation uses disjoint repetitions 4–7.
Curves cover every k from 1 to 100. Highlighted intervals are descriptive
sensitivity intervals because top-k sets are nested, not independent tests.

## Highlighted intent correctness (%)

| k | Selector | MAP eval. | QMDP eval. |
|---:|---|---:|---:|
| 1 | J_{\mathrm{obs}}-selected | 82.1 [67.9, 96.4] | 82.1 [67.9, 96.4] |
| 1 | MAP-selected | 96.4 [89.3, 100.0] | 96.4 [89.3, 100.0] |
| 1 | QMDP-selected | 96.4 [89.3, 100.0] | 92.9 [82.1, 100.0] |
| 5 | J_{\mathrm{obs}}-selected | 90.0 [80.7, 97.1] | 89.3 [80.7, 96.4] |
| 5 | MAP-selected | 96.4 [91.4, 100.0] | 94.3 [88.6, 98.6] |
| 5 | QMDP-selected | 94.3 [87.1, 99.3] | 92.1 [84.3, 97.9] |
| 10 | J_{\mathrm{obs}}-selected | 88.2 [81.4, 93.9] | 87.1 [80.4, 93.2] |
| 10 | MAP-selected | 95.0 [90.0, 98.6] | 92.5 [87.5, 96.8] |
| 10 | QMDP-selected | 93.6 [88.6, 97.5] | 91.1 [85.0, 96.1] |
| 25 | J_{\mathrm{obs}}-selected | 89.9 [85.7, 93.4] | 88.1 [84.0, 91.9] |
| 25 | MAP-selected | 91.1 [87.3, 94.6] | 89.1 [85.1, 92.7] |
| 25 | QMDP-selected | 90.4 [86.6, 93.7] | 88.6 [84.7, 92.0] |
| 100 | J_{\mathrm{obs}}-selected | 88.3 [86.2, 90.3] | 85.6 [83.4, 87.6] |
| 100 | MAP-selected | 88.3 [86.2, 90.3] | 85.6 [83.5, 87.7] |
| 100 | QMDP-selected | 88.3 [86.2, 90.3] | 85.6 [83.5, 87.7] |

## Highlighted failure-capped FCC time (s)

| k | Selector | MAP eval. | QMDP eval. |
|---:|---|---:|---:|
| 1 | J_{\mathrm{obs}}-selected | 3.54 [1.33, 6.66] | 3.54 [1.35, 6.66] |
| 1 | MAP-selected | 4.79 [2.96, 7.20] | 5.01 [3.13, 7.41] |
| 1 | QMDP-selected | 2.63 [1.19, 5.03] | 3.55 [1.29, 6.63] |
| 5 | J_{\mathrm{obs}}-selected | 3.52 [1.81, 5.84] | 3.83 [2.06, 6.13] |
| 5 | MAP-selected | 2.99 [1.73, 4.61] | 3.54 [2.05, 5.35] |
| 5 | QMDP-selected | 3.57 [2.13, 5.50] | 4.18 [2.58, 6.19] |
| 10 | J_{\mathrm{obs}}-selected | 4.33 [2.84, 6.09] | 4.75 [3.13, 6.59] |
| 10 | MAP-selected | 3.43 [2.42, 4.65] | 3.85 [2.74, 5.12] |
| 10 | QMDP-selected | 3.72 [2.51, 5.18] | 4.28 [2.87, 5.97] |
| 25 | J_{\mathrm{obs}}-selected | 4.34 [3.39, 5.46] | 4.78 [3.76, 5.92] |
| 25 | MAP-selected | 4.12 [3.29, 5.04] | 4.50 [3.61, 5.51] |
| 25 | QMDP-selected | 4.18 [3.34, 5.14] | 4.49 [3.60, 5.47] |
| 100 | J_{\mathrm{obs}}-selected | 5.20 [4.71, 5.74] | 5.76 [5.21, 6.32] |
| 100 | MAP-selected | 5.20 [4.69, 5.73] | 5.76 [5.21, 6.31] |
| 100 | QMDP-selected | 5.20 [4.70, 5.74] | 5.76 [5.21, 6.31] |

## MAP–QMDP top-k overlap

| k | Shared layouts | Overlap fraction | Random expectation |
|---:|---:|---:|---:|
| 1 | 0 | 0.00 | 0.01 |
| 5 | 3 | 0.60 | 0.05 |
| 10 | 7 | 0.70 | 0.10 |
| 25 | 18 | 0.72 | 0.25 |
| 100 | 100 | 1.00 | 1.00 |
