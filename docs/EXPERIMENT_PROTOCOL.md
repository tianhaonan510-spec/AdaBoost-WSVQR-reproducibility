# Experiment protocol

## Compared methods

The final comparison contains six benchmark methods and two proposed methods:

1. epsilon-SVQR;
2. Online-SVQR-incremental;
3. LPQR-local-linear;
4. SVQR;
5. WSVQR;
6. TSVQR;
7. Ada-WSVQR;
8. Ada-TSVQR.

Ada-WSVQR and Ada-TSVQR use five boosting rounds.

## Model selection

Hyperparameters are selected by three-fold cross-validation performed only
within each training set. Mean validation quantile Risk is minimized.

- RBF variance for epsilon-SVQR, SVQR, WSVQR, TSVQR, Ada-WSVQR, and
  Ada-TSVQR in the synthetic experiments:
  `{0.25, 0.5, 1, 2, 4}`.
- RBF variance for Online-SVQR in the synthetic experiments:
  `{0.5, 1, 2}`.
- RBF variance for epsilon-SVQR, Online-SVQR, SVQR, WSVQR, and Ada-WSVQR
  in the real-data applications:
  `{2^-4, 2^-3, ..., 2^6}`.
- RBF variance for TSVQR and Ada-TSVQR in the real-data applications:
  `{2^-4, 2^-3, ..., 2^5}`.
- `C` for epsilon-SVQR, SVQR, and WSVQR:
  `{8, 32, 128, 512, 2048}`.
- `C` for Ada-WSVQR:
  `{128, 512, 2048, 8192, 32768}`.
- Effective regularization for TSVQR and Ada-TSVQR:
  `{2^-8, 2^-7, ..., 2^8}`.
- Epsilon ratio:
  `{0.001, 0.01, 0.05, 0.10, 0.20, 0.50}`.
- WSVQR weight parameter:
  `{0, 0.10, 0.50, 1.50, 3, 5}`.
- Online-SVQR:
  `C` in `{32, 128}`, epsilon ratio in `{0.01, 0.10, 0.20}`, and batch size
  in `{50, 100}`.
- LPQR bandwidth ratios for simulations:
  `{0.025, 0.05, 0.10, 0.20, 0.40, 0.80}`.
- LPQR bandwidths for real data:
  `{0.05, 0.10, 0.20, 0.40, 0.80, 1.60}`.

For Ada-TSVQR, probability weights sum to one and the box bounds have the form
`C q_i`. The effective regularization value is therefore multiplied by the
training-fold size to obtain the numerical `C` used in that fold.

## Synthetic data

The six designs are A1--A3 and B1--B3. Each repetition independently generates
400 training and 400 test observations. The quantile levels are 0.10, 0.25,
0.50, 0.75, and 0.90.

Type A uses `x ~ U[-4,4]`, location
`(1-x+2x^2) exp(-x^2/2)`, scale `0.2(1+0.2x)`, and respectively chi-square(3),
chi-square(5), and standard Laplace errors.

Type B uses location and scale functions based on `6 sin(pi/2-x)` and
`3 sin(pi/2-x)`, with `N(0.3,0.6^2)`, `N(0.5,0.8^2)`, and standard Laplace
errors. When the Type B scale is negative, the probability level is reversed
when evaluating the true conditional quantile.

Twenty independent Monte Carlo replications are used. All methods receive the
same generated training and test observations within a replication. The data seed is
`10000 * repetition + design_index`.

## Real data

For each data set, 20 repeated random splits assign 80% of the observations to
training and 20% to testing. All methods use the same observations within each
split. Bone Density is split by
subject identifier to prevent observations from the same subject appearing in
both sets. Standardization parameters are estimated from the training portion
only.

The split seed is `80000 + 100 * repeat + dataset_index`, with zero-based
repeat and data-set indices in the stored result files.

## Formal metrics

Simulation tables contain empirical quantile Risk and true-quantile
`RMSE_Q`. The retained `truth_risk` field in the detailed
CSV is an internal diagnostic and is not a formal reported criterion.

Real-data tables contain empirical quantile Risk, coverage probability
`p_tau`, and absolute coverage error `E_tau = |p_tau - tau|`.

The detailed CSV files also retain diagnostic columns used during the
reproducibility audit. These additional columns are not all reported as formal
evaluation criteria in the manuscript.
