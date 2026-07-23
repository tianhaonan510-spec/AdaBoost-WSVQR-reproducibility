# Reproducibility package for Ada-WSVQR and Ada-TSVQR

This repository contains the Python implementation, verified benchmark data,
and final numerical results for the manuscript **“AdaBoost-Enhanced Integrated
Learning Framework for Weighted Support Vector Quantile Regression.”**

## Contents

- `src/paper_experiment_reproduction/`: model implementations, formal
  experiment drivers, consistency audits, table generation, and figure
  generation;
- `data/raw/`: the verified Bone Density, Motorcycle, and Engel data sets;
- `data/raw/official_data_manifest.csv`: source, dimensions, and SHA-256 digest
  of each official data file;
- `results/synthetic/`: detailed and summarized results for the six Type A/B
  simulation designs;
- `results/real_data/`: detailed and summarized results for the three benchmark
  data sets;
- `results/figures/`: the final PDF and PNG figures generated from the reported
  results;
- `results/final_consistency_audit.json`: audit report for the paper-ready
  numerical results;
- `docs/EXPERIMENT_PROTOCOL.md`: experimental design and model-selection
  protocol;
- `docs/DATA.md`: data provenance and response/predictor definitions.

The final experiments compare eight methods:
`epsilon-SVQR`, `Online-SVQR-incremental`, `LPQR-local-linear`, `SVQR`,
`SVWQR`, `Ada-WSVQR`, `TSVQR`, and `Ada-TSVQR`.

## Environment

The recorded environment uses Python 3.14 and the dependencies locked in
`uv.lock`. With [uv](https://docs.astral.sh/uv/) installed, create the
environment from the repository root:

```bash
uv sync --frozen
```

No MATLAB installation is required.

## Verify the archived results

The following command checks the dimensions, keys, repetition counts, method
names, finite metrics, coverage-error identity, summary consistency, and
official-data hashes of the files included in this repository:

```bash
uv run audit-public-results
```

The expected final line is:

```text
Public result audit: PASS
```

## Full experiment workflow

The complete 20-repeat grid searches are computationally intensive. The
commands below are resumable where checkpoints are used.

### Type A/B simulations

```bash
uv run run-tuned-type-ab \
  --repeats 20 --cv-folds 3 --workers 8 \
  --output results/reference_type_ab/formal_20repeats_3fold.csv

uv run run-online-lpqr-formal --start-repeat 1 --end-repeat 20 --workers 8
uv run run-baseline-formal --start-repeat 1 --end-repeat 20 --workers 8
uv run run-synthetic-twin-corrected --through-repeat 20 --workers 8
uv run merge-synthetic-corrected
```

### Real-data experiments

```bash
uv run run-real-data-formal --through-repeat 20
uv run summarize-real-data
uv run run-real-data-twin-corrected --through-repeat 20
uv run merge-real-data-corrected

uv run summarize-real-data \
  --source results/real_data/formal_corrected_20repeats.csv \
  --formal results/real_data/formal_corrected_20repeats.csv \
  --summary results/real_data/formal_corrected_20repeats_summary.csv \
  --tables results/real_data/formal_corrected_20repeats_tables.tex
```

After both workflows have completed, the internal provenance audit can be run
with:

```bash
uv run audit-final-results
```

## Reproducibility conventions

- All hyperparameters are selected using three-fold cross-validation within
  the training data only.
- The selection criterion is mean validation quantile Risk.
- All eight methods share the same generated data or outer train/test split
  within each matched repetition.
- Simulations use seeds determined by the repetition and design.
- Real-data splits use deterministic split seeds. Bone Density is split by
  subject identifier.
- Standardization parameters are estimated from the training portion only.
- Ada-WSVQR and Ada-TSVQR use five boosting rounds.
- GPQR is not included in the final experiment because the simulation designs
  and benchmark data do not define a group structure for a group penalty.

## Reported criteria

For simulations, the formal tables report empirical quantile Risk,
true-quantile \(\mathrm{Risk}_Q\), and true-quantile
\(\mathrm{RMSE}_Q\). For real data, they report empirical quantile Risk,
coverage probability \(p_\tau\), and absolute coverage error
\(E_\tau=|p_\tau-\tau|\).

## License

A license has not yet been selected. Add the license approved by the authors
before making the repository public.
