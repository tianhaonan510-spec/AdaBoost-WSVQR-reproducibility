# Data provenance

The formal real-data experiments use the three `*_official.csv` files in
`data/raw/`. Their dimensions and SHA-256 digests are recorded in
`official_data_manifest.csv`.

## Bone Density

- File: `bone_official.csv`
- Source recorded during the audit: Stanford ESL `bone.data`
- Rows: 485
- Columns: subject identifier, age, gender, and spinal bone mineral density
- Predictors: age and gender
- Response: spinal bone mineral density
- Split rule: grouped by subject identifier

## Motorcycle

- File: `mcycle_official.csv`
- Source recorded during the audit: `mcycle` from MASS 7.3-66
- Rows: 133
- Predictor: time
- Response: head acceleration

## Engel

- File: `engel_official.csv`
- Source recorded during the audit: `engel` from quantreg 6.1
- Rows: 235
- Predictor: household income
- Response: food expenditure

## Integrity verification

Run:

```bash
uv run audit-public-results
```

The audit recalculates the SHA-256 digest of every official CSV and compares it
with `data/raw/official_data_manifest.csv`.

Only the three official CSV files and their manifest are included in the
public package. Earlier local copies and legacy-format data are not included.
