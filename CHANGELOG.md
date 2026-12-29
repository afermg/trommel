# Changelog

## 0.3.0 — 2026-12-28

- Add independent `FastSpherize` and cached-eigendecomposition `LegacySpherize`
  implementations, with explicit historical semantics and numeric export.
- Add cohort cleanup helpers `OnControls`, `TVN` and optional GPU `Harmony`.

## 0.2.0 — 2026-12-16

Breaking redesign from independent cleanup to reference-aware processing.

- Move development and releases from `broadinstitute/monorepo` to `afermg/trommel`.
- Add standalone CI and protected-environment PyPI trusted publishing.
- Remove `trommel.core.basic_cleanup` and the old internal cleanup helpers.
- Introduce `Pipeline.fit_reference`, `Reference.transform`, and numeric save/load.
- Require explicit feature names instead of dtype-based metadata inference.
- Separate reference-fitted transformations, dataset-local recipes and joint-only steps.
- Add frozen feature selection, deterministic reference INT, original estimator
  adapters (PCA, StandardScaler, Spherize), and prefit estimator capture.
- Add local plate/control MAD and caller-registered local operations; no plate
  statistics or executable callbacks are stored in reference artifacts.
- Reject unsupported joint transforms and fail on invalid feature schemas/state.
- Replace DuckDB/PyArrow dependencies with SciPy/scikit-learn; keep NumPy/Polars.
- Remove the Python <3.12 restriction; require Python >=3.10.

### Migrating from 0.1.x

There is deliberately no implicit equivalent of `basic_cleanup`. Declare the
processing sequence, numeric features, reference selection and local control
policy explicitly. Keep 0.1.x pinned to reproduce its outputs. The new API neither
reproduces the old cleanup's numerical behavior nor silently fixes old results.

Start with `SelectFeatures` and explicit `PlateMAD`, then add the transformations
required by your recipe. Use `LocalStep` for row QC and original local corrections.
Fit a reference once, save it, and load it for subsequent compatible datasets.
Do not add Harmony as a saved pointwise transform; choose a separate joint-fit
or validated reference-alignment workflow.
