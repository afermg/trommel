# Trommel

Standalone repository: [afermg/trommel](https://github.com/afermg/trommel).
Originally part of [broadinstitute/monorepo](https://github.com/broadinstitute/monorepo);
development and releases now belong here. The existing BSD-3-Clause license is preserved.

Reference-aware processing for morphological profiles and high-throughput datasets.
Trommel orchestrates transformations; original numerical libraries do the fitting,
and Kotva remains a separate calibration library.

**0.2.0 is a breaking redesign.** The one-shot `trommel.core.basic_cleanup` API is
removed. It discarded fitted state and made feature choices independently on each
dataset. Existing 0.1.x results are not automatically equivalent to the new API.

## Fit once, recompute locally where appropriate

Every step declares its fitting scope:

| Scope | During reference construction | On a query dataset | Saved state |
| --- | --- | --- | --- |
| `reference` | Fit or capture an existing fit | Apply frozen transformation | Numeric state and feature schema |
| `local` | Run on the reference cohort | Recompute on the query cohort | Configuration only, never reference-local statistics |
| `joint` | Reject frozen-reference construction | Not a frozen transform | Requires a separate joint-fit/mapping workflow |

Reference-wide does not mean every row must train a step: sphering can be fitted
on reference controls. Conversely, well-position correction may use many plates
but still estimate effects specific to a local experiment.

## Quick start

```bash
pip install .
```

Run this from the package directory for this unreleased development version.
The following is a **pre-Harmony reference-processing example**, not an assertion
of exact reproduction of published JUMP outputs:

```python
from trommel import FrozenINT, Pipeline, PlateMAD, Reference, SelectFeatures

features = [name for name in reference_profiles.columns
            if name.startswith(("Cells_", "Cytoplasm_", "Nuclei_"))]

pipeline = Pipeline(
    [
        SelectFeatures(features=selected_reference_features),
        PlateMAD(
            by=["Metadata_Source", "Metadata_Plate"],
            controls={"Metadata_JCP2022": ["JCP2022_033924"]},
        ),
        FrozenINT(),
    ],
    features=features,
)
reference = pipeline.fit_reference(
    reference_profiles,
    provenance={"recipe_commit": "YOUR_PINNED_COMMIT", "input_sha256": "YOUR_CHECKSUM"},
)
reference.save("my_reference")

restored = Reference.load("my_reference")
processed_reference = restored.transform(reference_profiles)
processed_query = restored.transform(query_profiles)
```

Inputs are Polars DataFrames. Feature names are explicit and aligned by name;
other columns travel with their rows as metadata. Numeric metadata is not mistaken
for features. Each output places metadata before transformed features. Missing or
non-numeric features, non-finite values, metadata/output-name collisions and
zero plate MAD raise errors rather than silently alter the reference schema.
Use a local QC step before a numeric step to remove invalid rows if appropriate.

`SelectFeatures(selector=callable)` also supports a fitting-time selector with
signature `selector(frame, features) -> ordered_names`. The selector runs only
during reference fitting. Its saved result, not its executable code, is reused.
To reuse JUMP selection, pass the ordered features from its selected intermediate
output, or adapt the pinned original feature-selection implementation.

### Capture original-library fits

```python
from sklearn.decomposition import PCA
from trommel import Estimator, Pipeline

pipeline = Pipeline(
    [Estimator(PCA(n_components=0.98, svd_solver="full"), name="pca")],
    features=features,
)
reference = pipeline.fit_reference(preprocessed_reference)
```

`Estimator` supports sklearn `PCA`, `StandardScaler`, and the original
pycytominer/JUMP `Spherize` interface. Pass your pinned library's spherer instance
with `controls={"Metadata_JCP2022": [...]}` to fit on reference controls. Trommel
does not vendor or substitute a new whitening algorithm. It checks the exported
numeric transformation against the original estimator's `transform` during
reference construction. Unsupported estimator types are rejected.

If processing already produced a fitted estimator, capture it **without refitting**:

```python
pipeline = Pipeline(
    [Estimator(fitted_spherer, prefit=True, name="sphering")],
    features=features,
)
reference = pipeline.fit_reference(profiles_at_sphering_input)
reference.save("sphering_reference")
```

The caller must supply the original input feature order and processing stage.
An estimator alone cannot identify mislabelled features. PCA output columns use
`<step_name>_<component_index>`; use `reference.output_features` downstream.
Fitting clones the supplied estimator; capturing a prefit object copies it.
Estimator parameters and custom configuration must be JSON-compatible.

### Local corrections and QC

`PlateMAD` computes unscaled per-feature median/MAD on each incoming plate group's
controls. With `controls=None`, all rows in each group are used. It requires at
least two controls, rejects zero MAD, and retains no fitted plate statistics.
The grouping keys should uniquely identify plates across sources/batches.

Other original-recipe operations can be provided explicitly:

```python
from trommel import LocalStep

def finite_rows(frame, features):
    import polars as pl
    return frame.filter(pl.all_horizontal([pl.col(name).is_finite() for name in features]))

qc = LocalStep("finite_rows", finite_rows)
```

Local callbacks receive `(frame, features, **parameters)`, may filter/reorder rows,
and must preserve ordered columns. They must compute effects from that input,
not capture old reference statistics in a closure. On reload, explicitly register
the same implementation: `Reference.load(path, local_steps={"finite_rows": finite_rows})`.
Missing callbacks fail immediately; arbitrary code is never loaded from a bundle.
Record callback code revisions in provenance.

## Scientific boundaries

- **INT:** `FrozenINT` stores the full sorted empirical feature distributions,
  not a compact quantile approximation. Ties use midpoint ranks, Blom's constant
  is 3/8, and out-of-range values use finite endpoint ranks. This is an explicit
  frozen-reference extension, not the recipe's stochastic ordinal tie-breaking
  and not a joint INT refit. Artifacts may be large and contain reference values;
  they are not anonymized summaries. Current fitting/application is in-memory.
- **Harmony:** `JointStep("harmony")` rejects frozen export before any step runs.
  This release does not implement joint execution or Harmony query mapping.
  GPU acceleration does not itself provide out-of-sample mapping.
- **Local cohort requirements:** process complete plate/cohort units. Calling
  `transform` on arbitrary chunks changes local estimates. Reference-only steps
  are independent of query batch composition; local steps are intentionally not.
- **Biology:** serialization parity is not evidence of transfer validity. Validate
  held-out perturbations and assay compatibility. Kotva calibration can follow
  this processing as a separate, explicitly fitted alignment step.

## Artifact format

`save` creates a new directory and refuses to overwrite existing paths:

- `manifest.json`: format version, ordered stage/input/output schemas, parameters,
  local recipes, runtime package versions, caller provenance, numeric-state hash.
- `state.npz`: numeric arrays only, loaded with `allow_pickle=False`.

Local operations and feature-selector functions are never serialized. A checksum
detects accidental state corruption, not malicious replacement of the manifest.
Package versions are recorded, not automatically installed or enforced. Preserve
your lockfile and input data/checksums to reproduce fitting. Loading a reference
reuses a fit; it does not reconstruct training data or guarantee bitwise equality
across numerical backends. Do not put credentials in provenance or parameters.

## Development

```bash
uv sync --group dev
uv run pytest test
uv run ruff check src test
uv run ruff format --check src test
uv build
```

Optional original-library parity tests accept `TROMMEL_SPHERIZE_SOURCE`, the path
to the trusted, pinned JUMP recipe's `pycytominer/operations/transform.py`. The
tests import that file as Python code; do not point it at an untrusted download.
Without it, those integration cases are skipped. The ordinary unit suite does
not need network access or a JUMP checkout.

See [CHANGELOG.md](CHANGELOG.md) for migration details and
[CONTRIBUTING.md](CONTRIBUTING.md) for release and trusted-publishing setup.
