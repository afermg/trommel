import json

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy.stats import norm, rankdata
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from trommel import (
    Estimator,
    FrozenINT,
    JointStep,
    LocalStep,
    Pipeline,
    PlateMAD,
    Reference,
    SelectFeatures,
)


FEATURES = ["Cells_A", "Cells_B", "Cells_C"]


@pytest.fixture
def profiles():
    random = np.random.default_rng(42)
    matrix = random.normal(size=(48, 3)) * [1, 2, 3] + [1, 5, 10]
    return pl.DataFrame(matrix, schema=FEATURES, orient="row").with_columns(
        pl.Series("Metadata_Plate", ["plate_a"] * 24 + ["plate_b"] * 24),
        pl.Series(
            "Metadata_Control", [True] * 12 + [False] * 12 + [True] * 12 + [False] * 12
        ),
        pl.Series("Metadata_Row", np.arange(48)),
    )


def test_reference_roundtrip_and_metadata(profiles, tmp_path):
    original = profiles.clone()
    recipe = Pipeline(
        [
            SelectFeatures(FEATURES[:2]),
            PlateMAD(controls={"Metadata_Control": [True]}),
            FrozenINT(),
            Estimator(PCA(n_components=1), name="pca"),
        ],
        features=FEATURES,
    )
    reference = recipe.fit_reference(profiles, provenance={"recipe_commit": "example"})
    reference.save(tmp_path / "reference")
    restored = Reference.load(tmp_path / "reference")
    assert_frame_equal(reference.transform(profiles), restored.transform(profiles))
    assert_frame_equal(profiles, original)
    output = restored.transform(profiles)
    assert output["Metadata_Row"].to_list() == profiles["Metadata_Row"].to_list()
    assert restored.output_features == ["pca_0"]
    assert restored.provenance["user"]["recipe_commit"] == "example"
    manifest = json.loads((tmp_path / "reference/manifest.json").read_text())
    mad = manifest["stages"][1]
    assert mad["scope"] == "local" and mad["arrays"] == {}
    assert not list((tmp_path / "reference").glob("*.pkl"))


def test_local_mad_recomputed_and_order_preserved(profiles):
    reference = Pipeline([PlateMAD()], features=FEATURES).fit_reference(profiles)
    shifted = profiles.with_columns(
        [(pl.col(feature) * 3 + 100).alias(feature) for feature in FEATURES]
    )
    np.testing.assert_allclose(
        reference.transform(shifted).select(FEATURES).to_numpy(),
        reference.transform(profiles).select(FEATURES).to_numpy(),
        atol=1e-12,
    )
    shuffled = shifted.reverse()
    assert (
        reference.transform(shuffled)["Metadata_Row"].to_list()
        == shuffled["Metadata_Row"].to_list()
    )


def test_mad_uses_only_controls_and_composite_groups():
    frame = pl.DataFrame(
        {
            "Metadata_Source": ["a", "a", "a", "b", "b", "b"],
            "Metadata_Plate": ["same"] * 6,
            "control": [True, True, False] * 2,
            "feature": [1.0, 3.0, 101.0, 10.0, 30.0, 1010.0],
        }
    )
    recipe = Pipeline(
        [
            PlateMAD(
                by=["Metadata_Source", "Metadata_Plate"], controls={"control": [True]}
            )
        ],
        features=["feature"],
    )
    output = recipe.fit_reference(frame).transform(frame)
    np.testing.assert_array_equal(output["feature"].to_numpy(), [-1, 1, 99, -1, 1, 99])


@pytest.mark.parametrize(
    "bad", ["missing_controls", "zero_mad", "null_group", "invalid_minimum"]
)
def test_mad_rejects_invalid_groups(profiles, bad):
    step = PlateMAD()
    if bad == "missing_controls":
        step = PlateMAD(controls={"Metadata_Plate": ["absent"]})
    elif bad == "zero_mad":
        profiles = profiles.with_columns(pl.lit(0.0).alias(FEATURES[0]))
    elif bad == "null_group":
        profiles = profiles.with_columns(pl.lit(None).alias("Metadata_Plate"))
    else:
        step = PlateMAD(min_controls=1)
    with pytest.raises(ValueError):
        Pipeline([step], features=FEATURES).fit_reference(profiles)


def test_feature_selector_runs_only_during_fit(profiles, tmp_path):
    calls = []

    def selector(frame, features):
        calls.append(len(frame))
        return list(reversed(features[:2]))

    reference = Pipeline(
        [SelectFeatures(selector=selector)], features=FEATURES
    ).fit_reference(profiles)
    reference.save(tmp_path / "reference")
    restored = Reference.load(tmp_path / "reference")
    assert calls == [48]
    assert restored.output_features == list(reversed(FEATURES[:2]))
    assert_frame_equal(restored.transform(profiles), reference.transform(profiles))
    assert calls == [48]


@pytest.mark.parametrize(
    "estimator",
    [
        PCA(n_components=2),
        PCA(n_components=2, whiten=True),
        StandardScaler(),
        StandardScaler(with_mean=False),
        StandardScaler(with_std=False),
        StandardScaler(with_mean=False, with_std=False),
    ],
)
def test_native_estimators_and_prefit(profiles, tmp_path, estimator):
    matrix = profiles.select(FEATURES).to_numpy()
    fitted = estimator.fit(matrix)
    reference = Pipeline(
        [Estimator(fitted, prefit=True)], features=FEATURES
    ).fit_reference(profiles)
    reference.save(tmp_path / "reference")
    restored = Reference.load(tmp_path / "reference")
    query = profiles.with_columns(
        [(pl.col(feature) + 2).alias(feature) for feature in FEATURES]
    )
    expected = fitted.transform(query.select(FEATURES).to_numpy())
    np.testing.assert_allclose(
        restored.transform(query).select(restored.output_features).to_numpy(),
        expected,
        atol=1e-12,
    )


def test_estimator_fits_only_selected_controls(profiles):
    reference = Pipeline(
        [Estimator(StandardScaler(), controls={"Metadata_Control": [True]})],
        features=FEATURES,
    ).fit_reference(profiles)
    expected = StandardScaler().fit(
        profiles.filter(pl.col("Metadata_Control")).select(FEATURES).to_numpy()
    )
    np.testing.assert_allclose(
        reference.transform(profiles).select(FEATURES).to_numpy(),
        expected.transform(profiles.select(FEATURES).to_numpy()),
    )


class Spherize(BaseEstimator):
    """Small fixture for the numeric contract; not the JUMP implementation."""

    def __init__(self, method="ZCA-cor", epsilon=0.01, center=True):
        self.method, self.epsilon, self.center = method, epsilon, center

    def fit(self, matrix):
        self.standard_scaler = StandardScaler().fit(matrix)
        self.W = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
        return self

    def transform(self, matrix):
        return self.standard_scaler.transform(matrix) @ self.W


def test_spherize_numeric_contract(profiles, tmp_path):
    reference = Pipeline([Estimator(Spherize())], features=FEATURES).fit_reference(
        profiles
    )
    reference.save(tmp_path / "reference")
    assert_frame_equal(
        reference.transform(profiles),
        Reference.load(tmp_path / "reference").transform(profiles),
    )


def test_int_ties_tails_and_batch_independence(tmp_path):
    frame = pl.DataFrame({"feature": [0.0, 0.0, 1.0, 2.0, 2.0, 3.0]})
    reference = Pipeline([FrozenINT()], features=["feature"]).fit_reference(frame)
    reference.save(tmp_path / "reference")
    restored = Reference.load(tmp_path / "reference")
    expected = norm.ppf(
        (rankdata(frame["feature"].to_numpy(), method="average") - 0.375) / 6.25
    )
    np.testing.assert_allclose(
        restored.transform(frame)["feature"].to_numpy(), expected
    )
    query = pl.DataFrame({"feature": [-1e20, 0.0, 0.5, 1e20]})
    full = restored.transform(query)
    assert np.isfinite(full["feature"].to_numpy()).all()
    for index in range(len(query)):
        assert_frame_equal(
            restored.transform(query.slice(index, 1)), full.slice(index, 1)
        )


def test_custom_local_requires_registration(profiles, tmp_path):
    def filter_rows(frame, features, *, limit):
        return frame.filter(pl.col("Metadata_Row") < limit)

    reference = Pipeline(
        [
            LocalStep("qc", filter_rows, parameters={"limit": 20}),
            SelectFeatures(FEATURES),
        ],
        features=FEATURES,
    ).fit_reference(profiles)
    reference.save(tmp_path / "reference")
    with pytest.raises(ValueError, match="Supply local operation"):
        Reference.load(tmp_path / "reference")
    restored = Reference.load(tmp_path / "reference", local_steps={"qc": filter_rows})
    assert_frame_equal(restored.transform(profiles), reference.transform(profiles))
    assert restored.transform(profiles)["Metadata_Row"].to_list() == list(range(20))


def test_local_qc_can_remove_nonfinite_rows(profiles):
    invalid = profiles.with_columns(
        pl.when(pl.col("Metadata_Row") == 0)
        .then(float("nan"))
        .otherwise(pl.col(FEATURES[0]))
        .alias(FEATURES[0])
    )

    def finite_rows(frame, features):
        return frame.filter(
            pl.all_horizontal([pl.col(feature).is_finite() for feature in features])
        )

    reference = Pipeline(
        [LocalStep("finite", finite_rows), FrozenINT()], features=FEATURES
    ).fit_reference(invalid)
    assert len(reference.transform(invalid)) == len(profiles) - 1


def test_joint_rejected_before_any_work(profiles):
    def never_run(frame, features):
        pytest.fail("Joint-only validation must happen before executing local code")

    recipe = Pipeline(
        [LocalStep("qc", never_run), JointStep("harmony")], features=FEATURES
    )
    with pytest.raises(ValueError, match="requires joint fitting"):
        recipe.fit_reference(profiles)


@pytest.mark.parametrize("bad", ["missing", "strings", "nan", "empty"])
def test_invalid_input(profiles, bad):
    reference = Pipeline([FrozenINT()], features=FEATURES).fit_reference(profiles)
    if bad == "missing":
        profiles = profiles.drop(FEATURES[0])
    elif bad == "strings":
        profiles = profiles.with_columns(pl.lit("oops").alias(FEATURES[0]))
    elif bad == "nan":
        profiles = profiles.with_columns(pl.lit(float("nan")).alias(FEATURES[0]))
    else:
        profiles = profiles.head(0)
    with pytest.raises(ValueError):
        reference.transform(profiles)


def test_reordered_columns_are_aligned_by_name(profiles):
    reference = Pipeline(
        [Estimator(PCA(n_components=2))], features=FEATURES
    ).fit_reference(profiles)
    reordered = profiles.select(list(reversed(profiles.columns)))
    expected = reference.transform(profiles).select(reference.output_features)
    actual = reference.transform(reordered).select(reference.output_features)
    assert_frame_equal(actual, expected)


@pytest.mark.parametrize("change", ["version", "scope", "schema", "kind", "checksum"])
def test_corrupt_artifact_rejected(profiles, tmp_path, change):
    path = tmp_path / "reference"
    Pipeline([FrozenINT()], features=FEATURES).fit_reference(profiles).save(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if change == "version":
        manifest["format_version"] = 999
    elif change == "scope":
        manifest["stages"][0]["scope"] = "local"
    elif change == "schema":
        manifest["features"] = list(reversed(FEATURES))
    elif change == "kind":
        manifest["stages"][0]["kind"] = "arbitrary_python"
    else:
        manifest["state_sha256"] = "bad"
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        Reference.load(path)


def test_save_never_overwrites(profiles, tmp_path):
    reference = Pipeline([SelectFeatures(FEATURES)], features=FEATURES).fit_reference(
        profiles
    )
    path = tmp_path / "reference"
    reference.save(path)
    with pytest.raises(FileExistsError):
        reference.save(path)


def test_names_and_output_collisions(profiles):
    with pytest.raises(ValueError, match="unique"):
        Pipeline([FrozenINT(), FrozenINT()], features=FEATURES)
    with pytest.raises(ValueError, match="unique"):
        Pipeline([FrozenINT()], features=["same", "same"])
    with pytest.raises(ValueError, match="collide"):
        Pipeline(
            [Estimator(PCA(n_components=1), name="component")], features=FEATURES
        ).fit_reference(profiles.with_columns(pl.lit(1).alias("component_0")))


def test_local_cannot_silently_drop_features(profiles):
    def invalid(frame, features):
        return frame.drop(features[0])

    with pytest.raises(ValueError, match="same ordered columns"):
        Pipeline([LocalStep("invalid", invalid)], features=FEATURES).fit_reference(
            profiles
        )


def test_selection_can_remove_nonfinite_features(profiles):
    invalid = profiles.with_columns(pl.lit(float("nan")).alias(FEATURES[0]))
    reference = Pipeline(
        [SelectFeatures(FEATURES[1:])], features=FEATURES
    ).fit_reference(invalid)
    assert reference.output_features == FEATURES[1:]
    assert (
        reference.transform(invalid)
        .select(FEATURES[1:])
        .equals(profiles.select(FEATURES[1:]))
    )


def test_prefit_does_not_refit_on_supplied_profiles(profiles):
    fitted = StandardScaler().fit(profiles.head(12).select(FEATURES).to_numpy())
    before = fitted.mean_.copy()
    reference = Pipeline(
        [Estimator(fitted, prefit=True)], features=FEATURES
    ).fit_reference(profiles)
    np.testing.assert_array_equal(reference.stages[0].arrays["mean"], before)
    np.testing.assert_array_equal(fitted.mean_, before)
    unfitted = StandardScaler()
    Pipeline([Estimator(unfitted)], features=FEATURES).fit_reference(profiles)
    assert not hasattr(unfitted, "mean_")


def test_prefit_and_controls_conflict(profiles):
    fitted = StandardScaler().fit(profiles.select(FEATURES).to_numpy())
    with pytest.raises(ValueError, match="prefit"):
        Pipeline(
            [Estimator(fitted, prefit=True, controls={"Metadata_Control": [True]})],
            features=FEATURES,
        ).fit_reference(profiles)


@pytest.mark.parametrize("kind", ["insufficient", "all_removed", "non_json"])
def test_fit_failures(profiles, kind):
    if kind == "insufficient":
        step = Estimator(StandardScaler(), controls={"Metadata_Row": [0]})
    elif kind == "all_removed":
        step = LocalStep("empty", lambda frame, features: frame.head(0))
    else:
        step = LocalStep(
            "invalid",
            lambda frame, features, **params: frame,
            parameters={"bad": object()},
        )
    with pytest.raises((ValueError, TypeError)):
        Pipeline([step], features=FEATURES).fit_reference(profiles)


def test_corrupt_numeric_shape_rejected(profiles, tmp_path):
    from trommel.pipeline import checksum

    path = tmp_path / "reference"
    Pipeline([FrozenINT()], features=FEATURES).fit_reference(profiles).save(path)
    np.savez_compressed(path / "state.npz", stage_0_sorted=np.ones((2, 99)))
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["state_sha256"] = checksum(path / "state.npz")
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="distribution shape"):
        Reference.load(path)
