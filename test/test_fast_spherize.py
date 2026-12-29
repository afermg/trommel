import numpy as np
import polars as pl
import pytest
from sklearn.preprocessing import StandardScaler

from trommel import Estimator, FastSpherize, LegacySpherize, Pipeline, Reference


def dense_recipe(matrix, query, epsilon, correlation):
    scaler = StandardScaler(with_std=correlation).fit(matrix)
    standardized = scaler.transform(matrix)
    rank = np.linalg.matrix_rank(standardized)
    _, singular, vectors = np.linalg.svd(standardized, full_matrices=True)
    observations, features = standardized.shape
    if observations <= features:
        singular = np.concatenate(
            (singular[:rank], np.repeat(singular[rank - 1], features - rank))
        )
    weights = (vectors / (singular[:, None] + epsilon)).T * np.sqrt(observations - 1)
    return scaler.transform(query) @ (weights @ vectors)


@pytest.mark.parametrize("shape", [(160, 12), (8, 12), (12, 12)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["ZCA", "ZCA-cor"])
def test_dense_recipe_equivalence(shape, dtype, method):
    random = np.random.default_rng(42)
    training = (random.normal(size=shape) * np.arange(1, shape[1] + 1) + 7).astype(
        dtype
    )
    query = random.normal(size=(19, shape[1])).astype(dtype)
    expected = dense_recipe(training, query, 0.1, method == "ZCA-cor")
    fitted = FastSpherize(epsilon=0.1, method=method).fit(training)
    np.testing.assert_allclose(fitted.transform(query), expected, rtol=3e-5, atol=3e-5)
    fitted.set_epsilon(0.5)
    expected = dense_recipe(training, query, 0.5, method == "ZCA-cor")
    np.testing.assert_allclose(fitted.transform(query), expected, rtol=3e-5, atol=3e-5)


def test_safe_reference_roundtrip(tmp_path):
    frame = pl.DataFrame(np.random.default_rng(8).normal(size=(100, 9)))
    reference = Pipeline(
        [Estimator(FastSpherize(epsilon=0.1))], features=frame.columns
    ).fit_reference(frame)
    reference.save(tmp_path / "reference")
    restored = Reference.load(tmp_path / "reference")
    np.testing.assert_array_equal(
        reference.transform(frame).to_numpy(), restored.transform(frame).to_numpy()
    )


def test_tall_float32_rank_check_keeps_original_fit_precision():
    random = np.random.default_rng(13)
    training = random.normal(size=(1000, 3)).astype(np.float32)
    training[:, 2] = training[:, 1] + 1e-5 * training[:, 2]
    fitted = FastSpherize(epsilon=1).fit(training)
    assert fitted.rank_ == 3
    assert fitted.rank_validation_dtype_ == "float64"
    assert fitted.W.dtype == np.float32
    expected = dense_recipe(training, training[:10], 1, True)
    np.testing.assert_allclose(
        fitted.transform(training[:10]), expected, rtol=3e-5, atol=3e-5
    )


def test_tall_float32_exact_dependencies_still_fail():
    training = np.random.default_rng(13).normal(size=(1000, 3)).astype(np.float32)
    training[:, 2] = training[:, 1]
    with pytest.raises(ValueError, match="rank deficient"):
        FastSpherize().fit(training)


@pytest.mark.parametrize(
    "matrix", [np.ones((10, 3)), np.zeros((0, 3)), np.full((4, 3), np.nan)]
)
def test_reject_invalid_controls(matrix):
    with pytest.raises(ValueError):
        FastSpherize().fit(matrix)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("epsilon", [0.001, 1.3592175412550866, 30.0])
def test_legacy_covariance_formula(dtype, epsilon):
    from scipy.linalg import eigh

    random = np.random.default_rng(42)
    training = (
        random.normal(size=(120, 12)) * np.arange(1, 13) + np.arange(12)
    ).astype(dtype)
    query = random.normal(size=(20, 12)).astype(dtype)
    mean = training.mean()
    centered = training - mean
    covariance = (centered.T @ centered) / len(centered)
    eigenvalues, vectors = eigh(np.corrcoef(centered.T))
    diagonal = np.diag(1 / np.sqrt(eigenvalues.clip(epsilon)))
    scaling = np.diag(1 / np.sqrt(np.diag(covariance).clip(epsilon)))
    weights = vectors @ diagonal @ vectors.T @ scaling
    expected = (query - mean) @ weights.T
    fitted = LegacySpherize(epsilon=epsilon).fit(training)
    np.testing.assert_allclose(fitted.transform(query), expected, rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(fitted.mean_, np.full(12, mean))
    cached = fitted.eigenvectors_
    fitted.set_epsilon(0.25)
    assert fitted.eigenvectors_ is cached
    np.testing.assert_allclose(
        fitted.transform(query), LegacySpherize(0.25).fit(training).transform(query)
    )


def test_legacy_reference_roundtrip(tmp_path):
    frame = pl.DataFrame(np.random.default_rng(8).normal(size=(100, 9)))
    reference = Pipeline(
        [Estimator(LegacySpherize(epsilon=0.1))], features=frame.columns
    ).fit_reference(frame)
    reference.save(tmp_path / "reference")
    restored = Reference.load(tmp_path / "reference")
    np.testing.assert_array_equal(
        reference.transform(frame).to_numpy(), restored.transform(frame).to_numpy()
    )
