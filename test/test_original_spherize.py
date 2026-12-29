import importlib.util
import os

import numpy as np
import polars as pl
import pytest

from trommel import Estimator, FastSpherize, Pipeline, Reference


@pytest.mark.parametrize("method", ["ZCA", "ZCA-cor", "PCA", "PCA-cor"])
@pytest.mark.parametrize("prefit", [False, True])
def test_original_spherize_roundtrip(tmp_path, method, prefit):
    path = os.environ.get("TROMMEL_SPHERIZE_SOURCE")
    if path is None:
        pytest.skip("Set TROMMEL_SPHERIZE_SOURCE to a trusted pinned original module")
    spec = importlib.util.spec_from_file_location("original_spherize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    random = np.random.default_rng(42)
    features = [f"feature_{index}" for index in range(12)]
    training = random.normal(size=(120, 12)) * np.arange(1, 13) + 3
    query = random.normal(size=(25, 12))
    original = module.Spherize(method=method, epsilon=0.01)
    if prefit:
        original.fit(training)
    reference = Pipeline(
        [Estimator(original, prefit=prefit)], features=features
    ).fit_reference(pl.DataFrame(training, schema=features, orient="row"))
    reference.save(tmp_path / "reference")
    restored = Reference.load(tmp_path / "reference")
    actual = (
        restored.transform(pl.DataFrame(query, schema=features, orient="row"))
        .select(features)
        .to_numpy()
    )
    expected = (
        module.Spherize(method=method, epsilon=0.01).fit(training).transform(query)
    )
    np.testing.assert_array_equal(actual, expected)
    if method in ("ZCA", "ZCA-cor"):
        fast = FastSpherize(method=method, epsilon=0.01).fit(training)
        np.testing.assert_allclose(fast.transform(query), expected, atol=1e-10)
