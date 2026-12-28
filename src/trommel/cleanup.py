"""Array-based cleanup for complete cohorts, separate from frozen references."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted


def _column(metadata, key, size):
    column = np.asarray(metadata[key], dtype=object)
    if column.shape != (size,) or any(
        value is None or value != value for value in column
    ):
        raise ValueError(f"Expected one nonmissing {key} per row")
    return np.asarray(metadata[key])


def _controls(metadata, key, size):
    selected = _column(metadata, key, size)
    if selected.dtype.kind != "b" or selected.sum() < 2:
        raise ValueError("Expected a boolean mask with at least two controls")
    return selected


class OnControls(TransformerMixin, BaseEstimator):
    """Fit an sklearn transformer on controls and apply it to all rows."""

    uses_metadata = True

    def __init__(self, estimator, *, control_key="control"):
        self.estimator = estimator
        self.control_key = control_key

    def fit(self, X, y=None, *, metadata):
        X = check_array(X)
        mask = _controls(metadata, self.control_key, len(X))
        self.estimator_ = clone(self.estimator).fit(X[mask])
        return self

    def transform(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.transform(check_array(X))


class TVN(BaseEstimator):
    """Batch standardization and CORAL on already projected profiles."""

    uses_metadata = True

    def __init__(self, *, batch_key="batch", control_key="control", epsilon=0.5):
        self.batch_key = batch_key
        self.control_key = control_key
        self.epsilon = epsilon

    def fit_transform(self, X, y=None, *, metadata):
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        controls = _controls(metadata, self.control_key, len(X))
        labels = _column(metadata, self.batch_key, len(X))
        output = check_array(X, dtype=np.float64, copy=True)
        groups = []
        for label in np.unique(labels):
            rows = np.flatnonzero(labels == label)
            selected = rows[controls[rows]]
            if len(selected) < 2:
                raise ValueError("Each batch needs at least two controls")
            scaler = StandardScaler().fit(output[selected])
            output[rows] = scaler.transform(output[rows])
            groups.append((rows, selected))

        def power(samples, exponent):
            covariance = np.atleast_2d(np.cov(samples.T))
            eigenvalues, vectors = np.linalg.eigh(covariance)
            adjusted = eigenvalues + self.epsilon
            if adjusted[0] <= 0 or adjusted[-1] / adjusted[0] > 1e10:
                raise ValueError("Ill-conditioned covariance")
            return (vectors * adjusted**exponent) @ vectors.T

        target = power(output[controls], 0.5)
        for rows, selected in groups:
            output[rows] = output[rows] @ power(output[selected], -0.5) @ target
        return output


class Harmony(BaseEstimator):
    """Joint RAPIDS Harmony2 correction; no out-of-sample transform."""

    uses_metadata = True

    def __init__(self, *, batch_key="batch", seed=0):
        self.batch_key = batch_key
        self.seed = seed

    def fit_transform(self, X, y=None, *, metadata):
        import anndata
        import pandas as pd
        import rapids_singlecell as rsc

        labels = _column(metadata, self.batch_key, len(X))
        obs = pd.DataFrame(
            {"batch": pd.Categorical(labels)}, index=np.arange(len(X)).astype(str)
        )
        data = anndata.AnnData(obs=obs)
        data.obsm["X_pca"] = check_array(X, dtype=np.float32, copy=True)
        rsc.pp.harmony_integrate(
            data,
            "batch",
            basis="X_pca",
            adjusted_basis="X_harmony",
            flavor="harmony2",
            rng=self.seed,
        )
        return data.obsm["X_harmony"]
