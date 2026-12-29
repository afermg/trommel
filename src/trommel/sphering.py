"""Independent implementations of JUMP's historical and thin-SVD sphering."""

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class FastSpherize(TransformerMixin, BaseEstimator):
    """Fit JUMP ZCA/ZCA-cor without full observation-space singular vectors.

    Epsilon is added to singular values, not covariance eigenvalues. The
    underdetermined case retains the recipe's smallest-nonzero-value padding.
    This is not a generic replacement for every algorithm called TVN.
    """

    def __init__(self, epsilon=1e-6, center=True, method="ZCA-cor"):
        self.epsilon = epsilon
        self.center = center
        self.method = method

    def fit(self, X, y=None):
        matrix = np.asarray(X)
        if matrix.dtype not in (np.dtype("float32"), np.dtype("float64")):
            matrix = matrix.astype(np.float64)
        if matrix.ndim != 2 or min(matrix.shape) < 2 or not np.isfinite(matrix).all():
            raise ValueError(
                "Expected a finite matrix with at least two rows and columns"
            )
        if self.method not in ("ZCA", "ZCA-cor"):
            raise ValueError("Only JUMP ZCA and ZCA-cor are supported")
        if self.method == "ZCA-cor" and not self.center:
            raise ValueError("ZCA-cor requires center=True")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.n_features_in_ = matrix.shape[1]
        correlation = self.method == "ZCA-cor"
        scaler = StandardScaler(
            with_mean=correlation or self.center, with_std=correlation
        )
        standardized = scaler.fit_transform(matrix)
        if correlation and np.any(scaler.var_ == 0):
            raise ValueError("Sphering controls contain constant features")
        self.mean_ = scaler.mean_ if scaler.with_mean else np.zeros(matrix.shape[1])
        self.scale_ = scaler.scale_ if correlation else np.ones(matrix.shape[1])
        observations, features = standardized.shape
        _, singular, vectors = np.linalg.svd(
            standardized, full_matrices=observations < features
        )
        tolerance = (
            singular.max() * max(standardized.shape) * np.finfo(singular.dtype).eps
        )
        rank = int(np.count_nonzero(singular > tolerance))
        self.rank_validation_dtype_ = str(singular.dtype)
        if (
            rank < features
            and observations > features
            and standardized.dtype == np.float32
        ):
            precise_singular = np.linalg.svd(
                standardized.astype(np.float64), compute_uv=False
            )
            precise_tolerance = (
                precise_singular.max()
                * max(standardized.shape)
                * np.finfo(np.float64).eps
            )
            rank = int(np.count_nonzero(precise_singular > precise_tolerance))
            self.rank_validation_dtype_ = "float64"
        if not (
            rank == features
            or (self.center and rank == observations - 1)
            or (not self.center and rank == observations)
        ):
            raise ValueError(
                "Sphering controls are rank deficient under the JUMP recipe"
            )
        if observations <= features:
            if rank != observations - 1:
                raise ValueError("The JUMP underdetermined case requires rank n - 1")
            singular = np.concatenate(
                (singular[:rank], np.repeat(singular[rank - 1], features - rank))
            )
        self.singular_values_ = singular
        self.components_ = vectors
        self.n_samples_ = observations
        self.rank_ = rank
        return self.set_epsilon(self.epsilon)

    def set_epsilon(self, epsilon):
        check_is_fitted(self, "singular_values_")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.epsilon = epsilon
        vectors = self.components_
        regularizer = np.asarray(epsilon, dtype=vectors.dtype)
        sample_scale = np.asarray(np.sqrt(self.n_samples_ - 1), dtype=vectors.dtype)
        self.W = (
            (vectors / (self.singular_values_[:, None] + regularizer)).T * sample_scale
        ) @ vectors
        return self

    def transform(self, X):
        check_is_fitted(self, "W")
        matrix = np.asarray(X)
        if matrix.ndim != 2 or matrix.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count does not match the fit")
        if not np.isfinite(matrix).all():
            raise ValueError("Input features must be finite")
        if matrix.dtype not in (np.dtype("float32"), np.dtype("float64")):
            matrix = matrix.astype(np.float64)
        else:
            matrix = matrix.copy()
        matrix -= self.mean_
        matrix /= self.scale_
        dtype = np.result_type(matrix.dtype, self.W.dtype)
        return matrix.astype(dtype, copy=False) @ self.W.astype(dtype, copy=False)


class LegacySpherize(FastSpherize):
    """Reproduce the historical ndarray ZCA-cor fit used by published JUMP.

    This deliberately retains scalar centering, eigenvalue clipping, and the
    historical transform orientation. It is not the later SVD formulation.
    Eigenvectors are computed once and reused when changing epsilon.
    """

    def __init__(self, epsilon=1e-6):
        super().__init__(epsilon=epsilon, method="ZCA-cor")

    def fit(self, X, y=None):
        matrix = np.asarray(X)
        if matrix.dtype not in (np.dtype("float32"), np.dtype("float64")):
            matrix = matrix.astype(np.float64)
        if matrix.ndim != 2 or min(matrix.shape) < 2 or not np.isfinite(matrix).all():
            raise ValueError(
                "Expected a finite matrix with at least two rows and columns"
            )
        self.n_samples_, self.n_features_in_ = matrix.shape
        self.mean_ = np.full(matrix.shape[1], matrix.mean(), dtype=matrix.dtype)
        self.scale_ = np.ones(matrix.shape[1], dtype=matrix.dtype)
        centered = matrix - self.mean_
        covariance = (centered.T @ centered) / len(centered)
        self.covariance_diagonal_ = np.diag(covariance).copy()
        if np.any(np.ptp(centered, axis=0) == 0):
            raise ValueError("Sphering controls contain constant features")
        correlation = np.corrcoef(centered.T)
        if not np.isfinite(correlation).all():
            raise ValueError("Sphering controls contain constant features")
        self.eigenvalues_, self.eigenvectors_ = eigh(correlation, check_finite=False)
        return self.set_epsilon(self.epsilon)

    def set_epsilon(self, epsilon):
        check_is_fitted(self, "eigenvalues_")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.epsilon = epsilon
        weights = np.diag(1 / np.sqrt(np.maximum(self.eigenvalues_, epsilon)))
        scaling = np.diag(1 / np.sqrt(np.maximum(self.covariance_diagonal_, epsilon)))
        self.W = (self.eigenvectors_ @ weights @ self.eigenvectors_.T @ scaling).T
        return self
