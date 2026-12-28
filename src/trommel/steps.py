"""Pipeline declarations, separated by the scope of their fitted state."""

from copy import deepcopy

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ._state import Stage, control_mask, names, values
from .sphering import FastSpherize


class SelectFeatures:
    """Freeze an explicit list, or a selector(frame, features) result."""

    scope = "reference"

    def __init__(self, features=None, *, selector=None, name="features"):
        if (features is None) == (selector is None):
            raise ValueError("Supply either features or selector")
        if selector is not None and not callable(selector):
            raise TypeError("selector must be callable")
        self.features = names(features) if features is not None else None
        self.selector = selector
        self.name = name

    def fit(self, frame, features):
        selected = (
            self.features
            if self.selector is None
            else self.selector(frame.clone(), list(features))
        )
        return Stage(self.name, "select", self.scope, list(features), names(selected))


class FrozenINT:
    """Freeze full empirical distributions with deterministic midpoint ties.

    This extends rank INT to new observations; it is not JUMP's stochastic
    tie-breaking or a joint refit. Stores all sorted reference feature values.
    """

    scope = "reference"

    def __init__(self, *, name="int"):
        self.name = name

    def fit(self, frame, features):
        matrix = values(frame, features)
        return Stage(
            self.name,
            "int",
            self.scope,
            list(features),
            list(features),
            {"c": 0.375, "ties": "midpoint", "tails": "finite_midrank"},
            {"sorted": np.sort(matrix, axis=0)},
        )


class Estimator:
    """Fit PCA, StandardScaler, or supported sphering and export numeric state.

    Spherize is supplied by the caller from their pinned original library.
    controls optionally selects training rows using metadata membership.
    No estimator objects, executable code, or pickle enter the saved artifact.
    """

    scope = "reference"

    def __init__(self, estimator, *, controls=None, prefit=False, name="estimator"):
        self.estimator = estimator
        self.controls = deepcopy(controls or {})
        self.prefit = prefit
        self.name = name

    def fit(self, frame, features):
        matrix = values(frame, features)
        if self.prefit:
            if self.controls:
                raise ValueError("controls cannot be combined with prefit=True")
            fitted = deepcopy(self.estimator)
        else:
            training = matrix[control_mask(frame, self.controls)]
            if len(training) < 2:
                raise ValueError("Estimator needs at least two training rows")
            fitted = clone(self.estimator).fit(training)
        parameters = {
            "estimator": f"{type(fitted).__module__}.{type(fitted).__qualname__}",
            "controls": self.controls,
            "prefit": self.prefit,
            "estimator_parameters": fitted.get_params(deep=False),
        }
        if isinstance(fitted, PCA):
            scale = np.ones(fitted.n_components_)
            if fitted.whiten:
                scale = np.maximum(
                    np.sqrt(fitted.explained_variance_), np.finfo(float).eps
                )
            arrays = {
                "matrix": fitted.components_.T.copy(),
                "offset": fitted.mean_ @ fitted.components_.T,
                "scale": scale,
            }
            outputs = [f"{self.name}_{index}" for index in range(fitted.n_components_)]
            kind = "pca"
            parameters.update(
                whiten=fitted.whiten, n_components=int(fitted.n_components_)
            )
        elif isinstance(fitted, StandardScaler):
            arrays = {
                "mean": fitted.mean_.copy()
                if fitted.with_mean
                else np.zeros(len(features)),
                "scale": fitted.scale_.copy()
                if fitted.with_std
                else np.ones(len(features)),
            }
            outputs, kind = list(features), "scale"
        elif isinstance(fitted, FastSpherize):
            arrays = {
                "mean": fitted.mean_.copy(),
                "scale": fitted.scale_.copy(),
                "matrix": fitted.W.copy(),
            }
            outputs, kind = list(features), "sphering"
            parameters.update(
                method=fitted.method,
                epsilon=float(fitted.epsilon),
                center=bool(fitted.center),
            )
        elif type(fitted).__name__ == "Spherize":
            mean, scale = np.zeros(len(features)), np.ones(len(features))
            if fitted.method in ("PCA-cor", "ZCA-cor"):
                mean, scale = (
                    fitted.standard_scaler.mean_.copy(),
                    fitted.standard_scaler.scale_.copy(),
                )
            elif fitted.center:
                mean = fitted.mean_centerer.mean_.copy()
            arrays = {"mean": mean, "scale": scale, "matrix": fitted.W.copy()}
            outputs, kind = list(features), "sphering"
            parameters.update(
                method=fitted.method,
                epsilon=float(fitted.epsilon),
                center=bool(fitted.center),
            )
        else:
            raise TypeError(
                "Only PCA, StandardScaler and supported sphering exports are supported"
            )
        stage = Stage(
            self.name, kind, self.scope, list(features), outputs, parameters, arrays
        )
        actual = stage.transform(frame).select(outputs).to_numpy()
        np.testing.assert_allclose(
            actual, fitted.transform(matrix), rtol=1e-10, atol=1e-12
        )
        return stage


class PlateMAD:
    """Recompute unscaled control median/MAD per incoming plate group.

    No plate statistics are retained in the reference. controls=None uses all
    rows, as required by some recipes. Zero MAD raises rather than changing
    the frozen feature schema or adding an undocumented epsilon.
    """

    scope = "local"

    def __init__(
        self, *, by=("Metadata_Plate",), controls=None, min_controls=2, name="mad"
    ):
        self.name = name
        self.parameters = {
            "by": names(by),
            "controls": deepcopy(controls or {}),
            "min_controls": min_controls,
        }

    def fit(self, frame, features):
        return Stage(
            self.name,
            "plate_mad",
            self.scope,
            list(features),
            list(features),
            deepcopy(self.parameters),
        )


class LocalStep:
    """Run a dataset-local function(frame, features, **parameters).

    The function may filter rows but must preserve ordered columns. Only its
    name and JSON parameters are saved. Reload requires a caller-supplied
    function under that name; executable functions are never deserialized.
    """

    scope = "local"

    def __init__(self, name, operation, *, parameters=None):
        if not callable(operation):
            raise TypeError("operation must be callable")
        self.name, self.operation = name, operation
        self.parameters = deepcopy(parameters or {})

    def fit(self, frame, features):
        return Stage(
            self.name,
            "local",
            self.scope,
            list(features),
            list(features),
            deepcopy(self.parameters),
            operation=self.operation,
        )


class JointStep:
    """Declare a joint-only stage such as Harmony, blocking frozen export."""

    scope = "joint"

    def __init__(self, name):
        self.name = name
