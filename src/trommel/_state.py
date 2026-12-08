"""Numeric stage state; no executable objects are loaded from artifacts."""

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from scipy.special import ndtri


def names(values):
    if isinstance(values, str):
        raise ValueError("Expected a sequence of feature names, not a string")
    result = list(values)
    if not result or any(not isinstance(value, str) or not value for value in result):
        raise ValueError("Feature names must be nonempty strings")
    if len(set(result)) != len(result):
        raise ValueError("Feature names must be unique")
    return result


def values(frame, features):
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("Profiles must be a Polars DataFrame")
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    if not all(frame.schema[name].is_numeric() for name in features):
        raise ValueError("Features must have numeric dtypes")
    matrix = frame.select(features).to_numpy().astype(np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Features must be finite; run local QC before this step")
    return matrix


def replace_features(frame, inputs, outputs, matrix):
    metadata = frame.drop(inputs)
    if set(metadata.columns) & set(outputs):
        raise ValueError("Output feature names collide with metadata columns")
    if matrix.shape != (len(frame), len(outputs)) or not np.isfinite(matrix).all():
        raise ValueError("Transformation produced invalid shape or non-finite values")
    return metadata.hstack(pl.DataFrame(matrix, schema=outputs, orient="row"))


def control_mask(frame, controls):
    mask = np.ones(len(frame), dtype=bool)
    for column, accepted in controls.items():
        if column not in frame.columns:
            raise ValueError(f"Missing control metadata: {column}")
        if not isinstance(accepted, (list, tuple)) or not accepted:
            raise ValueError("Control values must be nonempty lists")
        mask &= frame[column].is_in(accepted).fill_null(False).to_numpy()
    return mask


def plate_mad(frame, features, *, by, controls, min_controls):
    matrix = values(frame, features)
    selected = control_mask(frame, controls)
    if any(column not in frame.columns for column in by):
        raise ValueError("Missing plate grouping columns")
    if any(frame[column].null_count() for column in by):
        raise ValueError("Plate grouping columns cannot contain nulls")
    index_name = "__trommel_row__"
    while index_name in by:
        index_name += "_"
    groups = frame.select(by).with_row_index(index_name).partition_by(by)
    output = matrix.copy()
    for group in groups:
        indices = group[index_name].to_numpy()
        training = matrix[indices[selected[indices]]]
        if len(training) < min_controls:
            raise ValueError("Insufficient controls in a plate group")
        median = np.median(training, axis=0)
        mad = np.median(np.abs(training - median), axis=0)
        if np.any(mad == 0):
            raise ValueError(
                "Zero control MAD; cannot silently change reference features"
            )
        output[indices] = (matrix[indices] - median) / mad
    return replace_features(frame, features, features, output)


@dataclass
class Stage:
    name: str
    kind: str
    scope: str
    inputs: list[str]
    outputs: list[str]
    parameters: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)
    operation: object = None

    def validate(self):
        self.inputs = names(self.inputs)
        self.outputs = names(self.outputs)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Stage names must be nonempty strings")
        expected_scope = "local" if self.kind in ("local", "plate_mad") else "reference"
        if self.scope != expected_scope:
            raise ValueError("Invalid stage scope")
        required = {
            "select": set(),
            "int": {"sorted"},
            "scale": {"mean", "scale"},
            "sphering": {"mean", "scale", "matrix"},
            "pca": {"offset", "scale", "matrix"},
            "local": set(),
            "plate_mad": set(),
        }
        if self.kind not in required or set(self.arrays) != required[self.kind]:
            raise ValueError("Unsupported stage kind or numeric state")
        for array in self.arrays.values():
            if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
                raise ValueError("State must contain finite numeric arrays")
        input_size, output_size = len(self.inputs), len(self.outputs)
        if self.kind == "select" and not set(self.outputs).issubset(self.inputs):
            raise ValueError("Selected features must exist in the input schema")
        if (
            self.kind in ("local", "plate_mad", "int", "scale", "sphering")
            and self.inputs != self.outputs
        ):
            raise ValueError("This stage must preserve feature names and order")
        if self.kind == "int":
            sorted_values = self.arrays["sorted"]
            if (
                sorted_values.ndim != 2
                or sorted_values.shape[0] < 2
                or sorted_values.shape[1] != input_size
            ):
                raise ValueError("Invalid reference distribution shape")
            if np.any(np.diff(sorted_values, axis=0) < 0):
                raise ValueError("Reference distributions must be sorted")
            if self.parameters != {
                "c": 0.375,
                "ties": "midpoint",
                "tails": "finite_midrank",
            }:
                raise ValueError("Unsupported frozen INT convention")
        if self.kind in ("scale", "sphering") and self.arrays["mean"].shape != (
            input_size,
        ):
            raise ValueError("Invalid centering shape")
        if self.kind in ("scale", "sphering", "pca"):
            if self.arrays["scale"].shape != (output_size,) or np.any(
                self.arrays["scale"] <= 0
            ):
                raise ValueError("Invalid scaling state")
        if self.kind in ("sphering", "pca") and self.arrays["matrix"].shape != (
            input_size,
            output_size,
        ):
            raise ValueError("Invalid projection shape")
        if self.kind == "pca" and self.arrays["offset"].shape != (output_size,):
            raise ValueError("Invalid PCA offset shape")
        if self.kind == "plate_mad":
            if set(self.parameters) != {"by", "controls", "min_controls"}:
                raise ValueError("Invalid plate MAD configuration")
            names(self.parameters["by"])
            minimum = self.parameters["min_controls"]
            if type(minimum) is not int or minimum < 2:
                raise ValueError("min_controls must be an integer >= 2")
            if not isinstance(self.parameters["controls"], dict):
                raise ValueError("controls must be a metadata-to-values mapping")

    def transform(self, frame):
        self.validate()
        if self.kind == "local":
            if self.operation is None:
                raise ValueError(f"Supply local operation {self.name!r} when loading")
            result = self.operation(frame.clone(), list(self.inputs), **self.parameters)
            if not isinstance(result, pl.DataFrame) or result.columns != frame.columns:
                raise ValueError(
                    "Local operations must return the same ordered columns"
                )
            return result
        if self.kind == "plate_mad":
            return plate_mad(frame, self.inputs, **self.parameters)
        if self.kind == "select":
            return replace_features(
                frame, self.inputs, self.outputs, values(frame, self.outputs)
            )
        matrix = values(frame, self.inputs)
        if self.kind == "int":
            reference = self.arrays["sorted"]
            output = np.empty_like(matrix)
            for index in range(matrix.shape[1]):
                left = np.searchsorted(
                    reference[:, index], matrix[:, index], side="left"
                )
                right = np.searchsorted(
                    reference[:, index], matrix[:, index], side="right"
                )
                rank = (left + right) / 2 + 0.5
                output[:, index] = ndtri((rank - 0.375) / (len(reference) + 0.25))
        elif self.kind == "pca":
            output = (
                matrix @ self.arrays["matrix"] - self.arrays["offset"]
            ) / self.arrays["scale"]
        else:
            output = (matrix - self.arrays["mean"]) / self.arrays["scale"]
            if self.kind == "sphering":
                output = output @ self.arrays["matrix"]
        return replace_features(frame, self.inputs, self.outputs, output)
