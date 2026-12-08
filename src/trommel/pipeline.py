"""Build and persist reference state without capturing dataset-local fits."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from ._state import Stage, names


def json_copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_input(frame, features):
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("Profiles must be a Polars DataFrame")
    if not len(frame):
        raise ValueError("Profiles cannot be empty")
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")


class Pipeline:
    """Ordered processing recipe with an explicit numeric feature schema."""

    def __init__(self, steps, *, features):
        self.steps = list(steps)
        self.features = names(features)
        names([step.name for step in self.steps])

    def fit_reference(self, profiles, *, provenance=None):
        """Fit reference-scoped stages; run but never retain local fits."""
        for step in self.steps:
            if step.scope == "joint":
                raise ValueError(
                    f"{step.name!r} requires joint fitting; cannot export as a frozen transform"
                )
            if step.scope not in ("local", "reference"):
                raise ValueError("Unknown fitting scope")
        check_input(profiles, self.features)
        current, features, stages = profiles.clone(), list(self.features), []
        for step in self.steps:
            stage = step.fit(current, features)
            stage.parameters = json_copy(stage.parameters)
            current = stage.transform(current)
            if not len(current):
                raise ValueError(f"{stage.name!r} removed every row")
            stages.append(stage)
            features = stage.outputs
        manifest = {
            "python": platform.python_version(),
            "packages": {
                package: version(package)
                for package in ("trommel", "numpy", "polars", "scipy", "scikit-learn")
            },
            "user": json_copy(provenance or {}),
        }
        return Reference(self.features, stages, manifest)


class Reference:
    """Frozen reference transformations plus recipes for local recomputation."""

    def __init__(self, features, stages, provenance):
        self.features = names(features)
        self.stages = list(stages)
        self.provenance = json_copy(provenance)
        names([stage.name for stage in self.stages])
        expected = self.features
        for stage in self.stages:
            stage.validate()
            if stage.inputs != expected:
                raise ValueError(
                    "Stage feature schemas do not form an ordered pipeline"
                )
            expected = stage.outputs
        self.output_features = list(expected)

    def transform(self, profiles):
        """Apply reference state and independently recompute local stages.

        Supply complete plate/cohort units for local steps, not arbitrary
        chunks. Metadata travels with the rows; feature order is by name.
        """
        check_input(profiles, self.features)
        current = profiles.clone()
        for stage in self.stages:
            current = stage.transform(current)
            if not len(current):
                raise ValueError(f"{stage.name!r} removed every row")
        return current

    def save(self, path):
        """Write a new directory containing JSON and numeric NPZ; never overwrite."""
        records, arrays = [], {}
        for index, stage in enumerate(self.stages):
            stage.validate()
            keys = {}
            for key, array in stage.arrays.items():
                archive_key = f"stage_{index}_{key}"
                arrays[archive_key] = array
                keys[key] = archive_key
            records.append(
                {
                    "name": stage.name,
                    "kind": stage.kind,
                    "scope": stage.scope,
                    "inputs": stage.inputs,
                    "outputs": stage.outputs,
                    "parameters": stage.parameters,
                    "arrays": keys,
                }
            )
        manifest = json_copy(
            {
                "format_version": 1,
                "features": self.features,
                "stages": records,
                "provenance": self.provenance,
            }
        )
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(path / "state.npz", **arrays)
        manifest["state_sha256"] = checksum(path / "state.npz")
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    @classmethod
    def load(cls, path, *, local_steps=None):
        """Load data-only state; local callbacks must be explicitly supplied."""
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["format_version"] != 1:
            raise ValueError("Unsupported reference format version")
        digest = checksum(path / "state.npz")
        if digest != manifest["state_sha256"]:
            raise ValueError("Reference numeric state checksum mismatch")
        stages, callbacks = [], local_steps or {}
        with np.load(path / "state.npz", allow_pickle=False) as archive:
            expected_keys = []
            for record in manifest["stages"]:
                record = dict(record)
                keys = record.pop("arrays")
                expected_keys.extend(keys.values())
                arrays = {key: archive[value].copy() for key, value in keys.items()}
                operation = None
                if record["kind"] == "local":
                    operation = callbacks.get(record["name"])
                    if not callable(operation):
                        raise ValueError(
                            f"Supply local operation {record['name']!r} when loading"
                        )
                stages.append(Stage(**record, arrays=arrays, operation=operation))
            if len(expected_keys) != len(set(expected_keys)) or set(
                expected_keys
            ) != set(archive.files):
                raise ValueError("Unexpected or reused numeric state keys")
        return cls(manifest["features"], stages, manifest["provenance"])
