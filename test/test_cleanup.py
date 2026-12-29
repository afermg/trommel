import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from trommel.cleanup import TVN, Harmony, OnControls


def test_controls_clone_and_apply_to_all_rows():
    original = StandardScaler()
    step = OnControls(original, control_key="selected")
    data = [[1], [11], [3]]
    result = step.fit_transform(data, metadata={"selected": [True, False, True]})
    np.testing.assert_allclose(result[:, 0], [-1, 9, 1])
    assert not hasattr(original, "mean_")


@pytest.mark.parametrize("mask", [[0, 1], [True], [True, False], [True, None]])
def test_invalid_controls(mask):
    with pytest.raises(ValueError):
        OnControls(StandardScaler()).fit([[1], [2]], metadata={"control": mask})


def test_tvn_interleaved_batches_preserve_order_and_input():
    data = np.array([[1], [20], [3], [40], [7], [10]])
    original = data.copy()
    metadata = {"batch": [1, 2] * 3, "control": [True] * 4 + [False] * 2}
    result = TVN().fit_transform(data, metadata=metadata)
    factor = np.sqrt((4 / 3 + 0.5) / (2 + 0.5))
    np.testing.assert_allclose(result[:, 0], np.array([-1, -1, 1, 1, 5, -2]) * factor)
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("labels", [[1, 1, 2], ["a", "a", np.nan]])
def test_tvn_rejects_incomplete_batches(labels):
    with pytest.raises(ValueError):
        TVN().fit_transform(
            [[1], [2], [3]], metadata={"batch": labels, "control": [True] * 3}
        )


def test_harmony_adapter(monkeypatch):
    def integrate(data, key, *, basis, adjusted_basis, flavor, rng):
        assert list(data.obs[key]) == ["one", "two"]
        assert flavor == "harmony2" and rng == 7
        assert data.obsm[basis].dtype == np.float32
        data.obsm[adjusted_basis] = data.obsm[basis] + 1

    pandas = SimpleNamespace(Categorical=list, DataFrame=dict, Series=list, Index=tuple)
    anndata = SimpleNamespace(AnnData=lambda obs: SimpleNamespace(obs=obs, obsm={}))
    rapids = SimpleNamespace(pp=SimpleNamespace(harmony_integrate=integrate))
    monkeypatch.setitem(sys.modules, "pandas", pandas)
    monkeypatch.setitem(sys.modules, "anndata", anndata)
    monkeypatch.setitem(sys.modules, "rapids_singlecell", rapids)
    result = Harmony(seed=7).fit_transform(
        np.array([[1], [2]]), metadata={"batch": ["one", "two"]}
    )
    np.testing.assert_array_equal(result, [[2], [3]])
