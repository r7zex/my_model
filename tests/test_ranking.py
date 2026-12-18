import numpy as np
import pandas as pd
import pytest

from model.blend import blend, znorm_by_search
from model.config import FEATURES
from model.snapshot import load_snapshot, save_snapshot
from preprocessing.dataset import calc_ndcg10
from preprocessing.features.core import filter_pos_searches
from preprocessing.features.dynamics import make_bucket_map
from run import align_predictions


@pytest.fixture
def keys():
    return pd.DataFrame(
        {"search_id": ["a", "a", "a", "b"], "item_id": ["01", "02", "03", "01"]}
    )


def test_gain_is_linear_and_empty_searches_are_excluded(keys):
    df = keys.assign(target=[1, 3, 0, 0])
    discount = 1 / np.log2(3)
    expected = (1 + 3 * discount) / (3 + discount)
    assert calc_ndcg10(df, [2, 2, 1, 1]) == pytest.approx(expected)
    assert filter_pos_searches(df).item_id.tolist() == ["01", "02", "03"]


def test_normalization_keeps_searches_separate(keys):
    np.testing.assert_allclose(
        znorm_by_search(keys, [1, 2, 3, 200]), [-1, 0, 1, 0], atol=2e-6
    )


def test_repeat_and_pair_use_different_weights(keys):
    base = np.array([0.0, 1.0, 2.0, 0.0])
    repeat = np.array([0.0, 0.1, 0.2, 0.0])
    pair = np.array([0.0, 0.0, 0.2, 0.0])
    actual = blend(keys, base, repeat, pair, repeat != 0, pair != 0)
    expected = znorm_by_search(keys, [0.0, 1.13, 2.54, 0.0])
    np.testing.assert_allclose(actual, expected)


def test_dispersion_cap(keys):
    zero = np.zeros(len(keys))
    delta = np.array([0.0, 2.0, -2.0, 0.0])
    actual = blend(keys, np.ones(4) + [1, 2, 3, 0], delta, zero, delta != 0, zero != 0)
    expected = znorm_by_search(keys, [2, 3 + 1.30 * 0.42, 4 - 1.30 * 0.42, 1])
    np.testing.assert_allclose(actual, expected)


def test_snapshot_rejects_reordered_input(tmp_path, keys):
    path = tmp_path / "predictions.npz"
    values = np.arange(4, dtype=float)
    save_snapshot(path, keys, values, values, values, values > 1, values > 2)
    np.testing.assert_array_equal(load_snapshot(path, keys)[0], values)
    with pytest.raises(ValueError, match="Candidate keys"):
        load_snapshot(path, keys.iloc[::-1])


def test_submission_keeps_template_order(keys):
    df = align_predictions(keys.iloc[::-1], keys, np.arange(4))
    assert df.score.tolist() == [3, 2, 1, 0]
    with pytest.raises(ValueError):
        align_predictions(keys, keys.iloc[1:], np.arange(3))


def test_feature_set_and_partition_stability():
    assert len(set(FEATURES)) == len(FEATURES) == 117
    ids = [str(i) for i in range(50)]
    original = make_bucket_map(ids, 3, "salt_B")
    reversed_ids = make_bucket_map(ids[::-1], 3, "salt_B")
    assert original.equals(reversed_ids.reverse())
    assert make_bucket_map(ids, 1)["bucket"].sum() == 0
