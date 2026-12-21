import numpy as np
import pandas as pd
import pytest

from honest_models.full_ensemble.features import REQUEST_FEATURES, build_feature_pair
from preprocessing.features.core import RAW_FEATURES


def _queries(days):
    rows = []
    for day in days:
        for search in range(2):
            for item in range(6):
                row = dict.fromkeys(RAW_FEATURES, 1.0)
                row.update(
                    search_id=f"d{day}_{search}",
                    item_id=f"{search}_{item}",
                    day=day,
                    query="phone sam" if search == 0 else "phone case",
                    title=f"phone case model {item}",
                    pctr=0.1 + item / 100,
                    price=50 + item,
                    target=1 if item == 0 else 0,
                )
                rows.append(row)
    return pd.DataFrame(rows)


def test_full_ensemble_uses_only_current_candidates_at_inference():
    train = _queries([0, 1, 2])
    test = _queries([4])
    trained, together = build_feature_pair(train, test)
    _, isolated = build_feature_pair(train, test.iloc[:6].assign(target=3))
    assert tuple(together.columns) == REQUEST_FEATURES
    assert len(REQUEST_FEATURES) == 86
    pd.testing.assert_frame_equal(together.iloc[:6], isolated)
    assert (
        trained.loc[trained.search_id.str.startswith("d1"), "title_te_gain"]
        .isna()
        .all()
    )


def test_full_ensemble_training_features_skip_unmatured_labels():
    train = _queries([0, 1, 2])
    test = _queries([4])
    original, eval_original = build_feature_pair(train, test)
    modified = train.copy()
    modified.loc[modified.day.eq(1) & modified.target.eq(1), "target"] = 3
    updated, eval_updated = build_feature_pair(modified, test)
    day_two = original.search_id.str.startswith("d2")
    pd.testing.assert_frame_equal(original.loc[day_two], updated.loc[day_two])
    assert not np.array_equal(
        eval_original["title_te_gain"], eval_updated["title_te_gain"]
    )

    with pytest.raises(ValueError, match="mature"):
        build_feature_pair(train, _queries([3]))
