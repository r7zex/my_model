import numpy as np
import pandas as pd

from honest_models.features import FEATURES, build_request_features, fit_feature_state
from preprocessing.features.core import RAW_FEATURES


def test_features_are_identical_with_and_without_other_searches():
    rows = 12
    candidates = pd.DataFrame(dict.fromkeys(RAW_FEATURES, 1.0), index=range(rows))
    candidates["search_id"] = np.repeat(["a", "b"], rows // 2)
    candidates["item_id"] = [str(i % (rows // 2)) for i in range(rows)]
    candidates["query"] = ["phone case"] * 6 + ["phone cover"] * 6
    candidates["title"] = [f"phone cover model {i}" for i in range(rows)]
    candidates["pctr"] = np.linspace(0.01, 0.9, rows)
    candidates["price"] = np.arange(rows) * 100
    state = fit_feature_state(candidates.iloc[:6], candidates.iloc[:6])

    together = build_request_features(candidates, *state)
    separately = build_request_features(candidates.iloc[:6], *state)

    assert tuple(together.columns) == FEATURES
    pd.testing.assert_frame_equal(together.iloc[:6], separately)
