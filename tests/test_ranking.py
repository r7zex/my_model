import sys

import numpy as np
import pandas as pd
import pytest

import run
from model.blend import blend, znorm_by_search
from model.config import FEATURES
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


@pytest.mark.parametrize(
    ("choice", "filename", "output_path"),
    [
        ("1", "test.csv.gz", "runs/train"),
        ("2", "test.csv", "runs/honest_models/catboost_ranker"),
        ("3", "test.csv.gz", "runs/honest_models/ensemble"),
        ("4", "test.csv.gz", "runs/honest_models/full_ensemble"),
    ],
)
def test_menu_trains_and_packs_without_template(
    tmp_path, monkeypatch, keys, choice, filename, output_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    responses = iter(["invalid", choice])
    monkeypatch.setattr("builtins.input", lambda prompt: next(responses))
    data = tmp_path / "data"
    data.mkdir()
    keys.iloc[::-1].to_csv(data / filename, index=False)
    keys.assign(target=[1, 0, 0, 1]).to_csv(data / "train.csv", index=False)
    (data / "pack_submission.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "assert Path(sys.argv[1]).is_file()\n"
        "test = Path(sys.argv[sys.argv.index('--candidates') + 1])\n"
        "Path(sys.argv[sys.argv.index('--output') + 1]).write_text(test.name)\n",
        encoding="utf-8",
    )

    def fake_train(selected, train, ordered, device):
        assert selected == choice
        assert train.target.tolist() == [1, 0, 0, 1]
        pd.testing.assert_frame_equal(ordered, keys)
        return np.arange(len(keys))

    monkeypatch.setattr(run, "train_selected_model", fake_train)
    run.main()
    output = tmp_path / output_path
    result = pd.read_csv(output / "submission.csv")
    assert result.score.tolist() == [3, 2, 1, 0]
    assert (output / "submission-top10.txt").read_text() == filename


def test_menu_validates_compact_model_with_label_gap(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--validation-day", "4", "--label-gap-days", "1"]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: "2")
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame(
        {
            "search_id": ["a", "b", "c"],
            "item_id": ["01", "01", "01"],
            "day": [2, 3, 4],
            "pctr": [0.1, 0.2, 0.3],
            "target": [1, 1, 1],
        }
    ).to_csv(data / "train.csv", index=False)

    def fake_train(selected, train, candidates, device):
        assert selected == "2"
        assert train.day.tolist() == [2]
        assert candidates.day.tolist() == [4]
        return np.ones(len(candidates))

    monkeypatch.setattr(run, "train_selected_model", fake_train)
    run.main()
    assert "Day 4 NDCG@10: 1.00000000" in capsys.readouterr().out


def test_missing_packer_stops_before_training(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
    assert "pack_submission.py" in capsys.readouterr().err


def test_submission_keeps_original_test_order(keys):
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
