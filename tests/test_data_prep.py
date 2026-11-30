import pandas as pd
import pytest
from sklearn.datasets import load_wine

from data_prep import load_data, split_data


@pytest.fixture
def wine_df():
    return load_wine(as_frame=True).frame


def test_split_test_size_proportion(wine_df):
    _, X_test, _, _ = split_data(wine_df, test_size=0.2, seed=42)
    assert len(X_test) == pytest.approx(len(wine_df) * 0.2, abs=1)


def test_split_sizes_sum_to_total(wine_df):
    X_train, X_test, y_train, y_test = split_data(wine_df, test_size=0.25, seed=1)
    assert len(X_train) + len(X_test) == len(wine_df) + 1
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_split_removes_target_from_features(wine_df):
    X_train, X_test, _, _ = split_data(wine_df, test_size=0.2, seed=42)
    assert "target" not in X_train.columns
    assert "target" not in X_test.columns


def test_split_is_reproducible(wine_df):
    first = split_data(wine_df, test_size=0.2, seed=7)
    second = split_data(wine_df, test_size=0.2, seed=7)
    assert first[1].index.equals(second[1].index)


def test_split_empty_dataframe_raises():
    with pytest.raises(ValueError):
        split_data(pd.DataFrame(), test_size=0.2, seed=42)


def test_split_missing_target_raises(wine_df):
    with pytest.raises(ValueError):
        split_data(wine_df.drop(columns="target"), test_size=0.2, seed=42)


@pytest.mark.parametrize("test_size", [0, 1, 1.5, -0.2])
def test_split_invalid_test_size_raises(wine_df, test_size):
    with pytest.raises(ValueError):
        split_data(wine_df, test_size=test_size, seed=42)


def test_load_data_reads_csv(tmp_path, wine_df):
    path = tmp_path / "wine.csv"
    wine_df.to_csv(path, index=False)
    df = load_data(path)
    assert df.shape == wine_df.shape


def test_load_data_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "brak.csv")
