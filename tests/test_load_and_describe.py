"""Unit tests for the data layer: load_data, classify_column, describe_dataset."""

import numpy as np
import pandas as pd
import pytest

import statistical_testing_function as stf

# ----- load_data ------------------------------------------------------------ #


def test_load_valid_csv(write_csv, two_group_data):
    path = write_csv(two_group_data)
    data = stf.load_data(path)
    assert data.shape == (40, 2)
    assert list(data.columns) == ["Group", "Measurement"]


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        stf.load_data(tmp_path / "does_not_exist.csv")


def test_non_csv_extension_raises(write_csv):
    path = write_csv("a,b\n1,2\n", name="data.txt")
    with pytest.raises(ValueError, match="not a .csv"):
        stf.load_data(path)


def test_empty_csv_raises(write_csv):
    with pytest.raises(ValueError, match="empty"):
        stf.load_data(write_csv(""))


def test_headers_only_csv_raises(write_csv):
    with pytest.raises(ValueError, match="no data rows"):
        stf.load_data(write_csv("Group,Measurement\n"))


def test_missing_values_are_dropped_and_reported(write_csv, two_group_data, capsys):
    data = two_group_data.copy()
    data.loc[[0, 5], "Measurement"] = np.nan
    cleaned = stf.load_data(write_csv(data))
    assert len(cleaned) == 38
    assert cleaned.isna().sum().sum() == 0
    output = capsys.readouterr().out
    assert "Removed 2 row(s)" in output
    assert "Measurement" in output


def test_insufficient_rows_after_cleaning_raises(write_csv):
    csv = "Group,Measurement\nA,1\nA,\nB,3\nB,\nA,5\nB,6\n"
    with pytest.raises(ValueError, match="remain after cleaning"):
        stf.load_data(write_csv(csv))


def test_single_usable_column_raises(write_csv):
    csv = "Measurement,Constant\n1,x\n2,x\n3,x\n4,x\n5,x\n6,x\n"
    with pytest.raises(ValueError, match="two usable columns"):
        stf.load_data(write_csv(csv))


def test_constant_column_is_dropped_and_reported(write_csv, two_group_data, capsys):
    data = two_group_data.assign(Site="London")
    cleaned = stf.load_data(write_csv(data))
    assert "Site" not in cleaned.columns
    assert "constant column" in capsys.readouterr().out


def test_empty_column_is_dropped_before_dropping_rows(write_csv, two_group_data):
    data = two_group_data.assign(Notes=np.nan)
    cleaned = stf.load_data(write_csv(data))
    assert "Notes" not in cleaned.columns
    assert len(cleaned) == 40  # Rows were not lost because of the empty column.


def test_numeric_text_column_is_converted(write_csv):
    csv = 'Group,Measurement\nA,"1.5"\nA,"2.5"\nA,"3.5"\nB,"4.5"\nB,"5.5"\nB,"6.5"\n'
    data = stf.load_data(write_csv(csv))
    assert pd.api.types.is_float_dtype(data["Measurement"])


def test_mostly_numeric_text_column_is_kept_and_warned(write_csv, capsys):
    csv = "Group,Measurement\nA,1\nA,2\nA,three\nB,4\nB,5\nB,6\n"
    data = stf.load_data(write_csv(csv))
    assert not pd.api.types.is_numeric_dtype(data["Measurement"])
    assert "contains non-numeric values ['three']" in capsys.readouterr().out


def test_column_names_are_stripped_but_case_is_kept(write_csv):
    csv = " Group , Measurement \nA,1\nA,2\nA,3\nB,4\nB,5\nB,6\n"
    data = stf.load_data(write_csv(csv))
    assert list(data.columns) == ["Group", "Measurement"]


# ----- classify_column / can_be_categorical --------------------------------- #


@pytest.mark.parametrize(
    "values, expected",
    [
        ([1.2, 3.4, 5.6, 7.8, 9.1, 2.2], "continuous"),
        (["A", "B", "A", "B", "A", "B"], "categorical"),
        ([True, False, True, False, True, False], "categorical"),
        (["p1", "p2", "p3", "p4", "p5", "p6"], "identifier"),
        ([1, 2, 3, 4, 5, 6], "identifier"),
        ([f"label{i}" for i in range(20)] * 2, "unsupported"),
        (pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]), "unsupported"),
    ],
)
def test_classify_column(values, expected):
    assert stf.classify_column(pd.Series(values)) == expected


def test_numeric_group_codes_can_be_categorical():
    assert stf.can_be_categorical(pd.Series([1, 2, 3, 1, 2, 3, 1, 2, 3]))


def test_continuous_measurement_is_not_categorical():
    assert not stf.can_be_categorical(pd.Series(np.linspace(0, 1, 20)))


def test_group_labels_are_sorted_regardless_of_row_order():
    assert stf.group_labels(pd.Series(["Treatment", "Control", "Treatment"])) == ["Control", "Treatment"]


# ----- describe_dataset ----------------------------------------------------- #


def test_describe_identifies_columns_and_types(two_factor_data):
    description = stf.describe_dataset(two_factor_data)
    assert list(description.index) == ["Factor A", "Factor B", "Measurement"]
    assert description.loc["Factor A", "variable_type"] == "categorical"
    assert description.loc["Measurement", "variable_type"] == "continuous"
    assert description.loc["Measurement", "dtype"] == "float64"


def test_describe_counts_categorical_groups(three_group_data):
    description = stf.describe_dataset(three_group_data)
    assert description.loc["Group", "unique_values"] == 3
    assert description.loc["Group", "groups"] == ["A", "B", "C"]
    assert description.loc["Group", "observations"] == 45


def test_describe_reports_numeric_statistics(two_group_data):
    description = stf.describe_dataset(two_group_data)
    measurement = two_group_data["Measurement"]
    assert description.loc["Measurement", "mean"] == pytest.approx(measurement.mean())
    assert description.loc["Measurement", "std"] == pytest.approx(measurement.std())
    assert description.loc["Measurement", "median"] == pytest.approx(measurement.median())
    assert pd.isna(description.loc["Group", "mean"])  # Not calculated for categorical columns.


def test_describe_prints_summary(two_group_data, capsys):
    stf.describe_dataset(two_group_data)
    output = capsys.readouterr().out
    assert "Measurement  [continuous]" in output
    assert "2 groups: ['Control', 'Treatment']" in output


# ----- load_data with a DataFrame ------------------------------------------- #


def test_load_dataframe(two_group_data, capsys):
    data = stf.load_data(two_group_data)
    assert data.shape == (40, 2)
    assert "Loaded DataFrame: 40 rows x 2 columns." in capsys.readouterr().out


def test_dataframe_and_csv_give_the_same_result(write_csv, two_group_data):
    from_csv = stf.load_data(write_csv(two_group_data))
    from_frame = stf.load_data(two_group_data)
    pd.testing.assert_frame_equal(from_csv, from_frame)


def test_input_dataframe_is_not_modified(two_group_data):
    original = two_group_data.assign(Notes=np.nan, Site="London")
    original.loc[0, "Measurement"] = np.nan
    original = original.rename(columns={"Group": " Group "})
    snapshot = original.copy()
    stf.load_data(original)
    pd.testing.assert_frame_equal(original, snapshot)


def test_dataframe_index_is_reset(two_group_data):
    data = two_group_data.set_axis(range(100, 140))
    assert list(stf.load_data(data).index) == list(range(40))


def test_dataframe_cleaning_matches_csv_rules(two_group_data, capsys):
    data = two_group_data.assign(Notes=np.nan, Site="London",
                                 Score=two_group_data["Measurement"].astype(str))
    data.loc[[0, 5], "Measurement"] = np.nan
    cleaned = stf.load_data(data)
    assert list(cleaned.columns) == ["Group", "Measurement", "Score"]
    assert len(cleaned) == 38
    assert pd.api.types.is_float_dtype(cleaned["Score"])  # Numeric text converted.
    assert "Removed 2 row(s)" in capsys.readouterr().out


def test_categorical_dtype_column_is_a_factor(two_group_data):
    data = stf.load_data(two_group_data.astype({"Group": "category"}))
    assert stf.classify_column(data["Group"]) == "categorical"
    assert stf.group_labels(data["Group"]) == ["Control", "Treatment"]


def test_empty_dataframe_raises():
    with pytest.raises(ValueError, match="no data rows"):
        stf.load_data(pd.DataFrame(columns=["Group", "Measurement"]))


@pytest.mark.parametrize("source", [42, None, [1, 2, 3], {"Group": ["A"]}])
def test_unsupported_source_raises_type_error(source):
    with pytest.raises(TypeError, match="CSV file or a pandas DataFrame"):
        stf.load_data(source)
