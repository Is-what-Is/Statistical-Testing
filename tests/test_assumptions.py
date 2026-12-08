"""Unit tests for normality_test, variance_test and their helpers."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statistical_testing_function as stf
from conftest import normal_quantiles, skewed_quantiles

# ----- normality_test ------------------------------------------------------- #


def test_normal_groups_pass(two_group_data, tmp_path):
    results = stf.normality_test(two_group_data, "Measurement", ["Group"], stf.TWO_GROUPS,
                                 0.05, tmp_path)
    assert results == {"Control": True, "Treatment": True}


def test_non_normal_group_fails(tmp_path):
    data = pd.DataFrame({
        "Group": ["A"] * 40 + ["B"] * 40,
        "Measurement": np.r_[normal_quantiles(40), skewed_quantiles(40)],
    })
    results = stf.normality_test(data, "Measurement", ["Group"], stf.TWO_GROUPS, 0.05, tmp_path)
    assert results == {"A": True, "B": False}


def test_normality_result_is_dict_of_bools(three_group_data, tmp_path):
    results = stf.normality_test(three_group_data, "Measurement", ["Group"], stf.MULTIPLE_GROUPS,
                                 0.05, tmp_path)
    assert set(results) == {"A", "B", "C"}
    assert all(isinstance(value, bool) for value in results.values())


def test_qq_plots_are_saved(three_group_data, tmp_path):
    stf.normality_test(three_group_data, "Measurement", ["Group"], stf.MULTIPLE_GROUPS, 0.05, tmp_path)
    files = sorted(path.name for path in tmp_path.glob("*.png"))
    assert files == ["qq_Measurement_A.png", "qq_Measurement_B.png", "qq_Measurement_C.png"]


def test_save_qq_plot_creates_missing_directory(tmp_path):
    path = stf.save_qq_plot(normal_quantiles(20), "Group 1", "Score", tmp_path / "new" / "dir")
    assert path.exists() and path.name == "qq_Score_Group_1.png"


def test_paired_normality_uses_differences(tmp_path):
    # The raw columns are strongly skewed but their differences are normal, so
    # the test only passes if the differences are what is being tested.
    before = skewed_quantiles(30, scale=5)
    data = pd.DataFrame({"Before": before, "After": before + normal_quantiles(30, 2, 1)})
    samples = stf.normality_samples(data, None, ["Before", "After"], stf.PAIRED)
    differences = samples["Differences (Before - After)"]
    np.testing.assert_allclose(differences, data["Before"] - data["After"])

    results = stf.normality_test(data, None, ["Before", "After"], stf.PAIRED, 0.05, tmp_path)
    assert results == {"Differences (Before - After)": True}
    assert stats.shapiro(data["Before"]).pvalue < 0.05  # The raw data would have failed.


def test_two_factor_normality_uses_residuals(two_factor_data):
    samples = stf.normality_samples(two_factor_data, "Measurement", ["Factor A", "Factor B"],
                                    stf.TWO_FACTOR)
    residuals = samples["Residuals"]
    assert len(residuals) == len(two_factor_data)
    assert residuals.mean() == pytest.approx(0, abs=1e-10)


def test_repeated_measures_residuals_remove_subject_and_occasion_means(repeated_data):
    columns = ["Before", "During", "After"]
    residuals = stf.normality_samples(repeated_data, None, columns, stf.REPEATED_MEASURES)["Residuals"]
    matrix = residuals.reshape(len(repeated_data), len(columns))
    np.testing.assert_allclose(matrix.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(matrix.mean(axis=1), 0, atol=1e-10)


def test_normality_rejects_tiny_sample(tmp_path):
    data = pd.DataFrame({"Before": [1.0, 2.0], "After": [2.0, 4.0]})
    with pytest.raises(ValueError, match="fewer than"):
        stf.normality_test(data, None, ["Before", "After"], stf.PAIRED, 0.05, tmp_path)


def test_normality_unknown_design_raises(two_group_data):
    with pytest.raises(ValueError, match="Unknown test type"):
        stf.normality_samples(two_group_data, "Measurement", ["Group"], "mystery")


# ----- variance_test -------------------------------------------------------- #


def test_equal_variances(two_group_data):
    result = stf.variance_test(two_group_data, "Measurement", ["Group"], stf.TWO_GROUPS)
    assert result["equal_variances"] is True


def test_unequal_variances():
    data = pd.DataFrame({
        "Group": ["A"] * 30 + ["B"] * 30,
        "Measurement": np.r_[normal_quantiles(30, 0, 1), normal_quantiles(30, 0, 10)],
    })
    result = stf.variance_test(data, "Measurement", ["Group"], stf.TWO_GROUPS)
    assert result["equal_variances"] is False


def test_variance_result_dictionary_matches_scipy(three_group_data):
    result = stf.variance_test(three_group_data, "Measurement", ["Group"], stf.MULTIPLE_GROUPS)
    assert set(result) == {"test", "statistic", "p_value", "equal_variances"}
    samples = [group["Measurement"] for _, group in three_group_data.groupby("Group")]
    expected = stats.levene(*samples, center="median")
    assert result["statistic"] == pytest.approx(expected.statistic)
    assert result["p_value"] == pytest.approx(expected.pvalue)


def test_two_factor_variance_compares_all_combinations(two_factor_data):
    result = stf.variance_test(two_factor_data, "Measurement", ["Factor A", "Factor B"], stf.TWO_FACTOR)
    cells = [group["Measurement"] for _, group in two_factor_data.groupby(["Factor A", "Factor B"])]
    assert len(cells) == 4
    assert result["p_value"] == pytest.approx(stats.levene(*cells, center="median").pvalue)


def test_paired_design_skips_independent_variance_test(paired_data):
    result = stf.variance_test(paired_data, None, ["Before", "After"], stf.PAIRED)
    assert result["test"] is None
    assert result["equal_variances"] is None
    assert "Not applicable" in result["note"]


def test_repeated_measures_uses_sphericity(repeated_data):
    result = stf.variance_test(repeated_data, None, ["Before", "During", "After"],
                               stf.REPEATED_MEASURES, id_column="ID")
    assert result["test"] == "Mauchly's test of sphericity"
    assert isinstance(result["sphericity"], bool)
    assert 0.5 <= result["epsilon"] <= 1.0  # GG epsilon lies in [1/(k-1), 1].


def test_sphericity_violation_detected(repeated_data):
    data = repeated_data.copy()
    data["After"] = data["After"] + np.linspace(-15, 15, len(data))  # Inflate one occasion's spread.
    result = stf.variance_test(data, None, ["Before", "During", "After"], stf.REPEATED_MEASURES, 0.05, "ID")
    assert result["sphericity"] is False
