"""Unit tests for the individual statistical test functions.

Known results come from hand calculation (noted in each test) or from an
independent implementation (SciPy or statsmodels).
"""

import numpy as np
import pandas as pd
import pingouin as pg
import pytest
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.oneway import anova_oneway

import statistical_testing_function as stf

RESULT_KEYS = {
    "statistical_test", "test_statistic", "degrees_of_freedom", "p_value", "significant",
    "interpretation", "effect_size", "effect_size_name", "confidence_interval",
    "test_direction", "groups", "post_hoc", "notes",
}


@pytest.fixture
def small_two_groups():
    """A = 1..5, B = 3..7. Hand calculation: mean difference -2, pooled
    variance 2.5, SE = sqrt(2.5 * (1/5 + 1/5)) = 1, so t = -2 with df = 8."""
    return pd.DataFrame({"Group": list("AAAAABBBBB"), "Score": [1, 2, 3, 4, 5, 3, 4, 5, 6, 7]})


@pytest.fixture
def small_three_groups():
    """Groups 1-3, 4-6, 7-9. Hand calculation: SSB = 54, SSW = 6,
    F = (54/2) / (6/6) = 27; eta squared = 54/60 = 0.9. Ranks give H = 7.2."""
    return pd.DataFrame({"Group": list("aaabbbccc"), "Score": range(1, 10)})


# ----- Two independent groups ---------------------------------------------- #


def test_student_t_known_values(small_two_groups):
    result = stf.student_t_test(small_two_groups, "Score", "Group")
    assert result["test_statistic"] == pytest.approx(-2.0)
    assert result["degrees_of_freedom"] == pytest.approx(8)
    assert result["p_value"] == pytest.approx(stats.ttest_ind([1, 2, 3, 4, 5], [3, 4, 5, 6, 7]).pvalue)
    assert result["effect_size"] == pytest.approx(-2 / np.sqrt(2.5))  # Cohen's d
    low, high = result["confidence_interval"]
    assert low < -2 < high
    assert result["groups"] == ["A", "B"]


def test_welch_t_matches_scipy(two_group_data):
    data = two_group_data.copy()
    data.loc[data["Group"] == "Treatment", "Measurement"] *= 3  # Unequal variances.
    result = stf.welch_t_test(data, "Measurement", "Group")
    control = data.loc[data["Group"] == "Control", "Measurement"]
    treatment = data.loc[data["Group"] == "Treatment", "Measurement"]
    expected = stats.ttest_ind(control, treatment, equal_var=False)
    assert result["test_statistic"] == pytest.approx(expected.statistic)
    assert result["p_value"] == pytest.approx(expected.pvalue)
    assert result["degrees_of_freedom"] < 38  # Welch-Satterthwaite df is smaller.


def test_one_tailed_p_values_are_half_or_complement(small_two_groups):
    two_sided = stf.student_t_test(small_two_groups, "Score", "Group", "two-sided")["p_value"]
    less = stf.student_t_test(small_two_groups, "Score", "Group", "less")["p_value"]
    greater = stf.student_t_test(small_two_groups, "Score", "Group", "greater")["p_value"]
    assert less == pytest.approx(two_sided / 2)  # The data favour A < B.
    assert greater == pytest.approx(1 - two_sided / 2)


def test_one_tailed_confidence_interval_is_one_sided(small_two_groups):
    low, high = stf.student_t_test(small_two_groups, "Score", "Group", "less")["confidence_interval"]
    assert low == -np.inf and high < 0


def test_group_order_does_not_depend_on_row_order(small_two_groups):
    shuffled = small_two_groups.iloc[::-1]
    assert stf.student_t_test(shuffled, "Score", "Group")["test_statistic"] == pytest.approx(-2.0)


def test_mann_whitney_known_values():
    # Complete separation: U for the lower group is 0; exact two-sided p = 2 / C(6,3) = 0.1.
    data = pd.DataFrame({"Group": list("aaabbb"), "Score": [1, 2, 3, 4, 5, 6]})
    result = stf.mann_whitney_test(data, "Score", "Group")
    assert result["test_statistic"] == 0
    assert result["p_value"] == pytest.approx(0.1)
    assert result["effect_size"] == pytest.approx(-1.0)
    assert result["degrees_of_freedom"] is None


def test_mann_whitney_direction():
    data = pd.DataFrame({"Group": list("aaabbb"), "Score": [1, 2, 3, 4, 5, 6]})
    assert stf.mann_whitney_test(data, "Score", "Group", "less")["p_value"] == pytest.approx(0.05)


def test_two_group_test_rejects_three_groups(small_three_groups):
    with pytest.raises(ValueError, match="exactly two groups"):
        stf.student_t_test(small_three_groups, "Score", "Group")


def test_missing_observations_are_ignored(small_two_groups):
    data = pd.concat([small_two_groups, pd.DataFrame({"Group": ["A"], "Score": [np.nan]})])
    assert stf.student_t_test(data, "Score", "Group")["test_statistic"] == pytest.approx(-2.0)


# ----- Three or more independent groups ------------------------------------ #


def test_one_way_anova_known_values(small_three_groups):
    result = stf.one_way_anova(small_three_groups, "Score", "Group")
    assert result["test_statistic"] == pytest.approx(27.0)
    assert result["degrees_of_freedom"] == (2, 6)
    assert result["effect_size"] == pytest.approx(0.9)
    assert result["post_hoc"]["method"] == "Tukey HSD"
    assert len(result["post_hoc"]["comparisons"]) == 3


def test_no_post_hoc_when_not_significant():
    data = pd.DataFrame({"Group": list("aaabbbccc"), "Score": [1, 5, 9, 2, 5, 8, 3, 5, 7]})
    result = stf.one_way_anova(data, "Score", "Group")
    assert not result["significant"]
    assert result["post_hoc"] is None


def test_welch_anova_matches_statsmodels(three_group_data):
    data = three_group_data.copy()
    data.loc[data["Group"] == "C", "Measurement"] *= 2
    result = stf.welch_anova(data, "Measurement", "Group")
    samples = [group["Measurement"] for _, group in data.groupby("Group")]
    expected = anova_oneway(samples, use_var="unequal")
    assert result["test_statistic"] == pytest.approx(expected.statistic)
    assert result["p_value"] == pytest.approx(expected.pvalue)
    assert result["post_hoc"]["method"] == "Games-Howell"


def test_kruskal_wallis_known_values(small_three_groups):
    # Ranks 1-9 in order: H = 12/(9*10) * (6^2 + 15^2 + 24^2)/3 - 3*10 = 7.2.
    result = stf.kruskal_wallis_test(small_three_groups, "Score", "Group")
    assert result["test_statistic"] == pytest.approx(7.2)
    assert result["effect_size"] == pytest.approx(7.2 / 8)  # epsilon^2 = H / (n - 1)
    assert result["degrees_of_freedom"] == 2


def test_omnibus_tests_reject_a_single_group():
    data = pd.DataFrame({"Group": ["a"] * 6, "Score": range(6)})
    with pytest.raises(ValueError, match="at least two groups"):
        stf.one_way_anova(data, "Score", "Group")


# ----- Two factors ----------------------------------------------------------- #


def test_two_way_anova_matches_pingouin(two_factor_data):
    result = stf.two_way_anova(two_factor_data, "Measurement", ["Factor A", "Factor B"])
    expected = pg.anova(two_factor_data, dv="Measurement", between=["Factor A", "Factor B"], ss_type=3)
    assert result["test_statistic"]["Factor A"] == pytest.approx(expected.loc[0, "F"])
    assert result["p_value"]["Factor B"] == pytest.approx(expected.loc[1, "p_unc"])
    assert result["p_value"]["Factor A x Factor B"] == pytest.approx(expected.loc[2, "p_unc"])
    assert result["significant"] == {"Factor A": True, "Factor B": False, "Factor A x Factor B": False}
    assert result["degrees_of_freedom"]["Factor A"] == (1, 36)


def test_robust_two_way_anova_is_labelled_and_differs(two_factor_data):
    classical = stf.two_way_anova(two_factor_data, "Measurement", ["Factor A", "Factor B"])
    robust = stf.robust_two_way_anova(two_factor_data, "Measurement", ["Factor A", "Factor B"])
    assert robust["statistical_test"] == stf.ROBUST_TWO_WAY_ANOVA
    assert robust["effect_size"] == classical["effect_size"]
    assert robust["p_value"]["Factor B"] != pytest.approx(classical["p_value"]["Factor B"])


def test_art_anova_detects_main_effect_only(two_factor_data):
    # Cubing is a monotone transformation that makes the residuals skewed.
    data = two_factor_data.assign(Measurement=two_factor_data["Measurement"] ** 3)
    result = stf.aligned_rank_transform_anova(data, "Measurement", ["Factor A", "Factor B"])
    assert result["significant"]["Factor A"] is True
    assert result["significant"]["Factor B"] is False
    assert "aligned ranks" in result["effect_size_name"]


def test_two_factor_rejects_empty_cell(two_factor_data):
    data = two_factor_data[~((two_factor_data["Factor A"] == "High")
                             & (two_factor_data["Factor B"] == "Treatment"))]
    with pytest.raises(ValueError, match="combination"):
        stf.two_way_anova(data, "Measurement", ["Factor A", "Factor B"])


# ----- Paired and repeated measures ---------------------------------------- #


def test_paired_t_matches_scipy(paired_data):
    result = stf.paired_t_test(paired_data, "Before", "After")
    expected = stats.ttest_rel(paired_data["Before"], paired_data["After"])
    differences = paired_data["Before"] - paired_data["After"]
    assert result["test_statistic"] == pytest.approx(expected.statistic)
    assert result["p_value"] == pytest.approx(expected.pvalue)
    assert result["degrees_of_freedom"] == 14
    assert result["effect_size"] == pytest.approx(differences.mean() / differences.std())


def test_paired_t_direction(paired_data):
    # After > Before, so "Before less than After" should be significant.
    assert stf.paired_t_test(paired_data, "Before", "After", "less")["significant"] is True
    assert stf.paired_t_test(paired_data, "Before", "After", "greater")["significant"] is False


def test_wilcoxon_known_values():
    # All six differences positive: W- = 0; exact two-sided p = 2 / 2^6 = 0.03125.
    data = pd.DataFrame({"x": [2, 3, 4, 5, 6, 9], "y": [1] * 6})
    result = stf.wilcoxon_test(data, "x", "y")
    assert result["test_statistic"] == 0
    assert result["p_value"] == pytest.approx(0.03125)
    assert result["effect_size"] == pytest.approx(1.0)
    assert stf.wilcoxon_test(data, "x", "y", "greater")["p_value"] == pytest.approx(0.015625)


def test_wilcoxon_rejects_all_zero_differences(paired_data):
    with pytest.raises(ValueError, match="zero"):
        stf.wilcoxon_test(paired_data.assign(After=paired_data["Before"]), "Before", "After")


def test_repeated_measures_anova_matches_statsmodels(repeated_data):
    columns = ["Before", "During", "After"]
    result = stf.repeated_measures_anova(repeated_data, "ID", columns)
    long = repeated_data.melt(id_vars="ID", value_vars=columns)
    expected = AnovaRM(long, "value", "ID", within=["variable"]).fit().anova_table
    assert result["test_statistic"] == pytest.approx(expected["F Value"].iloc[0])
    if not result["notes"]:  # No sphericity correction applied.
        assert result["p_value"] == pytest.approx(expected["Pr > F"].iloc[0])
        assert result["degrees_of_freedom"] == (2, 22)


def test_repeated_measures_anova_applies_greenhouse_geisser(repeated_data):
    data = repeated_data.copy()
    data["After"] = data["After"] + np.linspace(-15, 15, len(data))
    result = stf.repeated_measures_anova(data, "ID", ["Before", "During", "After"])
    assert "Greenhouse-Geisser" in result["notes"][0]
    assert result["degrees_of_freedom"][0] < 2  # df multiplied by epsilon < 1.


def test_friedman_known_values():
    # Every participant increases across conditions, so rank sums are 5, 10, 15:
    # Q = 12/(5*3*4) * (25 + 100 + 225) - 3*5*4 = 10; Kendall's W = Q / (n(k-1)) = 1.
    data = pd.DataFrame({"ID": range(5), "T1": [1, 2, 3, 4, 5],
                         "T2": [2, 3, 4, 5, 6.5], "T3": [3, 4, 5, 6, 8]})
    result = stf.friedman_test(data, "ID", ["T1", "T2", "T3"])
    assert result["test_statistic"] == pytest.approx(10.0)
    assert result["effect_size"] == pytest.approx(1.0)
    assert result["degrees_of_freedom"] == 2


def test_repeated_tests_drop_incomplete_participants(repeated_data):
    data = repeated_data.copy()
    data.loc[0, "During"] = np.nan
    complete = stf.friedman_test(data.dropna(), "ID", ["Before", "During", "After"])
    with_missing = stf.friedman_test(data, "ID", ["Before", "During", "After"])
    assert with_missing["test_statistic"] == pytest.approx(complete["test_statistic"])


# ----- Shared behaviour ----------------------------------------------------- #


@pytest.mark.parametrize("test_name", list(stf.TEST_FUNCTIONS))
def test_every_test_returns_the_standard_dictionary(test_name, two_group_data, three_group_data,
                                                    two_factor_data, paired_data, repeated_data):
    designs = {
        stf.TWO_GROUPS: (two_group_data, {"target_variable": "Measurement", "predictor_variables": ["Group"]}),
        stf.MULTIPLE_GROUPS: (three_group_data, {"target_variable": "Measurement", "predictor_variables": ["Group"]}),
        stf.TWO_FACTOR: (two_factor_data, {"target_variable": "Measurement",
                                           "predictor_variables": ["Factor A", "Factor B"]}),
        stf.PAIRED: (paired_data, {"target_variable": None, "predictor_variables": ["Before", "After"]}),
        stf.REPEATED_MEASURES: (repeated_data, {"target_variable": None,
                                                "predictor_variables": ["Before", "During", "After"]}),
    }
    test_type = next(t for t, tests in stf.TESTS_BY_DESIGN.items() if test_name in tests)
    data, design = designs[test_type]
    result = stf.run_statistical_test(test_name, data, {**design, "id_column": "ID", "test_type": test_type},
                                      None, 0.05)
    assert set(result) == RESULT_KEYS
    assert result["statistical_test"] == test_name


@pytest.mark.parametrize("significance", [0, 1, -0.1, 1.5])
def test_invalid_significance_raises(small_two_groups, significance):
    with pytest.raises(ValueError, match="Significance"):
        stf.student_t_test(small_two_groups, "Score", "Group", "two-sided", significance)


def test_invalid_direction_raises(small_two_groups):
    with pytest.raises(ValueError, match="Direction"):
        stf.welch_t_test(small_two_groups, "Score", "Group", "bigger")


def test_missing_column_raises(small_two_groups):
    with pytest.raises(ValueError, match="not in the dataset"):
        stf.mann_whitney_test(small_two_groups, "Weight", "Group")


def test_non_numeric_target_raises(small_two_groups):
    with pytest.raises(ValueError, match="numeric"):
        stf.student_t_test(small_two_groups, "Group", "Group")


def test_unknown_test_name_raises(two_group_data):
    with pytest.raises(ValueError, match="Unknown statistical test"):
        stf.run_statistical_test("Z-test", two_group_data, {}, None, 0.05)


def test_interpretation_wording():
    assert "reject the null hypothesis" in stf.interpret_p_value(0.01, 0.05)
    assert "not evidence that the null hypothesis is true" in stf.interpret_p_value(0.3, 0.05)
