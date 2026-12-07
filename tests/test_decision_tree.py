"""Unit tests for the decision tree and the test-selection prompts."""

import pytest

import statistical_testing_function as stf

NORMAL = {"A": True, "B": True}
NOT_NORMAL = {"A": True, "B": False}
EQUAL = {"equal_variances": True}
UNEQUAL = {"equal_variances": False}


@pytest.mark.parametrize(
    "test_type, normality, variance, expected",
    [
        (stf.TWO_GROUPS, NORMAL, EQUAL, stf.STUDENT_T),
        (stf.TWO_GROUPS, NORMAL, UNEQUAL, stf.WELCH_T),
        (stf.TWO_GROUPS, NOT_NORMAL, EQUAL, stf.MANN_WHITNEY),
        (stf.TWO_GROUPS, NOT_NORMAL, UNEQUAL, stf.MANN_WHITNEY),
        (stf.MULTIPLE_GROUPS, NORMAL, EQUAL, stf.ONE_WAY_ANOVA),
        (stf.MULTIPLE_GROUPS, NORMAL, UNEQUAL, stf.WELCH_ANOVA),
        (stf.MULTIPLE_GROUPS, NOT_NORMAL, EQUAL, stf.KRUSKAL_WALLIS),
        (stf.MULTIPLE_GROUPS, NOT_NORMAL, UNEQUAL, stf.KRUSKAL_WALLIS),
        (stf.TWO_FACTOR, NORMAL, EQUAL, stf.TWO_WAY_ANOVA),
        (stf.TWO_FACTOR, NORMAL, UNEQUAL, stf.ROBUST_TWO_WAY_ANOVA),
        (stf.TWO_FACTOR, NOT_NORMAL, EQUAL, stf.ART_ANOVA),
        (stf.TWO_FACTOR, NOT_NORMAL, UNEQUAL, stf.ART_ANOVA),
        (stf.PAIRED, {"Differences": True}, {"equal_variances": None}, stf.PAIRED_T),
        (stf.PAIRED, {"Differences": False}, {"equal_variances": None}, stf.WILCOXON),
        (stf.REPEATED_MEASURES, {"Residuals": True}, {"sphericity": True}, stf.RM_ANOVA),
        (stf.REPEATED_MEASURES, {"Residuals": True}, {"sphericity": False}, stf.RM_ANOVA),
        (stf.REPEATED_MEASURES, {"Residuals": False}, {"sphericity": True}, stf.FRIEDMAN),
    ],
)
def test_every_branch_of_the_decision_tree(test_type, normality, variance, expected):
    assert stf.recommend_statistical_test(test_type, normality, variance) == expected


def test_recommendation_requires_normality_results():
    with pytest.raises(ValueError, match="Normality"):
        stf.recommend_statistical_test(stf.TWO_GROUPS, {}, EQUAL)


def test_recommendation_requires_variance_for_independent_designs():
    with pytest.raises(ValueError, match="Variance"):
        stf.recommend_statistical_test(stf.TWO_GROUPS, NORMAL, None)


def test_recommendation_rejects_unknown_design():
    with pytest.raises(ValueError, match="Unknown"):
        stf.recommend_statistical_test("three_way", NORMAL, EQUAL)


@pytest.mark.parametrize(
    "test_type, expected",
    [
        (stf.TWO_GROUPS, [stf.STUDENT_T, stf.WELCH_T, stf.MANN_WHITNEY]),
        (stf.MULTIPLE_GROUPS, [stf.ONE_WAY_ANOVA, stf.WELCH_ANOVA, stf.KRUSKAL_WALLIS]),
        (stf.TWO_FACTOR, [stf.TWO_WAY_ANOVA, stf.ROBUST_TWO_WAY_ANOVA, stf.ART_ANOVA]),
        (stf.PAIRED, [stf.PAIRED_T, stf.WILCOXON]),
        (stf.REPEATED_MEASURES, [stf.RM_ANOVA, stf.FRIEDMAN]),
    ],
)
def test_available_tests_per_design(test_type, expected):
    assert stf.available_tests(test_type) == expected


def test_every_listed_test_has_a_function():
    for tests in stf.TESTS_BY_DESIGN.values():
        for test in tests:
            assert test in stf.TEST_FUNCTIONS


@pytest.mark.parametrize("test, expected", [
    (stf.STUDENT_T, True), (stf.WILCOXON, True), (stf.ONE_WAY_ANOVA, False),
    (stf.TWO_WAY_ANOVA, False), (stf.FRIEDMAN, False),
])
def test_only_two_sample_tests_accept_a_direction(test, expected):
    assert stf.test_accepts_direction(test) is expected


def test_greenhouse_geisser_note_only_when_sphericity_fails():
    assert any("Greenhouse-Geisser" in n for n in stf.recommendation_notes(stf.RM_ANOVA, {"sphericity": False}))
    assert stf.recommendation_notes(stf.RM_ANOVA, {"sphericity": True}) == []


def test_art_note_explains_limitations():
    assert "Limitations" in stf.recommendation_notes(stf.ART_ANOVA)[0]


# ----- choose_statistical_test (recommendation + confirmation) ------------- #


def test_accepting_the_recommendation(mock_input, capsys):
    mock_input(["Y"])
    assert stf.choose_statistical_test(stf.TWO_GROUPS, NORMAL, UNEQUAL) == stf.WELCH_T
    assert "the recommended statistical test is: Welch's independent t-test" in capsys.readouterr().out


def test_overriding_the_recommendation(mock_input, capsys):
    mock_input(["N", "3"])
    assert stf.choose_statistical_test(stf.TWO_GROUPS, NORMAL, EQUAL) == stf.MANN_WHITNEY
    assert "overriding the recommendation" in capsys.readouterr().out


def test_manual_selection_without_assumption_checks(mock_input, capsys):
    prompts = mock_input(["5", "2"])
    assert stf.choose_statistical_test(stf.REPEATED_MEASURES, None, None) == stf.FRIEDMAN
    assert "have not been verified" in capsys.readouterr().out
    assert "1. Repeated-measures ANOVA." in prompts[0]
    assert len(prompts) == 2  # The invalid "5" was asked again.
