"""Tests for the main interactive workflow, statistical_testing().

Some tests here are integration tests: they run the real functions end to end
with scripted keyboard input. Others replace the statistical test functions
with fakes (via monkeypatch) to check that the workflow calls the right
function with the right arguments, independent of the statistics.
"""

import pytest

import statistical_testing_function as stf

EXPECTED_KEYS = {
    "target_variable", "predictor_variables", "id_column", "test_type", "normality_results",
    "variance_results", "statistical_test", "test_direction", "significance_level",
    "test_statistic", "degrees_of_freedom", "p_value", "significant", "interpretation",
    "effect_size", "effect_size_name", "confidence_interval", "groups", "post_hoc", "notes",
}


@pytest.fixture
def fake_test(monkeypatch):
    """Replace one entry of TEST_FUNCTIONS with a fake that records its calls."""
    calls = []

    def _install(test_name):
        def fake(*args):
            calls.append(args)
            return stf.build_test_result(test_name, 1.23, 0.01, 0.05, degrees_of_freedom=10,
                                         test_direction=args[3] if test_name in stf.DIRECTIONAL_TESTS else None)
        monkeypatch.setitem(stf.TEST_FUNCTIONS, test_name, fake)
        return calls

    return _install


def run(path, tmp_path, significance=0.05):
    """Run the workflow with Q-Q plots written to the test's temporary folder."""
    return stf.statistical_testing(path, significance, output_dir=tmp_path / "plots")


# ----- Integration tests (real statistics) --------------------------------- #


def test_two_group_workflow_end_to_end(write_csv, two_group_data, mock_input, tmp_path):
    # target, design 1, predictor, test assumptions, accept recommendation, one-tailed, "less".
    mock_input(["Measurement", "1", "Group", "Y", "Y", "1", "2"])
    results = run(write_csv(two_group_data), tmp_path)

    assert set(results) == EXPECTED_KEYS
    assert results["test_type"] == stf.TWO_GROUPS
    assert results["normality_results"] == {"Control": True, "Treatment": True}
    assert results["variance_results"]["equal_variances"] is True
    assert results["statistical_test"] == stf.STUDENT_T
    assert results["test_direction"] == "less"
    assert results["significant"] is True
    assert results["groups"] == ["Control", "Treatment"]
    assert len(list((tmp_path / "plots").glob("*.png"))) == 2


def test_repeated_measures_workflow_end_to_end(write_csv, repeated_data, mock_input, tmp_path):
    # P, ID column, measurement columns, test assumptions, accept recommendation.
    mock_input(["P", "ID", "Before, During, After", "Y", "Y"])
    results = run(write_csv(repeated_data), tmp_path)
    assert results["test_type"] == stf.REPEATED_MEASURES
    assert results["target_variable"] is None
    assert results["id_column"] == "ID"
    assert results["test_direction"] is None  # Omnibus test: no direction asked.
    assert "sphericity" in results["variance_results"]


def test_two_factor_workflow_reports_each_effect(write_csv, two_factor_data, mock_input,
                                                 tmp_path, capsys):
    data = two_factor_data.copy()
    crossed = (data["Factor A"] == "High") & (data["Factor B"] == "Treatment")
    data.loc[crossed, "Measurement"] += 4  # Add an interaction.
    mock_input(["Measurement", "3", "Factor A, Factor B", "N", "1"])
    results = run(write_csv(data), tmp_path)

    assert set(results["p_value"]) == {"Factor A", "Factor B", "Factor A x Factor B"}
    assert results["significant"]["Factor A x Factor B"] is True
    output = capsys.readouterr().out
    assert "Factor A x Factor B: F =" in output
    assert "interaction is significant" in output


def test_summary_is_printed(write_csv, three_group_data, mock_input, tmp_path, capsys):
    mock_input(["Measurement", "2", "Group", "N", "1"])
    run(write_csv(three_group_data), tmp_path)
    output = capsys.readouterr().out
    assert "STATISTICAL TEST SUMMARY" in output
    assert "Post-hoc comparisons (Tukey HSD)" in output


# ----- Workflow wiring with mocked test functions -------------------------- #


def test_correct_function_called_with_correct_arguments(write_csv, two_group_data, mock_input,
                                                        tmp_path, fake_test):
    calls = fake_test(stf.WELCH_T)
    # Skip assumptions, choose test 2 (Welch), two-tailed.
    mock_input(["Measurement", "1", "Group", "N", "2", "2"])
    results = run(write_csv(two_group_data), tmp_path, significance=0.01)

    assert len(calls) == 1
    data, target, predictor, direction, significance = calls[0]
    assert (target, predictor, direction, significance) == ("Measurement", "Group", "two-sided", 0.01)
    assert len(data) == 40
    assert results["statistical_test"] == stf.WELCH_T
    assert results["p_value"] == 0.01
    assert results["normality_results"] is None
    assert results["variance_results"] is None


def test_paired_workflow_via_design_option_4(write_csv, paired_data, mock_input, tmp_path, fake_test):
    calls = fake_test(stf.WILCOXON)
    # Choose "Before" as target, then option 4 redirects to the paired workflow.
    mock_input(["Before", "4", "ID", "Before, After", "N", "2", "1", "1"])
    results = run(write_csv(paired_data), tmp_path)

    _, first, second, direction, _ = calls[0]
    assert (first, second, direction) == ("Before", "After", "greater")
    assert results["test_type"] == stf.PAIRED
    assert results["predictor_variables"] == ["Before", "After"]


def test_assumption_results_drive_the_recommendation(write_csv, two_group_data, mock_input,
                                                     tmp_path, fake_test, monkeypatch):
    calls = fake_test(stf.MANN_WHITNEY)
    monkeypatch.setattr(stf, "normality_test", lambda *args, **kwargs: {"Control": True, "Treatment": False})
    monkeypatch.setattr(stf, "variance_test", lambda *args, **kwargs: {"equal_variances": True})
    mock_input(["Measurement", "1", "Group", "Y", "Y", "2"])
    results = run(write_csv(two_group_data), tmp_path)

    assert len(calls) == 1
    assert results["statistical_test"] == stf.MANN_WHITNEY
    assert results["normality_results"] == {"Control": True, "Treatment": False}


# ----- Quitting -------------------------------------------------------------- #


@pytest.mark.parametrize("answers", [
    ["Q"],                                    # At the target question.
    ["Measurement", "q"],                     # At the design question.
    ["Measurement", "1", "Group", "Q"],       # At the assumptions question.
    ["Measurement", "1", "Group", "N", "Q"],  # At the test selection.
])
def test_quit_returns_none_and_runs_no_test(write_csv, two_group_data, mock_input, tmp_path,
                                            fake_test, answers, capsys):
    calls = fake_test(stf.STUDENT_T)
    mock_input(answers)
    assert run(write_csv(two_group_data), tmp_path) is None
    assert calls == []
    assert "Exiting" in capsys.readouterr().out


# ----- Invalid configuration ------------------------------------------------ #


def test_invalid_significance_level_raises_before_loading(tmp_path):
    with pytest.raises(ValueError, match="Significance"):
        stf.statistical_testing(tmp_path / "missing.csv", significance=5)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        stf.statistical_testing(tmp_path / "missing.csv")


def test_workflow_accepts_a_dataframe(two_group_data, mock_input, tmp_path):
    mock_input(["Measurement", "1", "Group", "N", "1", "2"])  # Student t, two-tailed.
    results = run(two_group_data, tmp_path)
    assert results["statistical_test"] == stf.STUDENT_T
    assert results["groups"] == ["Control", "Treatment"]
