"""Unit tests for input validation and the question helpers (with mocked input)."""

import pandas as pd
import pytest

import statistical_testing_function as stf

# ----- validate_input / parse_column_list ---------------------------------- #


@pytest.mark.parametrize(
    "response, expected",
    [("Y", "Y"), ("y", "Y"), ("  n ", "N"), ("yes", None), ("", None), (None, None)],
)
def test_validate_input_yes_no(response, expected):
    assert stf.validate_input(response, ["Y", "N"]) == expected


def test_validate_input_returns_column_name_as_written():
    assert stf.validate_input("measurement", ["Group", "Measurement"]) == "Measurement"


def test_validate_input_prefers_exact_match_when_case_is_ambiguous():
    assert stf.validate_input("a", ["A", "a"]) == "a"
    assert stf.validate_input("b", ["B1", "b1"]) is None


def test_parse_column_list_valid():
    assert stf.parse_column_list("Factor A, factor b", ["Factor A", "Factor B"]) == ["Factor A", "Factor B"]


@pytest.mark.parametrize("response", ["", "Factor A, Unknown", "Factor A, Factor A", " , "])
def test_parse_column_list_invalid(response):
    assert stf.parse_column_list(response, ["Factor A", "Factor B"]) is None


@pytest.mark.parametrize("response, expected", [("Q", True), (" q ", True), ("quit", False), ("1", False)])
def test_is_quit(response, expected):
    assert stf.is_quit(response) is expected


# ----- validate_target ------------------------------------------------------ #


def test_valid_target(two_group_data):
    assert stf.validate_target(two_group_data, "Measurement") == (True, "")


def test_missing_target_column(two_group_data):
    ok, reason = stf.validate_target(two_group_data, "Weight")
    assert not ok and "not a column" in reason


def test_categorical_target_rejected(two_group_data):
    ok, reason = stf.validate_target(two_group_data, "Group")
    assert not ok and "continuous" in reason


# ----- validate_design ------------------------------------------------------ #


def test_valid_two_group_design(two_group_data):
    assert stf.validate_design(two_group_data, "Measurement", ["Group"], stf.TWO_GROUPS)[0]


def test_valid_multiple_group_design(three_group_data):
    assert stf.validate_design(three_group_data, "Measurement", ["Group"], stf.MULTIPLE_GROUPS)[0]


def test_valid_two_factor_design(two_factor_data):
    ok, _ = stf.validate_design(two_factor_data, "Measurement", ["Factor A", "Factor B"], stf.TWO_FACTOR)
    assert ok


def test_two_group_design_rejects_three_groups(three_group_data):
    ok, reason = stf.validate_design(three_group_data, "Measurement", ["Group"], stf.TWO_GROUPS)
    assert not ok and "exactly two" in reason


def test_multiple_group_design_rejects_two_groups(two_group_data):
    ok, reason = stf.validate_design(two_group_data, "Measurement", ["Group"], stf.MULTIPLE_GROUPS)
    assert not ok and "three or more" in reason


def test_design_rejects_small_group(two_group_data):
    data = pd.concat([two_group_data, pd.DataFrame({"Group": ["Tiny"] * 2, "Measurement": [1.0, 2.0]})])
    ok, reason = stf.validate_design(data, "Measurement", ["Group"], stf.MULTIPLE_GROUPS)
    assert not ok and "Tiny" in reason


def test_two_factor_rejects_missing_combination(two_factor_data):
    data = two_factor_data[~((two_factor_data["Factor A"] == "High")
                             & (two_factor_data["Factor B"] == "Treatment"))]
    ok, reason = stf.validate_design(data, "Measurement", ["Factor A", "Factor B"], stf.TWO_FACTOR)
    assert not ok and "combination" in reason


def test_design_rejects_wrong_number_of_predictors(two_factor_data):
    ok, reason = stf.validate_design(two_factor_data, "Measurement", ["Factor A"], stf.TWO_FACTOR)
    assert not ok and "exactly 2" in reason


def test_design_rejects_continuous_predictor(two_group_data):
    data = two_group_data.assign(Weight=range(100, 140))
    data["Weight"] = data["Weight"] * 1.5
    ok, reason = stf.validate_design(data, "Measurement", ["Weight"], stf.TWO_GROUPS)
    assert not ok and "grouping factor" in reason


def test_invalid_experimental_design(two_group_data):
    ok, reason = stf.validate_design(two_group_data, "Measurement", ["Group"], "three_way")
    assert not ok and "not an independent-groups design" in reason


def test_candidate_predictors(two_factor_data):
    data = two_factor_data.assign(Dose=["d1", "d2", "d3", "d4"] * 10)
    assert stf.candidate_predictors(data, "Measurement", stf.TWO_GROUPS) == ["Factor A", "Factor B"]
    assert stf.candidate_predictors(data, "Measurement", stf.MULTIPLE_GROUPS) == ["Dose"]


# ----- validate_paired_design ----------------------------------------------- #


def test_valid_paired_design(paired_data):
    assert stf.validate_paired_design(paired_data, "ID", ["Before", "After"]) == (True, "")


def test_paired_design_without_id_column(paired_data):
    assert stf.validate_paired_design(paired_data, None, ["Before", "After"])[0]


def test_paired_design_rejects_duplicate_ids(paired_data):
    data = paired_data.assign(ID=[1] * 15)
    ok, reason = stf.validate_paired_design(data, "ID", ["Before", "After"])
    assert not ok and "repeated" in reason


def test_paired_design_rejects_single_measurement(paired_data):
    ok, _ = stf.validate_paired_design(paired_data, "ID", ["Before"])
    assert not ok


def test_paired_design_rejects_text_measurement(paired_data):
    data = paired_data.assign(After=["x"] * 15)
    ok, reason = stf.validate_paired_design(data, "ID", ["Before", "After"])
    assert not ok and "continuous numeric" in reason


def test_paired_design_rejects_identical_columns(paired_data):
    data = paired_data.assign(After=paired_data["Before"])
    ok, reason = stf.validate_paired_design(data, "ID", ["Before", "After"])
    assert not ok and "zero" in reason


# ----- Question helpers with mocked input ---------------------------------- #


def test_ask_user_repeats_until_valid(mock_input, capsys):
    prompts = mock_input(["maybe", "y"])
    assert stf.ask_user("Continue? ", ["Y", "N"]) == "Y"
    assert len(prompts) == 2
    assert "Invalid response 'maybe'" in capsys.readouterr().out


def test_ask_user_quit_raises(mock_input):
    mock_input(["Q"])
    with pytest.raises(stf.UserQuit):
        stf.ask_user("Continue? ", ["Y", "N"])


def test_ask_yes_no(mock_input):
    mock_input(["n"])
    assert stf.ask_yes_no("Test assumptions?") is False


def test_ask_target_variable_rejects_invalid_then_accepts(mock_input, two_group_data, capsys):
    mock_input(["Weight", "Group", "Measurement"])
    assert stf.ask_target_variable(two_group_data) == "Measurement"
    assert "must be a continuous numeric measurement" in capsys.readouterr().out


def test_ask_target_variable_paired_choice(mock_input, two_group_data):
    mock_input(["p"])
    assert stf.ask_target_variable(two_group_data) == stf.PAIRED_CHOICE


def test_ask_target_variable_quit(mock_input, two_group_data):
    mock_input(["q"])
    with pytest.raises(stf.UserQuit):
        stf.ask_target_variable(two_group_data)


def test_ask_design_explains_unsuitable_option_and_reasks(mock_input, two_group_data, capsys):
    mock_input(["9", "2", "1", "Group"])
    assert stf.ask_design(two_group_data, "Measurement") == (stf.TWO_GROUPS, ["Group"])
    output = capsys.readouterr().out
    assert "Invalid response '9'" in output
    assert "no suitable predictor" in output


def test_ask_columns_requires_exact_count(mock_input, two_factor_data):
    mock_input(["Factor A", "Factor A, Factor B"])
    columns = stf.ask_columns("> ", ["Factor A", "Factor B"], count=2)
    assert columns == ["Factor A", "Factor B"]


def test_ask_paired_columns_reasks_after_invalid_structure(mock_input, paired_data, capsys):
    data = paired_data.assign(Dup=[1] * 15)
    mock_input(["Dup", "Before, After", "ID", "Before, After"])
    assert stf.ask_paired_columns(data) == ("ID", ["Before", "After"], stf.PAIRED)
    assert "repeated" in capsys.readouterr().out


def test_ask_paired_columns_three_measurements(mock_input, repeated_data):
    mock_input(["N", "Before, During, After"])
    assert stf.ask_paired_columns(repeated_data) == (None, ["Before", "During", "After"],
                                                     stf.REPEATED_MEASURES)
