# Interactive Statistical Testing

An interactive Python tool that loads a CSV file, helps you identify your
experimental design, checks the statistical assumptions, recommends an
appropriate hypothesis test, runs it and returns a structured results
dictionary.

It covers the common group-comparison designs:

| Design | Parametric tests | Non-parametric test |
|---|---|---|
| Two independent groups | Student's t-test, Welch's t-test | Mann-Whitney U |
| Three or more independent groups | One-way ANOVA, Welch's ANOVA | Kruskal-Wallis |
| Two categorical predictors | Two-way ANOVA (classical or HC3-robust) | Aligned rank transform (ART) ANOVA |
| Two paired measurements | Paired t-test | Wilcoxon signed-rank |
| Three or more repeated measurements | Repeated-measures ANOVA (Greenhouse-Geisser corrected if needed) | Friedman |

Regression analysis is out of scope (see `regression_statistical_testing_function.py`, in development).

---

## Contents

1. [Project structure](#project-structure)
2. [Installation](#installation)
3. [Quick start](#quick-start)
4. [How the interactive workflow operates](#how-the-interactive-workflow-operates)
5. [Dataset format and structure](#dataset-format-and-structure)
6. [Interpreting the results](#interpreting-the-results)
7. [Configuration and output files](#configuration-and-output-files)
8. [Using the functions without the interactive workflow](#using-the-functions-without-the-interactive-workflow)
9. [Testing with pytest](#testing-with-pytest)
10. [Extending the project](#extending-the-project)

---

## Project structure

```
Statistical-Testing/
├── statistical_testing_function.py   # The module: all functions
├── README.md
├── requirements.txt
├── docs/
│   └── decision_tree.md              # Mermaid diagram of the test-selection logic
├── example_data/                     # One CSV per supported design
│   ├── two_groups.csv
│   ├── three_groups.csv
│   ├── two_factor.csv
│   ├── paired.csv
│   ├── repeated_measures.csv
│   └── generate_examples.py          # Regenerates the CSVs (fixed random seed)
├── outputs/qq_plots/                 # Created at run time (git-ignored)
└── tests/                            # pytest suite
```

### How the module is organised

The module is a set of small functions in six layers. Only layer 6 asks the
user questions, so everything else can be tested directly.

| Layer | Functions | Responsibility |
|---|---|---|
| 1. Data | `load_data`, `classify_column`, `describe_dataset` | Read (CSV or DataFrame), clean and describe the data |
| 2. Validation | `validate_input`, `validate_target`, `validate_design`, `validate_paired_design` | Check answers against the data; return `(ok, reason)` |
| 3. Assumptions | `normality_test`, `variance_test` | Shapiro-Wilk + Q-Q plots; Levene or Mauchly |
| 4. Decision tree | `recommend_statistical_test`, `available_tests` | Choose the test |
| 5. Statistical tests | `student_t_test` … `friedman_test`, `run_statistical_test` | One function per test, all returning the same dictionary |
| 6. Interactive | `ask_user`, `select_variables`, `get_test_direction`, `statistical_testing` | Questions and workflow |

---

## Installation

Requires Python 3.10 or later.

### With conda (recommended)

```bash
conda create -n stat-testing python=3.12
conda activate stat-testing
pip install -r requirements.txt
```

### With venv

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Required libraries

| Library | Used for |
|---|---|
| `pandas`, `numpy` | Loading and manipulating data |
| `scipy` | Shapiro-Wilk, Levene, t-tests (with exact confidence intervals) |
| `statsmodels` | Two-way ANOVA (Type III), HC3-robust ANOVA, ART ANOVA |
| `pingouin` | Mann-Whitney, Wilcoxon, Welch's ANOVA, Kruskal-Wallis, repeated-measures ANOVA with sphericity correction, Friedman, post-hoc tests |
| `matplotlib` | Histograms and Q-Q plots |
| `pytest`, `pytest-cov` | Testing |

---

## Quick start

From Python:

```python
from statistical_testing_function import statistical_testing

results = statistical_testing("example_data/two_groups.csv", significance=0.05)
print(results["p_value"], results["significant"])
```

You can also pass a pandas DataFrame you already have in memory (for example one
loaded from Kaggle or filtered in a notebook). The same cleaning is applied to a
copy, so your DataFrame is not changed:

```python
import pandas as pd

df = pd.read_csv("example_data/two_groups.csv")
results = statistical_testing(df[df["Measurement"] > 0])
```

From the terminal:

```bash
python statistical_testing_function.py example_data/two_groups.csv 0.05
```

`statistical_testing()` returns the results dictionary, or `None` if you quit.

---

## How the interactive workflow operates

1. **Load and clean.** The input is a CSV path or a DataFrame. A CSV is checked
   (file exists, is a CSV, not empty); a DataFrame is copied and its index reset.
   Every cleaning step is reported:
   * column names are stripped of surrounding whitespace (case is preserved);
   * completely empty columns are dropped;
   * text columns that contain only numbers are converted to numeric;
   * rows with any missing value are dropped, with a count and the affected columns;
   * constant columns (one unique value) are dropped;
   * at least 6 rows and 2 columns must remain.
2. **Describe.** For each column: name, data type, number of observations,
   unique values and variable type (`continuous`, `categorical`, `identifier`,
   `unsupported`). Categorical columns list their groups; continuous columns
   show mean, SD, median, min and max.
3. **Question 1: target variable.** Enter a column name, `P` for a paired
   test or `Q` to quit. The target must be continuous and numeric.
4. **Question 2: design.** Options 1–4 (see the table at the top). The program
   lists the columns that suit the design, you choose the predictor(s), and the
   choice is validated against the data (number of groups, at least 3
   observations per group, every factor combination present for option 3).
   If the data do not fit, the reason is explained and you can choose again.
   Option 4 (or `P` at question 1) asks for the ID column and the measurement columns.
5. **Assumption checks (optional).** Answer `Y` to run normality and variance
   tests (see [Interpreting normality and variance results](#interpreting-normality-and-variance-results)).
6. **Recommendation.** If assumptions were checked, a test is recommended
   using the [decision tree](docs/decision_tree.md). You can accept it or pick
   another test from the list for your design. If you skipped the checks you
   pick the test yourself, and the program reminds you that its assumptions
   have not been verified.
7. **Direction.** For two-group and paired tests you choose a one- or
   two-tailed test. The prompt spells out the group order, for example
   `1. Greater than: mean of 'Control' > mean of 'Treatment'`. Group labels are
   sorted alphabetically, so the order does not depend on row order in the CSV.
   Tests with more than two groups use omnibus hypotheses and are always
   two-sided; post-hoc comparisons are run automatically if the omnibus test is
   significant.
8. **Run and summarise.** The test runs, a summary is printed and the results
   dictionary is returned.

Enter `Q` at any prompt to quit.

---

## Dataset format and structure

### Long format vs wide format

* **Long format**: one row per *observation*. A categorical column says which
  group the observation belongs to and a numeric column holds the value. Used
  for **independent** groups (options 1–3).
* **Wide format**: one row per *participant*. Each measurement occasion has its
  own numeric column. Used for **paired and repeated measures** (option 4),
  because the values on each row belong to the same participant.

To convert long repeated-measures data to wide format:

```python
wide = long.pivot(index="ID", columns="Time", values="Measurement").reset_index()
```

### Column roles

| Role | Type | Example |
|---|---|---|
| Target (dependent) variable | Continuous numeric | `Measurement` |
| Predictor (factor) | Categorical: text labels, or numeric codes with few values (e.g. 1/2/3) | `Group`, `Factor A` |
| Identifier | Unique per row; not analysed | `ID` |
| Measurement columns | Continuous numeric, one per occasion | `Before`, `After` |

### Independent t-test, Welch's t-test and Mann-Whitney U (option 1)

Long format, one categorical column with **exactly two** groups.

| Group | Measurement |
|---|---:|
| A | 12.4 |
| A | 13.1 |
| B | 15.2 |
| B | 14.8 |

### One-way ANOVA, Welch's ANOVA and Kruskal-Wallis (option 2)

Long format, one categorical column with **three or more** groups.

| Group | Measurement |
|---|---:|
| A | 12.4 |
| B | 15.2 |
| C | 18.3 |

### Two-way ANOVA and ART ANOVA (option 3)

Long format, two categorical columns. Every combination of levels must appear
at least twice so the interaction can be estimated. Unbalanced designs are
allowed (Type III sums of squares are used).

| Factor A | Factor B | Measurement |
|---|---|---:|
| Low | Control | 12.4 |
| Low | Treatment | 15.2 |
| High | Control | 18.3 |
| High | Treatment | 20.1 |

### Paired t-test and Wilcoxon signed-rank (option 4, two measurements)

Wide format: an ID column (optional; enter `N` if absent) and two measurement
columns. IDs must be unique. The difference is computed as **first column
minus second column**, in the order you enter them.

| ID | Before | After |
|---|---:|---:|
| 1 | 12.4 | 15.2 |
| 2 | 13.1 | 14.8 |
| 3 | 11.2 | 14.1 |

### Repeated-measures ANOVA and Friedman (option 4, three or more measurements)

Wide format: an ID column and three or more measurement columns. Participants
with any missing measurement are excluded (complete cases).

| ID | Before | During | After |
|---|---:|---:|---:|
| 1 | 12.4 | 14.2 | 16.1 |
| 2 | 13.1 | 14.5 | 15.8 |
| 3 | 11.2 | 13.8 | 14.9 |

Ready-made examples of each layout are in [`example_data/`](example_data/).

---

## Interpreting the results

### The output dictionary

| Key | Meaning |
|---|---|
| `target_variable` | Target column (`None` for paired designs) |
| `predictor_variables` | Predictor column(s), or the measurement columns for paired designs |
| `id_column` | Participant ID column for paired designs, otherwise `None` |
| `test_type` | `two_groups`, `multiple_groups`, `two_factor`, `paired` or `repeated_measures` |
| `normality_results` | `{sample: passed}` or `None` if not tested |
| `variance_results` | Levene / Mauchly result dictionary, or `None` if not tested |
| `statistical_test` | Name of the test that was run |
| `test_direction` | `two-sided`, `greater` or `less`; `None` for omnibus tests |
| `significance_level` | The alpha used |
| `test_statistic` | t, U, W, F, H or Q |
| `degrees_of_freedom` | A number, a `(df_effect, df_error)` tuple, or `None` (rank tests without df) |
| `p_value` | The p-value |
| `significant` | `True` if `p_value < significance_level` |
| `interpretation` | Plain-English sentence about the p-value |
| `effect_size`, `effect_size_name` | See the table below |
| `confidence_interval` | `(low, high)` for the mean difference (t-tests only), otherwise `None` |
| `groups` | Group labels or measurement columns, in the order used by the test |
| `post_hoc` | `{"method": ..., "comparisons": [...]}` after a significant omnibus test, otherwise `None` |
| `notes` | Caveats (e.g. Greenhouse-Geisser correction applied, significant interaction) |

For **two-way ANOVA and ART ANOVA**, `test_statistic`, `degrees_of_freedom`,
`p_value`, `significant`, `interpretation` and `effect_size` are dictionaries
keyed by effect, e.g. `{"Factor A": ..., "Factor B": ..., "Factor A x Factor B": ...}`.

### Effect sizes

| Test | Effect size | Rough guide (small / medium / large) |
|---|---|---|
| Student's / Welch's t-test | Cohen's d | 0.2 / 0.5 / 0.8 |
| Paired t-test | Cohen's d_z | 0.2 / 0.5 / 0.8 |
| Mann-Whitney, Wilcoxon | Rank-biserial correlation (−1 to 1) | 0.1 / 0.3 / 0.5 |
| One-way / Welch's ANOVA | Eta squared | 0.01 / 0.06 / 0.14 |
| Two-way / RM ANOVA | Partial eta squared | 0.01 / 0.06 / 0.14 |
| Kruskal-Wallis | Epsilon squared | Read like eta squared: 0.01 / 0.06 / 0.14 |
| Friedman | Kendall's W (0 to 1) | 0.1 / 0.3 / 0.5 |

Signs: for t-tests and rank-biserial correlations, a positive value means the
**first** group (or first measurement column) is larger.

### Interpreting normality and variance results

* **Shapiro-Wilk** tests H0: "the sample comes from a normal distribution".
  `True` means p > alpha, i.e. **insufficient evidence to reject normality**.
  It does *not* prove the data are normal. Small samples have little power to
  detect non-normality; very large samples flag trivial departures. Always
  look at the Q-Q plot: points close to the line indicate approximate normality.
* What is tested depends on the design:

  | Design | Normality is assessed on |
  |---|---|
  | Two / multiple independent groups | Each group separately |
  | Two factors | Residuals of the two-way model (value minus its cell mean) |
  | Paired | The within-subject differences |
  | Repeated measures | Residuals after removing participant and occasion means |

* **Levene's test** (median-centred, also called Brown-Forsythe) tests H0:
  "all group variances are equal". `equal_variances: True` means there was
  insufficient evidence of unequal variances. For two factors it compares every
  factor combination.
* **Paired designs** have no variance assumption (only the differences are
  analysed), so `equal_variances` is `None`.
* **Repeated measures** use **Mauchly's test of sphericity** instead. If it is
  rejected, the repeated-measures ANOVA reports the Greenhouse-Geisser corrected
  p-value and degrees of freedom (`epsilon` is reported in `variance_results`).

### Interpreting the recommended tests

The full logic is in [docs/decision_tree.md](docs/decision_tree.md). In short:

* **Student's t-test / one-way ANOVA / two-way ANOVA**: normality and equal variances not rejected.
* **Welch's t-test / Welch's ANOVA / HC3-robust two-way ANOVA**: normality not rejected, but variances differ.
* **Mann-Whitney / Kruskal-Wallis**: normality rejected. These compare whole
  distributions; read them as a comparison of medians only if the groups have
  similar shapes.
* **ART ANOVA**: two factors with non-normal residuals. It tests the
  interaction properly (unlike running separate rank tests) but can be liberal
  when variances differ strongly. Post-hoc contrasts need ART-C, which is not
  implemented.
* **Paired t-test / Wilcoxon**: differences normal / not normal.
* **Repeated-measures ANOVA / Friedman**: residuals normal / not normal.

A **p-value below alpha** means the data are unlikely under the null hypothesis,
so it is rejected. A p-value above alpha means you *fail to reject* the null
hypothesis; it is not evidence that the null hypothesis is true. Always report
the effect size alongside the p-value.

---

## Configuration and output files

* **Significance level**: pass `significance` (default `0.05`), e.g.
  `statistical_testing("data.csv", significance=0.01)`. It is used for the
  assumption tests, the main test, post-hoc tests and the confidence interval
  level (`1 - significance`).
* **Q-Q plots**: saved as PNG files in `outputs/qq_plots/` relative to the
  current working directory. Change it with
  `statistical_testing("data.csv", output_dir="my_plots")`. Each plot shows a
  histogram with a fitted normal curve next to the Q-Q plot. File names follow
  `qq_<variable>_<group>.png`.
* **Thresholds** are module-level constants: `MIN_ROWS` (6), `MIN_GROUP_SIZE` (3)
  and `MAX_CATEGORIES` (15).

---

## Using the functions without the interactive workflow

Every step is a plain function, which is useful in notebooks and tests:

```python
import statistical_testing_function as stf

data = stf.load_data("example_data/three_groups.csv")
normal = stf.normality_test(data, "Measurement", ["Group"], stf.MULTIPLE_GROUPS)
variance = stf.variance_test(data, "Measurement", ["Group"], stf.MULTIPLE_GROUPS)
test_name = stf.recommend_statistical_test(stf.MULTIPLE_GROUPS, normal, variance)

result = stf.one_way_anova(data, "Measurement", "Group", significance=0.05)
print(result["test_statistic"], result["p_value"], result["post_hoc"])

paired = stf.load_data("example_data/paired.csv")
stf.paired_t_test(paired, "Before", "After", direction="less")
```

---

## Testing with pytest

### Unit tests vs integration tests

* A **unit test** checks one function in isolation with controlled input, for
  example "`student_t_test` returns t = −2 for these ten numbers" or
  "`validate_input('y', ['Y', 'N'])` returns `'Y'`". Unit tests are fast and
  point straight to the broken function.
* An **integration test** checks that several parts work together, for example
  running `statistical_testing()` on a real CSV with simulated keyboard input
  and checking the final dictionary. Integration tests catch wiring mistakes
  that unit tests miss, but when they fail the cause is less obvious.

This project uses mostly unit tests, plus integration tests for the workflow
in `tests/test_workflow.py`.

### Running the tests

```bash
pytest                                                     # run everything
pytest -v                                                  # one line per test
pytest -v --cov=statistical_testing_function               # with coverage
pytest -v --cov=statistical_testing_function --cov-report=term-missing   # show uncovered lines
pytest tests/test_decision_tree.py                         # one file
pytest -k "welch"                                          # tests whose name contains "welch"
```

Reading the output: `.` / `PASSED` means the test passed, `F` / `FAILED` means
an assertion failed (pytest shows the values that differed), and `E` / `ERROR`
means the test could not run (for example a fixture raised an exception). The
coverage report lists the percentage of lines executed and, with
`term-missing`, the line numbers that no test ran.

### Test files

| File | What it covers |
|---|---|
| `tests/conftest.py` | Shared fixtures: DataFrames for each design and temporary CSV files |
| `tests/test_load_and_describe.py` | Loading, cleaning, column classification, dataset description |
| `tests/test_validation.py` | Input matching, target and design validation, `ask_user` loops and quitting |
| `tests/test_assumptions.py` | Shapiro-Wilk, Q-Q plot files, Levene, paired differences, sphericity |
| `tests/test_decision_tree.py` | Every branch of the decision tree and the manual-selection menus |
| `tests/test_statistical_tests.py` | Each test function against hand-calculated or reference values, directions, invalid input |
| `tests/test_workflow.py` | The full interactive workflow with mocked `input()` and mocked test functions |

### Key techniques used

* **Fixtures** (`@pytest.fixture`) build reusable test data once, in `conftest.py`.
* **`tmp_path`** gives each test its own temporary folder for CSVs and plots.
* **`monkeypatch.setattr("builtins.input", ...)`** replaces the keyboard with a
  list of scripted answers.
* **`monkeypatch.setitem(stf.TEST_FUNCTIONS, ...)`** swaps a real test function
  for a fake one, so a workflow test can check *which* function was called.
* **`pytest.raises`** checks that invalid input raises the right exception.
* **`pytest.approx`** compares floating-point results with a tolerance.
* **`@pytest.mark.parametrize`** runs the same test over many inputs (used for
  the decision-tree branches).

### Adding a test

1. Pick the file for the layer you are testing (or create `tests/test_<topic>.py`).
2. Write a function whose name starts with `test_`.
3. Arrange the input (use a fixture if it is shared), act by calling the
   function, and assert on the result.
4. Run `pytest -v -k <your_test_name>`.

---

## Extending the project

To add a new statistical test:

1. Write a function in layer 5 that returns `build_test_result(...)`.
2. Add a name constant and register the function in `TEST_FUNCTIONS`.
3. Add it to the right list in `TESTS_BY_DESIGN` (and to `DIRECTIONAL_TESTS`
   if it supports one-tailed alternatives).
4. Update `run_statistical_test` if it needs a new argument pattern, and
   `recommend_statistical_test` if the decision tree should choose it.
5. Add unit tests with known results and a row to the decision-tree diagram.
