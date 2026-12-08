"""Interactive statistical testing for comparing groups.

The module is organised in layers. Only the interactive layer calls ``input()``;
every other function is a plain function that can be tested on its own.

1. Data layer          load_data, classify_column, describe_dataset
2. Validation          validate_input, validate_target, validate_design, ...
3. Assumptions         normality_test, variance_test
4. Decision tree       recommend_statistical_test, available_tests
5. Statistical tests   student_t_test, welch_t_test, ..., friedman_test
6. Interactive layer   ask_user, get_test_direction, statistical_testing

Data formats
------------
* Independent designs (options 1-3) use long format: one numeric target column
  and one categorical column per factor.
* Paired and repeated-measures designs (option 4) use wide format: one ID column
  and one numeric column per measurement occasion.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures to file; never open a blocking window.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pingouin as pg  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.anova import anova_lm  # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #

MIN_ROWS = 6  # Minimum rows remaining after cleaning.
MIN_GROUP_SIZE = 3  # Shapiro-Wilk needs at least 3 observations per group.
MAX_CATEGORIES = 15  # More unique labels than this is unlikely to be a factor.
DEFAULT_OUTPUT_DIR = Path("outputs") / "qq_plots"

# Experimental designs (the value stored as ``test_type``).
TWO_GROUPS = "two_groups"
MULTIPLE_GROUPS = "multiple_groups"
TWO_FACTOR = "two_factor"
PAIRED = "paired"  # Exactly two related measurements.
REPEATED_MEASURES = "repeated_measures"  # Three or more related measurements.

# Statistical test names.
STUDENT_T = "Student's independent t-test"
WELCH_T = "Welch's independent t-test"
MANN_WHITNEY = "Mann-Whitney U test"
ONE_WAY_ANOVA = "One-way ANOVA"
WELCH_ANOVA = "Welch's ANOVA"
KRUSKAL_WALLIS = "Kruskal-Wallis test"
TWO_WAY_ANOVA = "Two-way ANOVA"
ROBUST_TWO_WAY_ANOVA = "Two-way ANOVA with HC3 robust standard errors"
ART_ANOVA = "Aligned rank transform ANOVA"
PAIRED_T = "Paired t-test"
WILCOXON = "Wilcoxon signed-rank test"
RM_ANOVA = "Repeated-measures ANOVA"
FRIEDMAN = "Friedman test"

DIRECTIONS = ("two-sided", "greater", "less")


class UserQuit(Exception):
    """Raised when the user enters Q at any prompt."""


# --------------------------------------------------------------------------- #
# 1. Data layer                                                               #
# --------------------------------------------------------------------------- #


def load_data(source: str | Path | pd.DataFrame, min_rows: int = MIN_ROWS) -> pd.DataFrame:
    """Load a CSV file or a DataFrame, report every cleaning step and return the cleaned data.

    ``source`` is either a path to a .csv file or a pandas DataFrame. A
    DataFrame is copied first, so the caller's data is never modified, and its
    index is discarded (rows are renumbered from 0).

    Cleaning steps: strip whitespace from column names, drop columns that are
    entirely empty, convert text columns that are fully numeric, drop rows with
    missing values and drop constant columns.

    Raises:
        TypeError: ``source`` is neither a path nor a DataFrame.
        FileNotFoundError: The file does not exist.
        ValueError: The file is not a readable CSV, the data is empty, or it
            has too few rows or columns once cleaned.
    """
    if isinstance(source, pd.DataFrame):
        data = source.copy().reset_index(drop=True)
        source_name = "DataFrame"
        if data.empty:
            raise ValueError("The DataFrame contains no data rows.")
    elif isinstance(source, (str, Path)):
        data = _read_csv(Path(source))
        source_name = f"'{Path(source).name}'"
    else:
        raise TypeError(
            f"Expected a path to a CSV file or a pandas DataFrame, got {type(source).__name__}."
        )

    print(f"Loaded {source_name}: {len(data)} rows x {len(data.columns)} columns.")
    data.columns = [str(column).strip() for column in data.columns]

    empty_columns = [column for column in data.columns if data[column].isna().all()]
    if empty_columns:
        print(f"Dropped completely empty column(s): {empty_columns}")
        data = data.drop(columns=empty_columns)

    data = _convert_numeric_text_columns(data)

    missing_per_column = data.isna().sum()
    missing_per_column = missing_per_column[missing_per_column > 0]
    if not missing_per_column.empty:
        rows_before = len(data)
        data = data.dropna().reset_index(drop=True)
        print(
            f"Missing values found in: {missing_per_column.to_dict()}. "
            f"Removed {rows_before - len(data)} row(s) containing missing values; "
            f"{len(data)} row(s) remain."
        )
    else:
        print("No missing values found.")

    constant_columns = [column for column in data.columns if data[column].nunique() <= 1]
    if constant_columns:
        print(f"Dropped constant column(s) (only one unique value): {constant_columns}")
        data = data.drop(columns=constant_columns)

    if len(data) < min_rows:
        raise ValueError(
            f"Only {len(data)} row(s) remain after cleaning; at least {min_rows} are required."
        )
    if len(data.columns) < 2:
        raise ValueError(
            "At least two usable columns are required (for example a group column "
            "and a measurement column)."
        )
    return data


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file, turning pandas' errors into clear messages."""
    if not path.is_file():
        raise FileNotFoundError(f"The file '{path}' was not found.")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"The file '{path}' is not a .csv file.")

    try:
        data = pd.read_csv(path)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"The file '{path}' is empty.") from error
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"The file '{path}' could not be parsed as a CSV: {error}") from error

    if data.empty:
        raise ValueError(f"The file '{path}' contains column headers but no data rows.")
    return data


def _convert_numeric_text_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns whose values are all numbers into numeric columns.

    Text columns that are only partly numeric (for example '12.4' alongside
    'n/a') are left unchanged and reported, because guessing would hide errors.
    """
    data = data.copy()
    for column in data.columns:
        if not _is_text(data[column]):
            continue
        values = data[column].dropna()
        converted = pd.to_numeric(values, errors="coerce")
        n_numeric = converted.notna().sum()
        if n_numeric == len(values):
            data[column] = pd.to_numeric(data[column])
            print(f"Converted column '{column}' from text to numeric.")
        elif n_numeric >= 0.5 * len(values):
            bad_values = sorted(values[converted.isna()].astype(str).unique())[:5]
            print(
                f"Warning: column '{column}' is mostly numeric but contains non-numeric "
                f"values {bad_values}. It is kept as text; fix the CSV to use it as a "
                f"measurement."
            )
    return data


def _is_text(series: pd.Series) -> bool:
    """Return True for object, string or pandas categorical columns."""
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def _is_numeric(series: pd.Series) -> bool:
    """Return True for numeric (but not boolean) columns."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def classify_column(series: pd.Series) -> str:
    """Classify a column as 'continuous', 'categorical', 'identifier' or 'unsupported'.

    * Integer columns whose values are all unique and consecutive (1, 2, 3...)
      are identifiers.
    * Other numeric columns are continuous (numeric group codes can still be
      chosen as predictors; see ``can_be_categorical``).
    * Boolean columns and text columns with at most ``MAX_CATEGORIES`` labels
      are categorical.
    * Text columns where every value is unique are identifiers.
    * Anything else (free text, dates) is unsupported.
    """
    n_unique = series.nunique()
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if _is_numeric(series):
        if _is_consecutive_integers(series):
            return "identifier"
        return "continuous"
    if _is_text(series):
        if n_unique == len(series):
            return "identifier"
        if n_unique <= MAX_CATEGORIES:
            return "categorical"
    return "unsupported"


def _is_consecutive_integers(series: pd.Series) -> bool:
    """Return True if a numeric column holds unique, consecutive whole numbers."""
    values = series.dropna()
    if len(values) < 2 or values.nunique() != len(values):
        return False
    if not np.all(np.mod(values, 1) == 0):
        return False
    return values.max() - values.min() == len(values) - 1


def can_be_categorical(series: pd.Series) -> bool:
    """Return True if a column can be used as a grouping factor.

    Categorical columns qualify, and so do numeric columns with between 2 and
    ``MAX_CATEGORIES`` unique values that repeat (on average at least two rows
    per value), for example groups coded 1, 2, 3.
    """
    kind = classify_column(series)
    if kind == "categorical":
        return True
    n_unique = series.nunique()
    return kind == "continuous" and 2 <= n_unique <= min(MAX_CATEGORIES, len(series) // 2)


def group_labels(series: pd.Series) -> list:
    """Return the sorted unique labels of a grouping column.

    Sorting gives a stable, documented group order, independent of row order.
    """
    labels = pd.Series(series.dropna().unique()).tolist()  # Plain Python values.
    return sorted(labels, key=str)


def describe_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Print and return a per-column description of the dataset.

    Returns a DataFrame indexed by column name with the data type, number of
    observations, number of unique values, variable type, group names
    (categorical columns) and descriptive statistics (numeric columns).
    """
    rows = []
    for column in data.columns:
        series = data[column]
        variable_type = classify_column(series)
        row = {
            "column": column,
            "dtype": str(series.dtype),
            "observations": int(series.count()),
            "unique_values": int(series.nunique()),
            "variable_type": variable_type,
            "groups": None,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
        }
        if variable_type == "categorical" or can_be_categorical(series):
            row["groups"] = group_labels(series)
        if variable_type == "continuous":
            row.update(
                mean=series.mean(),
                std=series.std(),
                median=series.median(),
                min=series.min(),
                max=series.max(),
            )
        rows.append(row)

    description = pd.DataFrame(rows).set_index("column")
    _print_description(description)
    return description


def _print_description(description: pd.DataFrame) -> None:
    """Print the table built by ``describe_dataset`` in a readable form."""
    print("\nDataset description")
    print("=" * 60)
    for column, row in description.iterrows():
        print(
            f"\n{column}  [{row['variable_type']}]  dtype={row['dtype']}, "
            f"n={row['observations']}, unique={row['unique_values']}"
        )
        if row["mean"] is not None and not pd.isna(row["mean"]):
            print(
                f"    mean={row['mean']:.3f}, sd={row['std']:.3f}, median={row['median']:.3f}, "
                f"min={row['min']:.3f}, max={row['max']:.3f}"
            )
        if row["groups"] is not None:
            label = "groups" if row["variable_type"] == "categorical" else "possible group codes"
            print(f"    {len(row['groups'])} {label}: {row['groups']}")
    print("=" * 60)


# --------------------------------------------------------------------------- #
# 2. Validation (pure functions: no printing, no user input)                  #
# --------------------------------------------------------------------------- #


def validate_input(response: str, valid_options: list) -> str | None:
    """Match a user response to one of ``valid_options``.

    An exact match is tried first, then a case-insensitive match. Returns the
    option as written in ``valid_options``, or None if the response is invalid.
    """
    if response is None:
        return None
    cleaned = str(response).strip()
    options = [str(option) for option in valid_options]
    if cleaned in options:
        return cleaned
    matches = [option for option in options if option.lower() == cleaned.lower()]
    return matches[0] if len(matches) == 1 else None


def parse_column_list(response: str, valid_columns: list) -> list[str] | None:
    """Parse a comma-separated list of column names.

    Returns the matched column names in the order given, or None if any name
    is invalid, repeated, or the list is empty.
    """
    parts = [part.strip() for part in str(response).split(",") if part.strip()]
    if not parts:
        return None
    columns = [validate_input(part, valid_columns) for part in parts]
    if any(column is None for column in columns) or len(set(columns)) != len(columns):
        return None
    return columns


def is_quit(response: str) -> bool:
    """Return True if the response is the quit command (Q or q)."""
    return str(response).strip().upper() == "Q"


def validate_target(data: pd.DataFrame, target_variable: str) -> tuple[bool, str]:
    """Check that a column exists and is a continuous numeric measurement."""
    if target_variable not in data.columns:
        return False, f"'{target_variable}' is not a column in the dataset."
    kind = classify_column(data[target_variable])
    if kind != "continuous":
        return False, (
            f"'{target_variable}' is {kind}. The target (dependent) variable must be a "
            f"continuous numeric measurement."
        )
    if data[target_variable].nunique() < 3:
        return False, (
            f"'{target_variable}' has only {data[target_variable].nunique()} distinct values, "
            f"which is too few to treat as a continuous measurement."
        )
    return True, ""


def candidate_predictors(data: pd.DataFrame, target_variable: str, test_type: str) -> list[str]:
    """List the columns that could serve as a grouping factor for a design."""
    candidates = []
    for column in data.columns:
        if column == target_variable or not can_be_categorical(data[column]):
            continue
        n_groups = data[column].nunique()
        if (
            (test_type == TWO_GROUPS and n_groups == 2)
            or (test_type == MULTIPLE_GROUPS and n_groups >= 3)
            or (test_type == TWO_FACTOR and n_groups >= 2)
        ):
            candidates.append(column)
    return candidates


def validate_design(
    data: pd.DataFrame, target_variable: str, predictor_variables: list[str], test_type: str
) -> tuple[bool, str]:
    """Check that the chosen columns match an independent-groups design.

    * two_groups: one categorical predictor with exactly two groups.
    * multiple_groups: one categorical predictor with three or more groups.
    * two_factor: two categorical predictors, each with at least two groups,
      with every combination of levels observed at least twice.
    Every group must contain at least ``MIN_GROUP_SIZE`` observations.
    """
    expected_predictors = {TWO_GROUPS: 1, MULTIPLE_GROUPS: 1, TWO_FACTOR: 2}
    if test_type not in expected_predictors:
        return False, f"'{test_type}' is not an independent-groups design."

    ok, reason = validate_target(data, target_variable)
    if not ok:
        return False, reason

    n_expected = expected_predictors[test_type]
    if len(predictor_variables) != n_expected or len(set(predictor_variables)) != n_expected:
        return False, f"This design needs exactly {n_expected} different predictor variable(s)."

    for predictor in predictor_variables:
        if predictor not in data.columns:
            return False, f"'{predictor}' is not a column in the dataset."
        if predictor == target_variable:
            return False, "A predictor cannot be the same column as the target variable."
        if not can_be_categorical(data[predictor]):
            return False, (
                f"'{predictor}' is {classify_column(data[predictor])} with "
                f"{data[predictor].nunique()} unique values, so it cannot be used as a "
                f"grouping factor."
            )

    n_groups = [data[predictor].nunique() for predictor in predictor_variables]
    if test_type == TWO_GROUPS and n_groups[0] != 2:
        return False, (
            f"'{predictor_variables[0]}' has {n_groups[0]} groups; option 1 requires exactly "
            f"two. Use option 2 for three or more groups."
        )
    if test_type == MULTIPLE_GROUPS and n_groups[0] < 3:
        return False, (
            f"'{predictor_variables[0]}' has {n_groups[0]} groups; option 2 requires three or "
            f"more. Use option 1 for two groups."
        )

    group_sizes = data.groupby(predictor_variables)[target_variable].count()
    if test_type == TWO_FACTOR:
        if len(group_sizes) < n_groups[0] * n_groups[1]:
            return False, (
                "Not every combination of the two factors is present in the data, so the "
                "interaction cannot be estimated."
            )
        if group_sizes.min() < 2:
            return False, "Every combination of the two factors needs at least 2 observations."
    elif group_sizes.min() < MIN_GROUP_SIZE:
        return False, (
            f"Group '{group_sizes.idxmin()}' has only {group_sizes.min()} observation(s); each "
            f"group needs at least {MIN_GROUP_SIZE}."
        )
    return True, ""


def validate_paired_design(
    data: pd.DataFrame, id_column: str | None, measurement_columns: list[str]
) -> tuple[bool, str]:
    """Check that the data have a valid wide-format paired/repeated structure.

    Each row must be one participant (unique IDs when an ID column is given),
    there must be at least two numeric measurement columns, and at least
    ``MIN_GROUP_SIZE`` participants.
    """
    if id_column is not None:
        if id_column not in data.columns:
            return False, f"'{id_column}' is not a column in the dataset."
        if data[id_column].duplicated().any():
            return False, (
                f"IDs in '{id_column}' are repeated. Paired analysis needs wide-format data with "
                f"one row per participant (see README: long vs wide format)."
            )
    if len(measurement_columns) < 2 or len(set(measurement_columns)) != len(measurement_columns):
        return False, "Select at least two different measurement columns."
    for column in measurement_columns:
        if column not in data.columns:
            return False, f"'{column}' is not a column in the dataset."
        if column == id_column:
            return False, "The ID column cannot also be a measurement column."
        if classify_column(data[column]) != "continuous":
            return False, f"Measurement column '{column}' must contain continuous numeric values."
    if len(data) < MIN_GROUP_SIZE:
        return False, f"At least {MIN_GROUP_SIZE} participants are required."
    if len(measurement_columns) == 2:
        differences = data[measurement_columns[0]] - data[measurement_columns[1]]
        if (differences == 0).all():
            return False, "All paired differences are zero, so there is nothing to test."
    return True, ""


# --------------------------------------------------------------------------- #
# Shared data helpers                                                         #
# --------------------------------------------------------------------------- #


def split_groups(
    data: pd.DataFrame, target_variable: str, predictor_variable: str
) -> tuple[list, list[np.ndarray]]:
    """Split the target into one array per group, in sorted label order.

    Rows with a missing target or group label are ignored.

    Raises:
        ValueError: A column is missing or the target is not numeric.
    """
    for column in (target_variable, predictor_variable):
        if column not in data.columns:
            raise ValueError(f"Column '{column}' is not in the dataset.")
    if not _is_numeric(data[target_variable]):
        raise ValueError(f"Target variable '{target_variable}' must be numeric.")
    subset = data[[target_variable, predictor_variable]].dropna()
    labels = group_labels(subset[predictor_variable])
    samples = [
        subset.loc[subset[predictor_variable] == label, target_variable].to_numpy(dtype=float)
        for label in labels
    ]
    return labels, samples


def to_long_format(
    data: pd.DataFrame, id_column: str | None, measurement_columns: list[str]
) -> pd.DataFrame:
    """Convert wide paired data to long format with columns subject, condition, value.

    Participants with a missing measurement are removed (complete cases only).
    The condition column keeps the order of ``measurement_columns``.
    """
    missing = [c for c in measurement_columns + ([id_column] if id_column else []) if c not in data.columns]
    if missing:
        raise ValueError(f"Column(s) {missing} are not in the dataset.")
    wide = data[measurement_columns].copy()
    wide.insert(0, "subject", data[id_column].to_numpy() if id_column else np.arange(len(data)))
    wide = wide.dropna()
    long = wide.melt(id_vars="subject", var_name="condition", value_name="value")
    long["condition"] = pd.Categorical(long["condition"], categories=measurement_columns, ordered=True)
    return long


# --------------------------------------------------------------------------- #
# 3. Assumption checks                                                        #
# --------------------------------------------------------------------------- #


def _safe_filename(text: object) -> str:
    """Make a string safe to use in a file name."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(text)).strip("_") or "value"


def save_qq_plot(
    values: np.ndarray, label: str, variable_name: str, output_dir: str | Path = DEFAULT_OUTPUT_DIR
) -> Path:
    """Save a histogram (with fitted normal curve) and a Q-Q plot side by side.

    Returns the path of the saved PNG file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=float)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    # density=True puts the histogram on the same scale as the normal curve.
    ax[0].hist(values, bins="auto", density=True, edgecolor="black")
    mu, sd = stats.norm.fit(values)
    x = np.linspace(*ax[0].get_xlim(), 100)
    ax[0].plot(x, stats.norm.pdf(x, mu, sd), "r-", linewidth=2,
               label=rf"Normal fit ($\mu={mu:.2f}$, $\sigma={sd:.2f}$)")
    ax[0].set_title(f"Histogram of {variable_name}: {label}")
    ax[0].set_xlabel(variable_name)
    ax[0].set_ylabel("Density")
    ax[0].legend()

    stats.probplot(values, dist="norm", plot=ax[1])
    ax[1].set_title(f"Q-Q plot of {variable_name}: {label}")
    ax[1].set_xlabel("Theoretical quantiles")
    ax[1].set_ylabel("Sample quantiles")

    fig.tight_layout()
    path = output_dir / f"qq_{_safe_filename(variable_name)}_{_safe_filename(label)}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def normality_samples(
    data: pd.DataFrame, target_variable: str | None, predictor_variables: list[str], test_type: str
) -> dict[str, np.ndarray]:
    """Return the samples whose normality matters for the chosen design.

    * two_groups / multiple_groups: the target values of each group.
    * two_factor: the residuals of the full factorial model (value minus its
      cell mean), because two-way ANOVA assumes normally distributed errors.
    * paired: the within-subject differences (first minus second measurement).
    * repeated_measures: the residuals after removing each participant's mean
      and each occasion's mean, i.e. the errors of the repeated-measures model.
    """
    if test_type in (TWO_GROUPS, MULTIPLE_GROUPS):
        labels, samples = split_groups(data, target_variable, predictor_variables[0])
        return {str(label): sample for label, sample in zip(labels, samples)}

    if test_type == TWO_FACTOR:
        subset = data[[target_variable] + predictor_variables].dropna()
        cell_means = subset.groupby(predictor_variables)[target_variable].transform("mean")
        return {"Residuals": (subset[target_variable] - cell_means).to_numpy(dtype=float)}

    if test_type == PAIRED:
        first, second = predictor_variables
        differences = (data[first] - data[second]).dropna().to_numpy(dtype=float)
        return {f"Differences ({first} - {second})": differences}

    if test_type == REPEATED_MEASURES:
        wide = data[predictor_variables].dropna().to_numpy(dtype=float)
        residuals = wide - wide.mean(axis=1, keepdims=True) - wide.mean(axis=0) + wide.mean()
        return {"Residuals": residuals.ravel()}

    raise ValueError(f"Unknown test type '{test_type}'.")


def normality_test(
    data: pd.DataFrame,
    target_variable: str | None,
    predictor_variables: list[str],
    test_type: str,
    significance: float = 0.05,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, bool]:
    """Run Shapiro-Wilk tests and save Q-Q plots for the samples relevant to the design.

    Returns ``{sample_label: passed}``, where ``passed`` is True when
    p > significance. A pass means there is insufficient evidence to reject
    normality, not proof that the data are normal.
    """
    variable_name = target_variable or "_".join(predictor_variables)
    print("\nShapiro-Wilk normality test")
    print("H0: the sample comes from a normal distribution. H1: it does not.")
    results = {}
    for label, values in normality_samples(data, target_variable, predictor_variables, test_type).items():
        if len(values) < MIN_GROUP_SIZE:
            raise ValueError(f"'{label}' has fewer than {MIN_GROUP_SIZE} values; Shapiro-Wilk cannot be run.")
        statistic, p_value = stats.shapiro(values)
        passed = bool(p_value > significance)
        if passed:
            verdict = "insufficient evidence to reject normality (this does not prove normality)"
        else:
            verdict = "reject normality"
        print(f"  {label}: W = {statistic:.4f}, p = {p_value:.4f} -> {verdict}.")
        if len(values) > 5000:
            print("    Note: with n > 5000 Shapiro-Wilk flags trivial departures; rely on the Q-Q plot.")
        path = save_qq_plot(values, label, variable_name, output_dir)
        print(f"    Q-Q plot saved to {path}")
        results[label] = passed
    return results


def variance_test(
    data: pd.DataFrame,
    target_variable: str | None,
    predictor_variables: list[str],
    test_type: str,
    significance: float = 0.05,
    id_column: str | None = None,
) -> dict:
    """Test the variance assumption appropriate to the design.

    * Independent designs: median-centred Levene's test (Brown-Forsythe) across
      the groups, or across every factor combination for two-factor designs.
    * paired: not applicable; the paired test only analyses the differences.
    * repeated_measures: Mauchly's test of sphericity, with the
      Greenhouse-Geisser epsilon used to correct the ANOVA if it fails.

    Returns a dict with ``test``, ``statistic``, ``p_value`` and
    ``equal_variances`` (plus ``sphericity`` and ``epsilon`` for repeated measures).
    """
    if test_type in (TWO_GROUPS, MULTIPLE_GROUPS, TWO_FACTOR):
        subset = data[[target_variable] + predictor_variables].dropna()
        grouped = subset.groupby(predictor_variables)[target_variable]
        samples = [group.to_numpy(dtype=float) for _, group in grouped]
        statistic, p_value = stats.levene(*samples, center="median")
        equal = bool(p_value > significance)
        compared = "factor combinations" if test_type == TWO_FACTOR else "groups"
        print(f"\nLevene's test (median-centred) across {len(samples)} {compared}")
        print("H0: the population variances are equal. H1: at least one differs.")
        verdict = "insufficient evidence of unequal variances" if equal else "variances differ"
        print(f"  W = {statistic:.4f}, p = {p_value:.4f} -> {verdict}.")
        return {
            "test": "Levene's test (median-centred)",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "equal_variances": equal,
        }

    if test_type == PAIRED:
        note = ("Not applicable: a paired test analyses the within-subject differences, "
                "so only their normality is assessed.")
        print(f"\nVariance test: {note}")
        return {"test": None, "statistic": None, "p_value": None, "equal_variances": None, "note": note}

    if test_type == REPEATED_MEASURES:
        long = to_long_format(data, id_column, predictor_variables)
        sphericity = pg.sphericity(long, dv="value", within="condition", subject="subject")
        epsilon = pg.epsilon(long, dv="value", within="condition", subject="subject", correction="gg")
        satisfied = bool(sphericity.pval > significance)
        print("\nMauchly's test of sphericity")
        print("H0: the variances of all pairwise differences are equal (sphericity).")
        verdict = ("insufficient evidence against sphericity" if satisfied else
                   "sphericity violated; the Greenhouse-Geisser correction will be applied")
        print(f"  W = {sphericity.W:.4f}, p = {sphericity.pval:.4f}, GG epsilon = {epsilon:.3f} -> {verdict}.")
        return {
            "test": "Mauchly's test of sphericity",
            "statistic": float(sphericity.W),
            "p_value": float(sphericity.pval),
            "equal_variances": None,
            "sphericity": satisfied,
            "epsilon": float(epsilon),
        }

    raise ValueError(f"Unknown test type '{test_type}'.")


# --------------------------------------------------------------------------- #
# 4. Decision tree                                                            #
# --------------------------------------------------------------------------- #

# Independent designs list tests in the order:
# [assumptions met, normal but unequal variances, non-normal].
TESTS_BY_DESIGN = {
    TWO_GROUPS: [STUDENT_T, WELCH_T, MANN_WHITNEY],
    MULTIPLE_GROUPS: [ONE_WAY_ANOVA, WELCH_ANOVA, KRUSKAL_WALLIS],
    TWO_FACTOR: [TWO_WAY_ANOVA, ROBUST_TWO_WAY_ANOVA, ART_ANOVA],
    PAIRED: [PAIRED_T, WILCOXON],
    REPEATED_MEASURES: [RM_ANOVA, FRIEDMAN],
}
DIRECTIONAL_TESTS = {STUDENT_T, WELCH_T, MANN_WHITNEY, PAIRED_T, WILCOXON}


def available_tests(test_type: str) -> list[str]:
    """Return the tests the user may choose manually for a design."""
    if test_type not in TESTS_BY_DESIGN:
        raise ValueError(f"Unknown test type '{test_type}'.")
    return list(TESTS_BY_DESIGN[test_type])


def test_accepts_direction(statistical_test: str) -> bool:
    """Return True if the test supports a one-tailed alternative hypothesis."""
    return statistical_test in DIRECTIONAL_TESTS


def recommend_statistical_test(
    test_type: str, normality_results: dict[str, bool], variance_results: dict | None
) -> str:
    """Recommend a test from the design and the assumption-check results.

    Independent designs: non-normal -> rank-based test; normal with equal
    variances -> classical test; normal with unequal variances -> Welch or
    robust variant. Paired: paired t-test if the differences look normal,
    otherwise Wilcoxon. Repeated measures: RM ANOVA if the residuals look
    normal (Greenhouse-Geisser corrected when sphericity fails), otherwise
    Friedman.
    """
    if not normality_results:
        raise ValueError("Normality results are required to recommend a test.")
    all_normal = all(normality_results.values())

    if test_type in (TWO_GROUPS, MULTIPLE_GROUPS, TWO_FACTOR):
        if not variance_results or variance_results.get("equal_variances") is None:
            raise ValueError("Variance results are required for independent-groups designs.")
        classical, unequal_variance, rank_based = TESTS_BY_DESIGN[test_type]
        if not all_normal:
            return rank_based
        return classical if variance_results["equal_variances"] else unequal_variance

    if test_type == PAIRED:
        return PAIRED_T if all_normal else WILCOXON
    if test_type == REPEATED_MEASURES:
        return RM_ANOVA if all_normal else FRIEDMAN
    raise ValueError(f"Unknown test type '{test_type}'.")


def recommendation_notes(statistical_test: str, variance_results: dict | None = None) -> list[str]:
    """Return caveats the user should read before running the chosen test."""
    notes = {
        MANN_WHITNEY: "Mann-Whitney compares whole distributions (stochastic dominance); it "
                      "only compares medians if both groups have the same shape.",
        KRUSKAL_WALLIS: "Kruskal-Wallis compares distributions; it only compares medians if "
                        "all groups have the same shape.",
        ROBUST_TWO_WAY_ANOVA: "Residuals look normal but variances differ, so F-tests use "
                              "heteroscedasticity-consistent (HC3) standard errors.",
        ART_ANOVA: "Aligned rank transform ANOVA tests main effects and the interaction "
                   "on ranks. Limitations: it requires a fully crossed design, can inflate "
                   "Type I error when variances differ strongly or there are many ties, "
                   "and its effect sizes refer to ranks. With large samples, two-way ANOVA "
                   "(possibly HC3-robust) is often adequate despite non-normal residuals.",
        FRIEDMAN: "The Friedman test ranks each participant's measurements, so it uses only "
                  "their order, not the size of the differences between conditions.",
    }
    result = [notes[statistical_test]] if statistical_test in notes else []
    if statistical_test == RM_ANOVA and variance_results and variance_results.get("sphericity") is False:
        result.append("Sphericity is violated, so the Greenhouse-Geisser corrected p-value "
                      "and degrees of freedom will be reported.")
    return result


# --------------------------------------------------------------------------- #
# 5. Statistical tests                                                        #
# --------------------------------------------------------------------------- #
# Every test returns the dictionary built by ``build_test_result`` so results
# from different tests can be handled in exactly the same way.


def _check_settings(significance: float, direction: str | None = None) -> None:
    """Validate the significance level and (optionally) the direction."""
    if not 0 < significance < 1:
        raise ValueError(f"Significance level must be between 0 and 1, got {significance}.")
    if direction is not None and direction not in DIRECTIONS:
        raise ValueError(f"Direction must be one of {DIRECTIONS}, got '{direction}'.")


def interpret_p_value(p_value: float, significance: float) -> str:
    """Describe a p-value in words relative to the significance level."""
    if p_value < significance:
        return f"p = {p_value:.4g} < {significance}: reject the null hypothesis."
    return (f"p = {p_value:.4g} >= {significance}: fail to reject the null hypothesis "
            f"(this is not evidence that the null hypothesis is true).")


def build_test_result(
    statistical_test: str,
    test_statistic,
    p_value,
    significance: float,
    degrees_of_freedom=None,
    effect_size=None,
    effect_size_name: str | None = None,
    confidence_interval: tuple[float, float] | None = None,
    test_direction: str | None = None,
    groups: list | None = None,
    post_hoc: dict | None = None,
    notes: list[str] | None = None,
) -> dict:
    """Assemble the standard result dictionary returned by every test function.

    For multi-effect tests (two-way ANOVA, ART) the statistic, degrees of
    freedom, p-value, significance and effect size are dicts keyed by effect.
    """
    if isinstance(p_value, dict):
        significant = {effect: bool(p < significance) for effect, p in p_value.items()}
        interpretation = {effect: interpret_p_value(p, significance) for effect, p in p_value.items()}
    else:
        significant = bool(p_value < significance)
        interpretation = interpret_p_value(p_value, significance)
    return {
        "statistical_test": statistical_test,
        "test_statistic": test_statistic,
        "degrees_of_freedom": degrees_of_freedom,
        "p_value": p_value,
        "significant": significant,
        "interpretation": interpretation,
        "effect_size": effect_size,
        "effect_size_name": effect_size_name,
        "confidence_interval": confidence_interval,
        "test_direction": test_direction,
        "groups": groups,
        "post_hoc": post_hoc,
        "notes": notes or [],
    }


def _confidence_interval_note(direction: str, significance: float) -> str:
    """Explain the level and sidedness of a confidence interval."""
    sides = "two-sided" if direction == "two-sided" else "one-sided (matching the one-tailed test)"
    return f"the {1 - significance:.0%} confidence interval for this difference is {sides}."


def _format_post_hoc(table: pd.DataFrame, p_column: str, method: str, significance: float) -> dict:
    """Convert a pingouin pairwise table into a plain dictionary."""
    comparisons = [
        {
            "group_1": row["A"],
            "group_2": row["B"],
            "p_value": float(row[p_column]),
            "significant": bool(row[p_column] < significance),
        }
        for _, row in table.iterrows()
    ]
    return {"method": method, "comparisons": comparisons}


# ----- Two independent groups ---------------------------------------------- #


def _two_independent_samples(
    data: pd.DataFrame, target_variable: str, predictor_variable: str
) -> tuple[list, np.ndarray, np.ndarray]:
    """Return the two group labels (sorted) and their samples."""
    labels, samples = split_groups(data, target_variable, predictor_variable)
    if len(labels) != 2:
        raise ValueError(f"'{predictor_variable}' must have exactly two groups; found {len(labels)}.")
    if min(len(sample) for sample in samples) < 2:
        raise ValueError("Each group needs at least two observations.")
    return labels, samples[0], samples[1]


def _independent_t_test(data, target_variable, predictor_variable, direction, significance, equal_var):
    """Shared implementation of Student's and Welch's t-tests."""
    _check_settings(significance, direction)
    labels, first, second = _two_independent_samples(data, target_variable, predictor_variable)
    result = stats.ttest_ind(first, second, equal_var=equal_var, alternative=direction)
    ci = result.confidence_interval(confidence_level=1 - significance)

    var1, var2 = first.var(ddof=1), second.var(ddof=1)
    n1, n2 = len(first), len(second)
    if equal_var:
        sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))  # Pooled SD.
    else:
        sd = np.sqrt((var1 + var2) / 2)  # Average-variance SD (Welch).
    cohens_d = (first.mean() - second.mean()) / sd

    return build_test_result(
        STUDENT_T if equal_var else WELCH_T,
        float(result.statistic),
        float(result.pvalue),
        significance,
        degrees_of_freedom=float(result.df),
        effect_size=float(cohens_d),
        effect_size_name="Cohen's d",
        confidence_interval=(float(ci.low), float(ci.high)),
        test_direction=direction,
        groups=labels,
        notes=[f"Difference = mean of '{labels[0]}' minus mean of '{labels[1]}'; "
               + _confidence_interval_note(direction, significance)],
    )


def student_t_test(data: pd.DataFrame, target_variable: str, predictor_variable: str,
                   direction: str = "two-sided", significance: float = 0.05) -> dict:
    """Student's independent t-test (assumes normality and equal variances)."""
    return _independent_t_test(data, target_variable, predictor_variable, direction, significance, True)


def welch_t_test(data: pd.DataFrame, target_variable: str, predictor_variable: str,
                 direction: str = "two-sided", significance: float = 0.05) -> dict:
    """Welch's independent t-test (assumes normality, not equal variances)."""
    return _independent_t_test(data, target_variable, predictor_variable, direction, significance, False)


def mann_whitney_test(data: pd.DataFrame, target_variable: str, predictor_variable: str,
                      direction: str = "two-sided", significance: float = 0.05) -> dict:
    """Mann-Whitney U test with the rank-biserial correlation as effect size.

    A positive rank-biserial correlation means values in the first (sorted)
    group tend to be larger.
    """
    _check_settings(significance, direction)
    labels, first, second = _two_independent_samples(data, target_variable, predictor_variable)
    result = pg.mwu(first, second, alternative=direction).iloc[0]
    return build_test_result(
        MANN_WHITNEY,
        float(result["U_val"]),
        float(result["p_val"]),
        significance,
        effect_size=float(result["RBC"]),
        effect_size_name="Rank-biserial correlation",
        test_direction=direction,
        groups=labels,
        notes=[f"U is reported for group '{labels[0]}'."],
    )


# ----- Three or more independent groups ------------------------------------ #


def _multiple_group_subset(data, target_variable, predictor_variable) -> tuple[pd.DataFrame, list]:
    """Return the complete-case subset and sorted labels for a one-way design."""
    labels, samples = split_groups(data, target_variable, predictor_variable)
    if len(labels) < 2:
        raise ValueError(f"'{predictor_variable}' must have at least two groups.")
    if min(len(sample) for sample in samples) < 2:
        raise ValueError("Each group needs at least two observations.")
    return data[[target_variable, predictor_variable]].dropna(), labels


def one_way_anova(data: pd.DataFrame, target_variable: str, predictor_variable: str,
                  significance: float = 0.05) -> dict:
    """One-way ANOVA with eta squared, followed by Tukey HSD if significant."""
    _check_settings(significance)
    subset, labels = _multiple_group_subset(data, target_variable, predictor_variable)
    row = pg.anova(data=subset, dv=target_variable, between=predictor_variable).iloc[0]
    p_value = float(row["p_unc"])
    post_hoc = None
    if p_value < significance:
        table = pg.pairwise_tukey(data=subset, dv=target_variable, between=predictor_variable)
        post_hoc = _format_post_hoc(table, "p_tukey", "Tukey HSD", significance)
    return build_test_result(
        ONE_WAY_ANOVA, float(row["F"]), p_value, significance,
        degrees_of_freedom=(int(row["ddof1"]), int(row["ddof2"])),
        effect_size=float(row["np2"]), effect_size_name="Eta squared",
        groups=labels, post_hoc=post_hoc,
    )


def welch_anova(data: pd.DataFrame, target_variable: str, predictor_variable: str,
                significance: float = 0.05) -> dict:
    """Welch's ANOVA (unequal variances), followed by Games-Howell if significant."""
    _check_settings(significance)
    subset, labels = _multiple_group_subset(data, target_variable, predictor_variable)
    row = pg.welch_anova(data=subset, dv=target_variable, between=predictor_variable).iloc[0]
    p_value = float(row["p_unc"])
    post_hoc = None
    if p_value < significance:
        table = pg.pairwise_gameshowell(data=subset, dv=target_variable, between=predictor_variable)
        post_hoc = _format_post_hoc(table, "pval", "Games-Howell", significance)
    return build_test_result(
        WELCH_ANOVA, float(row["F"]), p_value, significance,
        degrees_of_freedom=(float(row["ddof1"]), float(row["ddof2"])),
        effect_size=float(row["np2"]), effect_size_name="Eta squared",
        groups=labels, post_hoc=post_hoc,
    )


def kruskal_wallis_test(data: pd.DataFrame, target_variable: str, predictor_variable: str,
                        significance: float = 0.05) -> dict:
    """Kruskal-Wallis H test with epsilon squared, followed by Holm-corrected
    pairwise Mann-Whitney tests if significant."""
    _check_settings(significance)
    subset, labels = _multiple_group_subset(data, target_variable, predictor_variable)
    row = pg.kruskal(data=subset, dv=target_variable, between=predictor_variable).iloc[0]
    h_statistic, p_value = float(row["H"]), float(row["p_unc"])
    epsilon_squared = h_statistic / (len(subset) - 1)
    post_hoc = None
    if p_value < significance:
        table = pg.pairwise_tests(data=subset, dv=target_variable, between=predictor_variable,
                                  parametric=False, padjust="holm")
        post_hoc = _format_post_hoc(table, "p_corr", "Pairwise Mann-Whitney U, Holm-corrected", significance)
    return build_test_result(
        KRUSKAL_WALLIS, h_statistic, p_value, significance,
        degrees_of_freedom=int(row["ddof1"]),
        effect_size=epsilon_squared, effect_size_name="Epsilon squared",
        groups=labels, post_hoc=post_hoc,
    )


# ----- Two factors ----------------------------------------------------------- #


def _two_factor_frame(data, target_variable, predictor_variables) -> pd.DataFrame:
    """Return a frame with columns y, a, b (complete cases) for formula fitting."""
    if len(predictor_variables) != 2:
        raise ValueError("Two-factor tests need exactly two predictor variables.")
    columns = [target_variable] + list(predictor_variables)
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise ValueError(f"Column(s) {missing} are not in the dataset.")
    subset = data[columns].dropna()
    frame = pd.DataFrame({
        "y": pd.to_numeric(subset[target_variable]),
        "a": subset[predictor_variables[0]].astype(str),
        "b": subset[predictor_variables[1]].astype(str),
    })
    if frame.groupby(["a", "b"]).size().min() < 2 or frame.groupby(["a", "b"]).ngroups < (
        frame["a"].nunique() * frame["b"].nunique()
    ):
        raise ValueError("Every combination of the two factors needs at least two observations.")
    return frame


def _factorial_anova_table(frame: pd.DataFrame, robust: str | None = None) -> pd.DataFrame:
    """Type III ANOVA table (sum-to-zero contrasts) with rows a, b, a:b, Residual."""
    model = smf.ols("y ~ C(a, Sum) * C(b, Sum)", data=frame).fit()
    table = anova_lm(model, typ=3, robust=robust)
    table = table.rename(index={"C(a, Sum)": "a", "C(b, Sum)": "b", "C(a, Sum):C(b, Sum)": "a:b"})
    return table.drop(index="Intercept")


def _effect_names(predictor_variables: list[str]) -> dict[str, str]:
    """Map internal effect keys to readable names."""
    first, second = predictor_variables
    return {"a": first, "b": second, "a:b": f"{first} x {second}"}


def two_way_anova(data: pd.DataFrame, target_variable: str, predictor_variables: list[str],
                  significance: float = 0.05, robust: bool = False) -> dict:
    """Two-way ANOVA with interaction (Type III sums of squares) and partial eta squared.

    With ``robust=True`` the F-tests use HC3 heteroscedasticity-consistent
    standard errors; effect sizes always come from the classical table.
    """
    _check_settings(significance)
    frame = _two_factor_frame(data, target_variable, predictor_variables)
    classical = _factorial_anova_table(frame)
    table = _factorial_anova_table(frame, robust="hc3") if robust else classical
    names = _effect_names(predictor_variables)
    residual_df = float(classical.loc["Residual", "df"])
    residual_ss = float(classical.loc["Residual", "sum_sq"])

    statistic, dof, p_value, effect_size = {}, {}, {}, {}
    for key, name in names.items():
        statistic[name] = float(table.loc[key, "F"])
        dof[name] = (float(table.loc[key, "df"]), residual_df)
        p_value[name] = float(table.loc[key, "PR(>F)"])
        effect_ss = float(classical.loc[key, "sum_sq"])
        effect_size[name] = effect_ss / (effect_ss + residual_ss)

    notes = ["Type III sums of squares with sum-to-zero contrasts (valid for unbalanced designs)."]
    if p_value[names["a:b"]] < significance:
        notes.append("The interaction is significant: interpret the main effects with caution "
                     "and examine simple effects (the effect of one factor at each level of the other).")
    return build_test_result(
        ROBUST_TWO_WAY_ANOVA if robust else TWO_WAY_ANOVA,
        statistic, p_value, significance,
        degrees_of_freedom=dof, effect_size=effect_size, effect_size_name="Partial eta squared",
        groups=[group_labels(data[p]) for p in predictor_variables], notes=notes,
    )


def robust_two_way_anova(data: pd.DataFrame, target_variable: str, predictor_variables: list[str],
                         significance: float = 0.05) -> dict:
    """Two-way ANOVA with HC3 robust standard errors (for unequal variances)."""
    return two_way_anova(data, target_variable, predictor_variables, significance, robust=True)


def aligned_rank_transform_anova(data: pd.DataFrame, target_variable: str,
                                 predictor_variables: list[str], significance: float = 0.05) -> dict:
    """Aligned rank transform (ART) ANOVA for two factors (Wobbrock et al., 2011).

    For each effect, the response is aligned (residual plus the estimated
    effect), ranked, and a full factorial ANOVA on the ranks is run; only the
    row for that effect is kept.
    """
    _check_settings(significance)
    frame = _two_factor_frame(data, target_variable, predictor_variables)
    grand_mean = frame["y"].mean()
    cell_mean = frame.groupby(["a", "b"])["y"].transform("mean")
    a_mean = frame.groupby("a")["y"].transform("mean")
    b_mean = frame.groupby("b")["y"].transform("mean")
    residual = frame["y"] - cell_mean
    aligned = {
        "a": residual + (a_mean - grand_mean),
        "b": residual + (b_mean - grand_mean),
        "a:b": residual + (cell_mean - a_mean - b_mean + grand_mean),
    }

    names = _effect_names(predictor_variables)
    statistic, dof, p_value, effect_size = {}, {}, {}, {}
    for key, name in names.items():
        table = _factorial_anova_table(frame.assign(y=aligned[key].rank()))
        effect_ss = float(table.loc[key, "sum_sq"])
        residual_ss = float(table.loc["Residual", "sum_sq"])
        statistic[name] = float(table.loc[key, "F"])
        dof[name] = (float(table.loc[key, "df"]), float(table.loc["Residual", "df"]))
        p_value[name] = float(table.loc[key, "PR(>F)"])
        effect_size[name] = effect_ss / (effect_ss + residual_ss)

    return build_test_result(
        ART_ANOVA, statistic, p_value, significance,
        degrees_of_freedom=dof, effect_size=effect_size,
        effect_size_name="Partial eta squared (on aligned ranks)",
        groups=[group_labels(data[p]) for p in predictor_variables],
        notes=recommendation_notes(ART_ANOVA)
        + ["Post-hoc contrasts for ART need the ART-C procedure, which is not implemented."],
    )


# ----- Paired and repeated measures ---------------------------------------- #


def _paired_samples(data, first_column, second_column) -> tuple[np.ndarray, np.ndarray]:
    """Return complete-case arrays for two paired measurement columns."""
    for column in (first_column, second_column):
        if column not in data.columns:
            raise ValueError(f"Column '{column}' is not in the dataset.")
        if not _is_numeric(data[column]):
            raise ValueError(f"Measurement column '{column}' must be numeric.")
    subset = data[[first_column, second_column]].dropna()
    if len(subset) < MIN_GROUP_SIZE:
        raise ValueError(f"At least {MIN_GROUP_SIZE} complete pairs are required.")
    return subset[first_column].to_numpy(dtype=float), subset[second_column].to_numpy(dtype=float)


def paired_t_test(data: pd.DataFrame, first_column: str, second_column: str,
                  direction: str = "two-sided", significance: float = 0.05) -> dict:
    """Paired t-test on first minus second, with Cohen's d_z and a CI for the mean difference."""
    _check_settings(significance, direction)
    first, second = _paired_samples(data, first_column, second_column)
    result = stats.ttest_rel(first, second, alternative=direction)
    ci = result.confidence_interval(confidence_level=1 - significance)
    differences = first - second
    return build_test_result(
        PAIRED_T, float(result.statistic), float(result.pvalue), significance,
        degrees_of_freedom=float(result.df),
        effect_size=float(differences.mean() / differences.std(ddof=1)),
        effect_size_name="Cohen's d_z",
        confidence_interval=(float(ci.low), float(ci.high)),
        test_direction=direction, groups=[first_column, second_column],
        notes=[f"Difference = '{first_column}' minus '{second_column}'; "
               + _confidence_interval_note(direction, significance)],
    )


def wilcoxon_test(data: pd.DataFrame, first_column: str, second_column: str,
                  direction: str = "two-sided", significance: float = 0.05) -> dict:
    """Wilcoxon signed-rank test on first minus second, with the matched-pairs
    rank-biserial correlation as effect size. Zero differences are discarded."""
    _check_settings(significance, direction)
    first, second = _paired_samples(data, first_column, second_column)
    if np.all(first == second):
        raise ValueError("All paired differences are zero; the Wilcoxon test is undefined.")
    result = pg.wilcoxon(first, second, alternative=direction).iloc[0]
    return build_test_result(
        WILCOXON, float(result["W_val"]), float(result["p_val"]), significance,
        effect_size=float(result["RBC"]),
        effect_size_name="Matched-pairs rank-biserial correlation",
        test_direction=direction, groups=[first_column, second_column],
        notes=[f"Difference = '{first_column}' minus '{second_column}'; zero differences are discarded."],
    )


def _repeated_long_data(data, id_column, measurement_columns) -> pd.DataFrame:
    """Validate inputs and return long-format data for repeated-measures tests."""
    if len(measurement_columns) < 2:
        raise ValueError("At least two measurement columns are required.")
    for column in measurement_columns:
        if column in data.columns and not _is_numeric(data[column]):
            raise ValueError(f"Measurement column '{column}' must be numeric.")
    long = to_long_format(data, id_column, measurement_columns)
    if long["subject"].nunique() < MIN_GROUP_SIZE:
        raise ValueError(f"At least {MIN_GROUP_SIZE} participants with complete data are required.")
    return long


def repeated_measures_anova(data: pd.DataFrame, id_column: str | None, measurement_columns: list[str],
                            significance: float = 0.05) -> dict:
    """One-way repeated-measures ANOVA with Mauchly's test and Greenhouse-Geisser correction.

    If sphericity is rejected at ``significance``, the GG-corrected p-value
    and degrees of freedom are reported. Holm-corrected paired t-tests follow
    a significant result.
    """
    _check_settings(significance)
    long = _repeated_long_data(data, id_column, measurement_columns)
    table = pg.rm_anova(data=long, dv="value", within="condition", subject="subject",
                        correction=True, detailed=True, effsize="np2")
    effect, error = table.iloc[0], table.iloc[1]
    df_effect, df_error = float(effect["DF"]), float(error["DF"])
    p_value = float(effect["p_unc"])
    notes = []
    if len(measurement_columns) > 2 and float(effect["p_spher"]) <= significance:
        epsilon = float(effect["eps"])
        p_value = float(effect["p_GG_corr"])
        df_effect, df_error = df_effect * epsilon, df_error * epsilon
        notes.append(f"Sphericity violated (Mauchly p = {float(effect['p_spher']):.4g}); "
                     f"Greenhouse-Geisser correction applied (epsilon = {epsilon:.3f}).")
    post_hoc = None
    if p_value < significance:
        pairwise = pg.pairwise_tests(data=long, dv="value", within="condition", subject="subject",
                                     parametric=True, padjust="holm")
        post_hoc = _format_post_hoc(pairwise, "p_corr", "Paired t-tests, Holm-corrected", significance)
    return build_test_result(
        RM_ANOVA, float(effect["F"]), p_value, significance,
        degrees_of_freedom=(df_effect, df_error),
        effect_size=float(effect["np2"]), effect_size_name="Partial eta squared",
        groups=list(measurement_columns), post_hoc=post_hoc, notes=notes,
    )


def friedman_test(data: pd.DataFrame, id_column: str | None, measurement_columns: list[str],
                  significance: float = 0.05) -> dict:
    """Friedman test with Kendall's W, followed by Holm-corrected pairwise
    Wilcoxon tests if significant."""
    _check_settings(significance)
    long = _repeated_long_data(data, id_column, measurement_columns)
    row = pg.friedman(data=long, dv="value", within="condition", subject="subject").iloc[0]
    p_value = float(row["p_unc"])
    post_hoc = None
    if p_value < significance:
        pairwise = pg.pairwise_tests(data=long, dv="value", within="condition", subject="subject",
                                     parametric=False, padjust="holm")
        post_hoc = _format_post_hoc(pairwise, "p_corr", "Wilcoxon signed-rank, Holm-corrected", significance)
    return build_test_result(
        FRIEDMAN, float(row["Q"]), p_value, significance,
        degrees_of_freedom=int(row["ddof1"]),
        effect_size=float(row["W"]), effect_size_name="Kendall's W",
        groups=list(measurement_columns), post_hoc=post_hoc,
    )


# ----- Dispatcher ---------------------------------------------------------- #

TEST_FUNCTIONS = {
    STUDENT_T: student_t_test,
    WELCH_T: welch_t_test,
    MANN_WHITNEY: mann_whitney_test,
    ONE_WAY_ANOVA: one_way_anova,
    WELCH_ANOVA: welch_anova,
    KRUSKAL_WALLIS: kruskal_wallis_test,
    TWO_WAY_ANOVA: two_way_anova,
    ROBUST_TWO_WAY_ANOVA: robust_two_way_anova,
    ART_ANOVA: aligned_rank_transform_anova,
    PAIRED_T: paired_t_test,
    WILCOXON: wilcoxon_test,
    RM_ANOVA: repeated_measures_anova,
    FRIEDMAN: friedman_test,
}


def run_statistical_test(statistical_test: str, data: pd.DataFrame, design: dict,
                         direction: str | None, significance: float) -> dict:
    """Call the function for ``statistical_test`` with the arguments it needs.

    ``design`` is the dict returned by ``select_variables``.
    """
    if statistical_test not in TEST_FUNCTIONS:
        raise ValueError(f"Unknown statistical test '{statistical_test}'.")
    test_function = TEST_FUNCTIONS[statistical_test]
    target = design["target_variable"]
    predictors = design["predictor_variables"]
    direction = direction or "two-sided"

    if statistical_test in (STUDENT_T, WELCH_T, MANN_WHITNEY):
        return test_function(data, target, predictors[0], direction, significance)
    if statistical_test in (ONE_WAY_ANOVA, WELCH_ANOVA, KRUSKAL_WALLIS):
        return test_function(data, target, predictors[0], significance)
    if statistical_test in (TWO_WAY_ANOVA, ROBUST_TWO_WAY_ANOVA, ART_ANOVA):
        return test_function(data, target, predictors, significance)
    if statistical_test in (PAIRED_T, WILCOXON):
        return test_function(data, predictors[0], predictors[1], direction, significance)
    return test_function(data, design["id_column"], predictors, significance)


# --------------------------------------------------------------------------- #
# 6. Interactive layer (the only functions that call input())                 #
# --------------------------------------------------------------------------- #

PAIRED_CHOICE = "P"
DESIGN_MENU = {"1": TWO_GROUPS, "2": MULTIPLE_GROUPS, "3": TWO_FACTOR, "4": PAIRED}


def ask_user(prompt: str, valid_options: list) -> str:
    """Ask a question until a valid option is entered.

    Returns the option as written in ``valid_options``. Raises ``UserQuit`` if
    the user enters Q (unless Q is itself a valid option).
    """
    while True:
        response = input(prompt)
        answer = validate_input(response, valid_options)
        if answer is not None:
            return answer
        if is_quit(response):
            raise UserQuit
        print(f"Invalid response '{response.strip()}'. Valid options: {list(valid_options)}")


def ask_yes_no(question: str) -> bool:
    """Ask a Y/N question; return True for Y."""
    return ask_user(f"\n{question}\n\nY. Yes.\nN. No.\n> ", ["Y", "N"]) == "Y"


def ask_columns(prompt: str, valid_columns: list[str], count: int | None = None) -> list[str]:
    """Ask for a comma-separated list of columns until a valid list is entered.

    If ``count`` is given, exactly that many columns are required.
    """
    while True:
        response = input(prompt)
        columns = parse_column_list(response, valid_columns)
        if columns is not None and (count is None or len(columns) == count):
            return columns
        if is_quit(response):
            raise UserQuit
        needed = f"exactly {count} " if count else ""
        print(f"Invalid selection. Enter {needed}column name(s) from {valid_columns}, separated by commas.")


def ask_target_variable(data: pd.DataFrame) -> str:
    """Question 1: return the target column, or ``PAIRED_CHOICE`` for a paired test."""
    columns = list(data.columns)
    prompt = (
        "\nPlease select the target (dependent) variable.\n\n"
        f"Available columns:\n{columns}\n\n"
        "Enter:\n"
        "- A column name to select the target variable.\n"
        "- P to select a paired test.\n"
        "- Q to quit.\n> "
    )
    while True:
        answer = ask_user(prompt, columns + [PAIRED_CHOICE])
        if answer == PAIRED_CHOICE:
            return PAIRED_CHOICE
        ok, reason = validate_target(data, answer)
        if ok:
            return answer
        print(reason)


def ask_design(data: pd.DataFrame, target_variable: str) -> tuple[str, list[str]]:
    """Question 2: return ``(test_type, predictor_variables)`` for the chosen design.

    Returns ``(PAIRED, [])`` if the user chooses option 4. The chosen design is
    validated against the data and the question is repeated with an
    explanation if the data do not fit.
    """
    prompt = (
        "\nWhat type of statistical analysis would you like to perform?\n\n"
        "1. One categorical predictor variable with exactly two independent groups and a "
        "continuous target variable.\n"
        "2. One categorical predictor variable with three or more independent groups and a "
        "continuous target variable.\n"
        "3. Two categorical predictor variables and a continuous target variable.\n"
        "4. Paired or repeated-measures analysis.\n"
        "Q. Quit.\n> "
    )
    while True:
        test_type = DESIGN_MENU[ask_user(prompt, list(DESIGN_MENU))]
        if test_type == PAIRED:
            return PAIRED, []

        candidates = candidate_predictors(data, target_variable, test_type)
        n_needed = 2 if test_type == TWO_FACTOR else 1
        if len(candidates) < n_needed:
            print(
                f"The dataset has no suitable predictor column(s) for this design. Categorical "
                f"columns and their group counts: "
                f"{ {c: data[c].nunique() for c in data.columns if can_be_categorical(data[c])} }. "
                f"Please choose another option."
            )
            continue

        noun = "the two predictor variables, separated by a comma" if n_needed == 2 else "the predictor variable"
        predictors = ask_columns(
            f"\nSuitable predictor columns: {candidates}\nEnter {noun} (or Q to quit):\n> ",
            candidates,
            count=n_needed,
        )
        ok, reason = validate_design(data, target_variable, predictors, test_type)
        if ok:
            return test_type, predictors
        print(f"{reason}\nPlease choose another option.")


def ask_paired_columns(data: pd.DataFrame) -> tuple[str | None, list[str], str]:
    """Paired workflow: return ``(id_column, measurement_columns, test_type)``.

    ``test_type`` is ``PAIRED`` for two measurements and ``REPEATED_MEASURES``
    for three or more.
    """
    print(
        "\nPaired and repeated-measures analyses use wide-format data: one row per participant, "
        "an optional ID column and one numeric column per measurement occasion."
    )
    columns = list(data.columns)
    while True:
        id_answer = ask_user(
            f"\nEnter the participant ID column from {columns},\n"
            "or N if there is no ID column (each row is already one participant), or Q to quit.\n> ",
            columns + ["N"],
        )
        id_column = None if id_answer == "N" else id_answer
        numeric_columns = [c for c in columns if c != id_column and _is_numeric(data[c])]
        measurement_columns = ask_columns(
            f"\nEnter the measurement columns in order, separated by commas "
            f"(e.g. Before, After).\nNumeric columns: {numeric_columns}\n> ",
            numeric_columns,
        )
        ok, reason = validate_paired_design(data, id_column, measurement_columns)
        if ok:
            test_type = PAIRED if len(measurement_columns) == 2 else REPEATED_MEASURES
            return id_column, measurement_columns, test_type
        print(f"{reason}\nPlease select the columns again.")


def select_variables(data: pd.DataFrame) -> dict:
    """Run questions 1 and 2 and return the selected design.

    Returns a dict with keys ``test_type``, ``target_variable``,
    ``predictor_variables`` and ``id_column``. For paired designs the
    measurement columns are stored in ``predictor_variables`` (they are the
    levels of the within-subject factor) and ``target_variable`` is None.
    """
    target_variable = ask_target_variable(data)
    if target_variable != PAIRED_CHOICE:
        predictors = [column for column in data.columns if column != target_variable]
        print(f"\nTarget variable: '{target_variable}'. Potential predictor variables: {predictors}")
        test_type, predictor_variables = ask_design(data, target_variable)
        if test_type != PAIRED:
            return {
                "test_type": test_type,
                "target_variable": target_variable,
                "predictor_variables": predictor_variables,
                "id_column": None,
            }
        print("Option 4 does not use a single target column; switching to the paired workflow.")

    id_column, measurement_columns, test_type = ask_paired_columns(data)
    return {
        "test_type": test_type,
        "target_variable": None,
        "predictor_variables": measurement_columns,
        "id_column": id_column,
    }


def _hypothesis_text(statistical_test: str, first, second, symbol: str) -> str:
    """Describe a one-tailed alternative hypothesis with explicit group order."""
    if statistical_test in (STUDENT_T, WELCH_T):
        return f"mean of '{first}' {symbol} mean of '{second}'"
    if statistical_test == PAIRED_T:
        return f"mean of '{first}' {symbol} mean of '{second}' (mean difference {symbol} 0)"
    if statistical_test == WILCOXON:
        return f"'{first}' values tend to be {'greater' if symbol == '>' else 'less'} than '{second}' values"
    return f"values in '{first}' tend to be {'greater' if symbol == '>' else 'less'} than in '{second}'"


def get_test_direction(statistical_test: str, groups: list) -> str:
    """Ask for a one- or two-tailed test and return 'two-sided', 'greater' or 'less'.

    ``groups`` gives the comparison order: 'greater' means groups[0] > groups[1].
    """
    first, second = groups
    tails = ask_user("\nWould you like to perform:\n\n1. A one-tailed test.\n2. A two-tailed test.\n> ",
                     ["1", "2"])
    if tails == "2":
        return "two-sided"
    greater = _hypothesis_text(statistical_test, first, second, ">")
    less = _hypothesis_text(statistical_test, first, second, "<")
    choice = ask_user(
        f"\nWhich direction would you like to test?\n\n1. Greater than: {greater}.\n"
        f"2. Less than: {less}.\n> ",
        ["1", "2"],
    )
    return "greater" if choice == "1" else "less"


def choose_statistical_test(test_type: str, normality_results: dict | None,
                            variance_results: dict | None) -> str:
    """Recommend a test (if assumptions were checked) and let the user confirm or override."""
    tests = available_tests(test_type)
    if normality_results is not None:
        recommended = recommend_statistical_test(test_type, normality_results, variance_results)
        print(f"\nBased on your dataset and selected assumptions,\n"
              f"the recommended statistical test is: {recommended}")
        for note in recommendation_notes(recommended, variance_results):
            print(f"Note: {note}")
        answer = ask_user("\nWould you like to perform the recommended test?\n\n"
                          "Y. Yes.\nN. No, I would like to select another test.\n> ", ["Y", "N"])
        if answer == "Y":
            return recommended
        print("You are overriding the recommendation; the chosen test's assumptions may not hold.")
    else:
        print("\nAssumptions were not tested. Manual selection means the assumptions of the "
              "chosen test have not been verified.")

    menu = "\n".join(f"{number}. {test}." for number, test in enumerate(tests, start=1))
    choice = ask_user(f"\nSelect a statistical test:\n\n{menu}\n> ",
                      [str(number) for number in range(1, len(tests) + 1)])
    selected = tests[int(choice) - 1]
    for note in recommendation_notes(selected, variance_results):
        print(f"Note: {note}")
    return selected


def build_results(design: dict, normality_results: dict | None, variance_results: dict | None,
                  test_results: dict, significance: float) -> dict:
    """Combine the design, assumption checks and test output into the final dictionary.

    Values that do not apply or were not calculated are None.
    """
    return {
        "target_variable": design["target_variable"],
        "predictor_variables": design["predictor_variables"],
        "id_column": design["id_column"],
        "test_type": design["test_type"],
        "normality_results": normality_results,
        "variance_results": variance_results,
        "statistical_test": test_results["statistical_test"],
        "test_direction": test_results["test_direction"],
        "significance_level": significance,
        "test_statistic": test_results["test_statistic"],
        "degrees_of_freedom": test_results["degrees_of_freedom"],
        "p_value": test_results["p_value"],
        "significant": test_results["significant"],
        "interpretation": test_results["interpretation"],
        "effect_size": test_results["effect_size"],
        "effect_size_name": test_results["effect_size_name"],
        "confidence_interval": test_results["confidence_interval"],
        "groups": test_results["groups"],
        "post_hoc": test_results["post_hoc"],
        "notes": test_results["notes"],
    }


def _format_value(value) -> str:
    """Format numbers, tuples and None for the printed summary."""
    if value is None:
        return "n/a"
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(_format_value(v) for v in value) + ")"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4g}"
    return str(value)


def print_summary(results: dict) -> None:
    """Print a human-readable summary of the final results dictionary."""
    print("\n" + "=" * 60)
    print("STATISTICAL TEST SUMMARY")
    print("=" * 60)
    if results["target_variable"] is not None:
        print(f"Target variable:     {results['target_variable']}")
        print(f"Predictor(s):        {results['predictor_variables']}")
    else:
        print(f"Measurements:        {results['predictor_variables']} (ID column: {results['id_column']})")
    print(f"Design:              {results['test_type']}")
    print(f"Test:                {results['statistical_test']}")
    if results["test_direction"] is not None:
        print(f"Alternative:         {results['test_direction']}  (group order: {results['groups']})")
    print(f"Significance level:  {results['significance_level']}")

    if isinstance(results["p_value"], dict):
        for effect in results["p_value"]:
            print(f"\n  {effect}: F = {_format_value(results['test_statistic'][effect])}, "
                  f"df = {_format_value(results['degrees_of_freedom'][effect])}, "
                  f"p = {_format_value(results['p_value'][effect])}, "
                  f"{results['effect_size_name']} = {_format_value(results['effect_size'][effect])}")
            print(f"    {results['interpretation'][effect]}")
    else:
        print(f"Test statistic:      {_format_value(results['test_statistic'])}")
        print(f"Degrees of freedom:  {_format_value(results['degrees_of_freedom'])}")
        print(f"p-value:             {_format_value(results['p_value'])}")
        if results["effect_size"] is not None:
            print(f"Effect size:         {results['effect_size_name']} = {_format_value(results['effect_size'])}")
        if results["confidence_interval"] is not None:
            print(f"Confidence interval: {_format_value(results['confidence_interval'])}")
        print(f"Conclusion:          {results['interpretation']}")

    if results["post_hoc"]:
        print(f"\nPost-hoc comparisons ({results['post_hoc']['method']}):")
        for row in results["post_hoc"]["comparisons"]:
            flag = "significant" if row["significant"] else "not significant"
            print(f"  {row['group_1']} vs {row['group_2']}: p = {row['p_value']:.4g} ({flag})")
    for note in results["notes"]:
        print(f"Note: {note}")
    print("=" * 60)


def statistical_testing(source: str | Path | pd.DataFrame, significance: float = 0.05,
                        output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> dict | None:
    """Run the interactive statistical testing workflow on a CSV file or a DataFrame.

    ``source`` is a path to a .csv file or a pandas DataFrame (which is not
    modified).

    Steps: load and clean the data, describe it, ask for the target and the
    design, optionally test assumptions, recommend a test, let the user
    confirm or override it, ask for the direction where relevant, run the
    test and print a summary.

    Returns the results dictionary, or None if the user quits.
    """
    _check_settings(significance)
    data = load_data(source)
    describe_dataset(data)

    try:
        design = select_variables(data)
        test_type = design["test_type"]

        normality_results = variance_results = None
        if ask_yes_no("Would you like to test the assumptions of normality and equal variances?"):
            normality_results = normality_test(data, design["target_variable"], design["predictor_variables"],
                                               test_type, significance, output_dir)
            variance_results = variance_test(data, design["target_variable"], design["predictor_variables"],
                                             test_type, significance, design["id_column"])

        statistical_test = choose_statistical_test(test_type, normality_results, variance_results)

        direction = None
        if test_accepts_direction(statistical_test):
            if test_type == PAIRED:
                groups = design["predictor_variables"]
            else:
                groups = group_labels(data[design["predictor_variables"][0]])
            direction = get_test_direction(statistical_test, groups)
    except UserQuit:
        print("\nExiting: no statistical test was performed.")
        return None

    test_results = run_statistical_test(statistical_test, data, design, direction, significance)
    results = build_results(design, normality_results, variance_results, test_results, significance)
    print_summary(results)
    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3):
        print("Usage: python statistical_testing_function.py <file.csv> [significance]")
        sys.exit(1)
    statistical_testing(sys.argv[1], float(sys.argv[2]) if len(sys.argv) == 3 else 0.05)
