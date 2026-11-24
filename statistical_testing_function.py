import itertools

import numpy as np
import pandas as pd
from scipy import special, stats
from pathlib import Path
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests


# ----------------------------------------------------------------------
# Input helpers
# ----------------------------------------------------------------------
class _UserQuit(Exception):
    """Raised when the user enters 'q' at any prompt."""


def _ask(prompt: str) -> str:
    """Ask for input; entering 'q' at any prompt quits the program."""
    answer = input(prompt).strip()
    if answer.lower() == 'q':
        raise _UserQuit
    return answer


def _ask_yes_no(prompt: str) -> bool:
    while True:
        answer = _ask(f"{prompt} (yes/no): ").lower()
        if answer in ('yes', 'y'):
            return True
        if answer in ('no', 'n'):
            return False
        print("Invalid input. Please enter 'yes' or 'no'.")


def _ask_choice(prompt: str, options: dict) -> str:
    """Show a numbered menu built from {key: description} and return the chosen key."""
    keys = list(options)
    while True:
        print(f"\n{prompt}")
        for i, key in enumerate(keys, 1):
            print(f"  {i}. {options[key]}")
        answer = _ask("Enter the number of your choice (or 'q' to quit): ")
        if answer.isdigit() and 1 <= int(answer) <= len(keys):
            return keys[int(answer) - 1]
        print(f"Invalid input. Please enter a number between 1 and {len(keys)}.")


def _header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ----------------------------------------------------------------------
# Data description and transformation helpers
# ----------------------------------------------------------------------
def _infer_variable_type(column: pd.Series) -> str:
    n_unique = column.nunique()
    if pd.api.types.is_datetime64_any_dtype(column):
        return 'datetime'
    if pd.api.types.is_bool_dtype(column):
        return 'categorical (boolean)'
    if pd.api.types.is_numeric_dtype(column):
        values = column.dropna()
        if n_unique <= 10 and np.all(np.mod(values, 1) == 0):
            return 'continuous (or coded categorical)'
        return 'continuous'
    if n_unique <= 15:
        return 'categorical'
    return 'categorical (many levels) / text'


def _describe_samples(samples: dict) -> None:
    rows = {
        label: {
            'n': len(values),
            'mean': np.mean(values),
            'std': np.std(values, ddof=1) if len(values) > 1 else np.nan,
            'median': np.median(values),
            'min': np.min(values),
            'max': np.max(values),
        }
        for label, values in samples.items()
    }
    print(pd.DataFrame(rows).T.round(4).to_string())


def _transform(values, method: str):
    """Apply a log, square-root or Box-Cox transformation to a Series/DataFrame.

    Values are shifted to be strictly positive (log, Box-Cox) or non-negative (sqrt)
    when necessary. A DataFrame is transformed as one pooled set of values so every
    column stays on the same scale (used for repeated measures).
    """
    arr = values.to_numpy(dtype=float)
    minimum = np.nanmin(arr)
    shift = 0.0
    if method in ('log', 'boxcox') and minimum <= 0:
        shift = 1 - minimum
    elif method == 'sqrt' and minimum < 0:
        shift = -minimum
    arr = arr + shift

    if method == 'log':
        arr = np.log(arr)
        note = "log(x)"
    elif method == 'sqrt':
        arr = np.sqrt(arr)
        note = "sqrt(x)"
    else:
        _, lmbda = stats.boxcox(arr[~np.isnan(arr)].ravel())
        arr = special.boxcox(arr, lmbda)
        note = f"Box-Cox (lambda = {lmbda:.4f})"

    if shift:
        note += f" after shifting values by +{shift:.4g} to make them valid"
    if isinstance(values, pd.DataFrame):
        return pd.DataFrame(arr, index=values.index, columns=values.columns), note
    return pd.Series(arr, index=values.index, name=values.name), note


def _plot_normality(samples: dict, title: str) -> None:
    import matplotlib.pyplot as plt

    samples = dict(list(samples.items())[:10])  # keep the figure readable
    fig, axes = plt.subplots(len(samples), 2, figsize=(10, 3.2 * len(samples)), squeeze=False)
    for row, (label, values) in zip(axes, samples.items()):
        values = np.asarray(values, dtype=float)
        row[0].hist(values, bins='auto', edgecolor='black')
        row[0].set_title(f"Histogram: {label}")
        stats.probplot(values, dist='norm', plot=row[1])
        row[1].set_title(f"Q-Q plot: {label}")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Assumption checks
# ----------------------------------------------------------------------
def _shapiro_check(label: str, values, alpha: float):
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        print(f"  {label}: fewer than 3 observations - Shapiro-Wilk cannot be run.")
        return None
    if np.ptp(values) == 0:
        print(f"  {label}: all values are identical - Shapiro-Wilk cannot be run.")
        return None
    w, p = stats.shapiro(values)
    verdict = "normally distributed" if p > alpha else "NOT normally distributed"
    note = " (n > 5000: p-value may be inaccurate)" if len(values) > 5000 else ""
    print(f"  {label}: W = {w:.4f}, p = {p:.4f} -> {verdict}{note}")
    return {'W': w, 'p_value': p, 'normal': p > alpha}


def _levene_check(samples: list, alpha: float, label: str = "") -> dict:
    stat, p = stats.levene(*samples, center='median')
    verdict = "equal variances" if p > alpha else "UNEQUAL variances"
    prefix = f"  {label}: " if label else "  "
    print(f"{prefix}Levene (Brown-Forsythe) W = {stat:.4f}, p = {p:.4f} -> {verdict}")
    return {'statistic': stat, 'p_value': p, 'equal_variance': p > alpha}


def _mauchly(wide: pd.DataFrame) -> dict:
    """Mauchly's test of sphericity and the Greenhouse-Geisser epsilon."""
    y = wide.to_numpy(dtype=float)
    n, k = y.shape
    p = k - 1
    # orthonormal Helmert contrasts
    contrasts = np.zeros((k, p))
    for j in range(1, k):
        contrasts[:j, j - 1] = 1
        contrasts[j, j - 1] = -j
        contrasts[:, j - 1] /= np.linalg.norm(contrasts[:, j - 1])
    s = np.atleast_2d(np.cov(y @ contrasts, rowvar=False))
    w = np.linalg.det(s) / (np.trace(s) / p) ** p
    f = (2 * p ** 2 + p + 2) / (6 * p * (n - 1))
    chi2 = -(1 - f) * (n - 1) * np.log(w)
    df = p * (p + 1) / 2 - 1
    p_value = stats.chi2.sf(chi2, df)
    epsilon_gg = np.trace(s) ** 2 / (p * np.trace(s @ s))
    return {'W': w, 'chi2': chi2, 'df': df, 'p_value': p_value, 'epsilon_gg': epsilon_gg}


# ----------------------------------------------------------------------
# Tests not available directly in scipy / statsmodels
# ----------------------------------------------------------------------
def _welch_anova(samples: list):
    k = len(samples)
    n = np.array([len(s) for s in samples], dtype=float)
    means = np.array([np.mean(s) for s in samples])
    variances = np.array([np.var(s, ddof=1) for s in samples])
    if np.any(variances == 0):
        raise ValueError("Welch's ANOVA cannot be computed when a group has zero variance.")
    weights = n / variances
    total_weight = weights.sum()
    weighted_mean = (weights * means).sum() / total_weight
    a = (weights * (means - weighted_mean) ** 2).sum() / (k - 1)
    tmp = ((1 - weights / total_weight) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    f_stat = a / b
    df1, df2 = k - 1, (k ** 2 - 1) / (3 * tmp)
    return f_stat, df1, df2, stats.f.sf(f_stat, df1, df2)


def _rm_anova(wide: pd.DataFrame):
    """One-way repeated measures ANOVA on a subjects x conditions table."""
    y = wide.to_numpy(dtype=float)
    n, k = y.shape
    grand_mean = y.mean()
    ss_conditions = n * ((y.mean(axis=0) - grand_mean) ** 2).sum()
    ss_subjects = k * ((y.mean(axis=1) - grand_mean) ** 2).sum()
    ss_total = ((y - grand_mean) ** 2).sum()
    ss_error = ss_total - ss_conditions - ss_subjects
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f_stat = (ss_conditions / df1) / (ss_error / df2)
    partial_eta2 = ss_conditions / (ss_conditions + ss_error)
    return f_stat, df1, df2, stats.f.sf(f_stat, df1, df2), partial_eta2


def _eta_squared(samples: list) -> float:
    all_values = np.concatenate([np.asarray(s, dtype=float) for s in samples])
    grand_mean = all_values.mean()
    ss_between = sum(len(s) * (np.mean(s) - grand_mean) ** 2 for s in samples)
    ss_total = ((all_values - grand_mean) ** 2).sum()
    return ss_between / ss_total


def _cohens_d(a, b) -> float:
    na, nb = len(a), len(b)
    pooled_sd = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / pooled_sd


def _matched_rank_biserial(x, y) -> float:
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    return (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()


# ----------------------------------------------------------------------
# Post-hoc tests
# ----------------------------------------------------------------------
def _tukey(values, labels, alpha: float) -> pd.DataFrame:
    result = pairwise_tukeyhsd(endog=np.asarray(values, dtype=float), groups=np.asarray(labels, dtype=str), alpha=alpha)
    table = result.summary().data
    return pd.DataFrame(table[1:], columns=table[0])


def _games_howell(samples: dict, alpha: float) -> pd.DataFrame:
    k = len(samples)
    rows = []
    for a, b in itertools.combinations(samples, 2):
        xa, xb = np.asarray(samples[a], dtype=float), np.asarray(samples[b], dtype=float)
        na, nb = len(xa), len(xb)
        va, vb = np.var(xa, ddof=1) / na, np.var(xb, ddof=1) / nb
        diff = xa.mean() - xb.mean()
        se = np.sqrt((va + vb) / 2)
        df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
        q = abs(diff) / se
        p = min(stats.studentized_range.sf(q, k, df), 1.0)
        q_crit = stats.studentized_range.ppf(1 - alpha, k, df)
        rows.append({
            'group1': a, 'group2': b, 'mean_diff': diff, 'se': np.sqrt(va + vb), 'df': df,
            'q': q, 'p_adj': p, 'ci_lower': diff - q_crit * se, 'ci_upper': diff + q_crit * se,
            'reject': p < alpha,
        })
    return pd.DataFrame(rows)


def _dunn(samples: dict, method: str, alpha: float) -> pd.DataFrame:
    labels = list(samples)
    all_values = np.concatenate([np.asarray(samples[g], dtype=float) for g in labels])
    ranks = stats.rankdata(all_values)
    n_total = len(all_values)
    _, tie_counts = np.unique(all_values, return_counts=True)
    tie_correction = (tie_counts ** 3 - tie_counts).sum() / (12 * (n_total - 1))

    mean_ranks, sizes, start = {}, {}, 0
    for g in labels:
        size = len(samples[g])
        mean_ranks[g], sizes[g] = ranks[start:start + size].mean(), size
        start += size

    rows = []
    for a, b in itertools.combinations(labels, 2):
        se = np.sqrt((n_total * (n_total + 1) / 12 - tie_correction) * (1 / sizes[a] + 1 / sizes[b]))
        z = (mean_ranks[a] - mean_ranks[b]) / se
        rows.append({'group1': a, 'group2': b, 'mean_rank_diff': mean_ranks[a] - mean_ranks[b],
                     'z': z, 'p_unadj': 2 * stats.norm.sf(abs(z))})
    table = pd.DataFrame(rows)
    table['reject'], table['p_adj'], _, _ = multipletests(table['p_unadj'], alpha=alpha, method=method)
    return table[['group1', 'group2', 'mean_rank_diff', 'z', 'p_unadj', 'p_adj', 'reject']]


def _pairwise_related(wide: pd.DataFrame, test: str, method: str, alpha: float) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(wide.columns, 2):
        if test == 'pairwise_paired_t':
            res = stats.ttest_rel(wide[a], wide[b])
            rows.append({'condition1': a, 'condition2': b, 'mean_diff': (wide[a] - wide[b]).mean(),
                         't': res.statistic, 'p_unadj': res.pvalue})
        else:
            res = stats.wilcoxon(wide[a], wide[b])
            rows.append({'condition1': a, 'condition2': b, 'median_diff': (wide[a] - wide[b]).median(),
                         'W': res.statistic, 'p_unadj': res.pvalue})
    table = pd.DataFrame(rows)
    table['reject'], table['p_adj'], _, _ = multipletests(table['p_unadj'], alpha=alpha, method=method)
    return table


def _format_df(df) -> str:
    values = df if isinstance(df, (tuple, list)) else (df,)
    return ", ".join(str(int(v)) if float(v).is_integer() else f"{v:.2f}" for v in values)


def _print_result(result: dict, alpha: float) -> None:
    _header(f"RESULT: {result['test']}")
    print(f"H0: {result['h0']}")
    print(f"H1: {result['h1']}\n")
    print(f"Test statistic ({result['statistic_name']}) = {result['statistic']:.4f}")
    if result.get('df') is not None:
        print(f"Degrees of freedom = {_format_df(result['df'])}")
    print(f"p-value = {result['p_value']:.4g}")
    if result.get('effect_size'):
        print(f"Effect size ({result['effect_size']['name']}) = {result['effect_size']['value']:.4f}")
    for note in result.get('notes', []):
        print(f"Note: {note}")
    if result['p_value'] < alpha:
        print(f"\nThe p-value is below {alpha}, so we reject the null hypothesis: {result['h1']}")
    else:
        print(f"\nThe p-value is not below {alpha}, so we fail to reject the null hypothesis: {result['h0']}")


# ----------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------
def statistical_test(file_name: str) -> dict:
    """
    Perform a statistical test on the given data in a csv format.

    The function reads the data from csv, displays its metadata and asks a series of
    questions to narrow down the family of tests. It then applies any requested
    transformation, checks the assumptions (normality, equality of variances,
    sphericity, expected frequencies), asks which specific test to run, prints the
    result and offers an appropriate post-hoc / follow-up test.

    Tests covered: Student's t-test, Welch's t-test, Mann-Whitney U, paired t-test,
    Wilcoxon signed-rank, one-way ANOVA, Welch's ANOVA, Kruskal-Wallis, MANOVA,
    repeated measures ANOVA, Friedman, Chi-square test of independence and
    Pearson's chi-square goodness-of-fit. Post-hoc: Tukey HSD, Games-Howell, Dunn.

    This function is not for statistically testing regression analysis.
    Enter 'q' at any prompt to quit.

    Returns:
    dict: The test performed, test statistic, p-value, degrees of freedom, effect size,
          assumption checks and any post-hoc results. Empty if the user quits.
    """

    # ------------------------------------------------------------------
    # 1. Load data from csv file
    # ------------------------------------------------------------------
    try:
        data = pd.read_csv(file_name)
    except FileNotFoundError:
        raise FileNotFoundError(f"The file {file_name} was not found in the directory.")
    except pd.errors.EmptyDataError:
        raise ValueError(f"The file {file_name} is empty.")
    except pd.errors.ParserError:
        raise ValueError(f"The file {file_name} could not be parsed. Please check the format.")

    if data.empty:
        raise ValueError(f"The file {file_name} contains no rows.")

    # make all columns title lower case
    data.columns = data.columns.str.strip().str.lower()

    try:
        # --------------------------------------------------------------
        # 2. Display the metadata of the dataset
        # --------------------------------------------------------------
        _header(f"DATASET OVERVIEW: {Path(file_name).name}")
        print(f"{data.shape[0]} rows x {data.shape[1]} columns\n")
        metadata = pd.DataFrame({
            'dtype': data.dtypes.astype(str),
            'non_missing': data.notna().sum(),
            'missing': data.isna().sum(),
            'unique_values': data.nunique(),
            'suggested_type': [_infer_variable_type(data[c]) for c in data.columns],
        })
        print(metadata.to_string())
        print("\nSummary statistics:")
        print(data.describe(include='all').T.to_string())
        print("\nMissing values are removed only from the columns you select. Enter 'q' at any prompt to quit.")

        # --------------------------------------------------------------
        # 3. Basic questions to narrow down the family of tests
        # --------------------------------------------------------------
        while True:
            alpha_input = _ask("\nSignificance level (alpha) [press Enter for 0.05]: ")
            if alpha_input == '':
                alpha = 0.05
                break
            try:
                alpha = float(alpha_input)
                if 0 < alpha < 1:
                    break
            except ValueError:
                pass
            print("Please enter a number between 0 and 1, e.g. 0.05.")

        goal = _ask_choice("What do you want to test?", {
            'compare': "Compare a continuous (numeric) outcome between groups or conditions",
            'association': "Test for an association between two categorical variables",
            'goodness_of_fit': "Test whether one categorical variable follows an expected distribution",
        })

        design, n_outcomes, layout = None, 'one', 'long'
        if goal == 'compare':
            design = _ask_choice("How were the groups/conditions measured?", {
                'independent': "Independent groups - each subject appears in only one group",
                'related': "Related / paired - the same subjects are measured in every condition (e.g. before/after)",
            })
            if design == 'independent':
                n_outcomes = _ask_choice("How many outcome (target) variables do you want to compare?", {
                    'one': "One outcome variable",
                    'multiple': "Two or more outcome variables tested together (MANOVA)",
                })
            else:
                layout = _ask_choice("How is the paired / repeated data laid out?", {
                    'long': "Long format - a subject ID column, a condition column and a value column",
                    'wide': "Wide format - one row per subject and one numeric column per condition",
                })

        # --------------------------------------------------------------
        # 4. Select the columns
        # --------------------------------------------------------------
        target_type = 'continuous' if goal == 'compare' else 'categorical'
        target_columns, target_column = [], None
        independent_column = subject_column = None
        condition_columns = []

        if not (goal == 'compare' and layout == 'wide'):
            multiple = n_outcomes == 'multiple'
            while True:
                if multiple:
                    prompt = ("\nPlease enter the names of the outcome (target) columns separated by commas, "
                              f"from the following: {', '.join(data.columns)}: ")
                else:
                    prompt = f"\nPlease enter the name of the target variable column from the following: {', '.join(data.columns)}: "
                chosen = [c.strip().lower() for c in _ask(prompt).split(',') if c.strip()]

                # Validate the target column(s)
                invalid = [c for c in chosen if c not in data.columns]
                if not chosen or invalid:
                    print(f"Invalid target column(s): {', '.join(invalid) or '(none entered)'}. "
                          f"Please choose from: {', '.join(data.columns)}")
                    continue
                if len(set(chosen)) != len(chosen):
                    print("Each column can only be entered once.")
                    continue
                if multiple and len(chosen) < 2:
                    print("MANOVA needs at least two outcome columns.")
                    continue
                if not multiple and len(chosen) != 1:
                    print("Please enter exactly one column.")
                    continue

                # Test whether the target variable is continuous or categorical
                valid = True
                for target_column in chosen:
                    column = data[target_column]
                    is_numeric = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
                    n_unique = column.nunique()
                    if pd.api.types.is_datetime64_any_dtype(column):
                        print(f"The target variable '{target_column}' is a datetime. This is not a valid target "
                              "variable for statistical testing. Please choose a different column.")
                        valid = False
                    elif target_type == 'continuous':
                        if not is_numeric:
                            print(f"The target variable '{target_column}' is categorical, but comparing groups requires "
                                  "a continuous (numeric) target. Please choose a different column.")
                            valid = False
                        else:
                            print(f"The target variable '{target_column}' is identified as continuous "
                                  f"(min = {column.min()}, max = {column.max()}, {n_unique} unique values).")
                    else:
                        if n_unique > 15:
                            print(f"The target variable '{target_column}' has {n_unique} unique values. This is too many "
                                  "categories for a chi-square test. Please choose a different column.")
                            valid = False
                        elif is_numeric and not _ask_yes_no(
                                f"'{target_column}' is numeric with {n_unique} unique values. Is it a coded categorical "
                                "variable that should be treated as categorical?"):
                            print("Please choose a categorical column.")
                            valid = False
                        else:
                            print(f"Unique values in '{target_column}': "
                                  f"{', '.join(map(str, column.dropna().unique()))}")
                    if not valid:
                        break
                if not valid:
                    continue

                if _ask_yes_no(f"Is this correct? Confirm '{', '.join(chosen)}' as the {target_type} target"):
                    target_columns = chosen
                    target_column = chosen[0]
                    print(f"The target variable(s) '{', '.join(chosen)}' confirmed as {target_type}.")
                    break
                print("Please choose a different target variable column.")

        # after selecting the target column we can remove it from the list of independent columns
        if goal == 'association' or (goal == 'compare' and layout == 'long'):
            independent_columns = [col for col in data.columns if col not in target_columns]
            label = "group / condition" if goal == 'compare' else "second categorical"
            while True:
                # ask the user which column the independent variable is in
                independent_column = _ask(f"\nPlease enter the name of the {label} (independent variable) column "
                                          f"from the following: {', '.join(independent_columns)}: ").lower()

                # Validate the independent column
                if independent_column not in independent_columns:
                    print(f"Invalid independent column. Please choose from: {', '.join(independent_columns)}")
                    continue

                column = data[independent_column]
                category_unique_values = column.dropna().unique()
                if pd.api.types.is_datetime64_any_dtype(column):
                    print("The independent variable must be categorical. Please choose a different column.")
                    continue
                if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
                    print("The independent variable must be categorical. If you want to use a numerical "
                          "independent variable, please consider using regression analysis instead.")
                    print(f"The column '{independent_column}' has {len(category_unique_values)} unique values: "
                          f"{category_unique_values[:20]}")
                    if not _ask_yes_no("Is the independent column meant to be categorical (e.g. coded groups) "
                                       "and do you want to force it to be treated as categorical?"):
                        print("Please choose a different independent variable column.")
                        continue
                else:
                    print(f"The unique values in the independent variable column '{independent_column}' are: "
                          f"{', '.join(map(str, category_unique_values))}")
                    if not _ask_yes_no("Do you want to continue with this independent variable?"):
                        print("Please choose a different independent variable column.")
                        continue

                if len(category_unique_values) < 2:
                    print("The independent variable needs at least two groups. Please choose a different column.")
                    continue
                if len(category_unique_values) > 15:
                    print(f"Warning: '{independent_column}' has {len(category_unique_values)} groups - "
                          "results and post-hoc tests will be hard to interpret.")
                break

        if goal == 'compare' and design == 'related' and layout == 'long':
            subject_columns = [col for col in data.columns if col not in target_columns + [independent_column]]
            while True:
                subject_column = _ask("\nPlease enter the name of the subject ID column (identifies which rows belong "
                                      f"to the same subject) from the following: {', '.join(subject_columns)}: ").lower()
                if subject_column not in subject_columns:
                    print(f"Invalid subject column. Please choose from: {', '.join(subject_columns)}")
                    continue
                print(f"'{subject_column}' has {data[subject_column].nunique()} unique subjects.")
                if _ask_yes_no("Is this correct?"):
                    break

        if goal == 'compare' and layout == 'wide':
            numeric_columns = [c for c in data.columns
                               if pd.api.types.is_numeric_dtype(data[c]) and not pd.api.types.is_bool_dtype(data[c])]
            while True:
                chosen = [c.strip().lower() for c in _ask(
                    "\nPlease enter the condition columns (one per condition, in order) separated by commas, "
                    f"from the following numeric columns: {', '.join(numeric_columns)}: ").split(',') if c.strip()]
                invalid = [c for c in chosen if c not in numeric_columns]
                if invalid or len(set(chosen)) < 2 or len(set(chosen)) != len(chosen):
                    print("Please enter at least two different numeric columns from the list.")
                    continue
                if _ask_yes_no(f"Is this correct? Conditions: {', '.join(chosen)}"):
                    condition_columns = chosen
                    target_column = 'value'
                    break

        # --------------------------------------------------------------
        # 5. Prepare the analysis data (missing values removed only from selected columns)
        # --------------------------------------------------------------
        analysis_data = wide = table = observed = None
        groups = []
        if goal == 'compare' and design == 'independent':
            analysis_data = data[target_columns + [independent_column]].dropna().copy()
            analysis_data[independent_column] = analysis_data[independent_column].astype(str)
            min_size = max(2, len(target_columns) + 1) if n_outcomes == 'multiple' else 2
            group_sizes = analysis_data[independent_column].value_counts()
            too_small = group_sizes[group_sizes < min_size].index.tolist()
            if too_small:
                print(f"Warning: dropping group(s) with fewer than {min_size} observations: {', '.join(too_small)}")
                analysis_data = analysis_data[~analysis_data[independent_column].isin(too_small)]
            groups = sorted(analysis_data[independent_column].unique())
            if len(groups) < 2:
                print("Fewer than two usable groups remain, so no comparison can be made.")
                return {}
        elif goal == 'compare':
            if layout == 'long':
                long_data = data[[subject_column, independent_column, target_column]].dropna().copy()
                long_data[independent_column] = long_data[independent_column].astype(str)
                if long_data.duplicated([subject_column, independent_column]).any():
                    print("Warning: some subjects have several rows for the same condition - these are averaged.")
                wide = long_data.pivot_table(index=subject_column, columns=independent_column,
                                             values=target_column, aggfunc='mean')
            else:
                wide = data[condition_columns].copy()
            n_subjects = len(wide)
            wide = wide.dropna()
            if len(wide) < n_subjects:
                print(f"Warning: {n_subjects - len(wide)} subject(s) without a value for every condition were removed.")
            groups = list(wide.columns)
            if len(wide) < 3 or len(groups) < 2:
                print("At least 3 complete subjects and 2 conditions are needed for a related-samples test.")
                return {}
        elif goal == 'association':
            analysis_data = data[[target_column, independent_column]].dropna().astype(str)
            table = pd.crosstab(analysis_data[independent_column], analysis_data[target_column])
            if min(table.shape) < 2:
                print("Both variables need at least two categories for a chi-square test of independence.")
                return {}
        else:
            observed = data[target_column].dropna().astype(str).value_counts().sort_index()
            if len(observed) < 2:
                print("The variable needs at least two categories for a goodness-of-fit test.")
                return {}

        n_groups = len(groups)

        # --------------------------------------------------------------
        # 6. Optional transformation of the target variable
        # --------------------------------------------------------------
        transformation = 'none'
        if goal == 'compare':
            print("\nSkewness of the target variable(s) (|skew| > 1 indicates strong skew):")
            if design == 'independent':
                for col in target_columns:
                    print(f"  {col}: {stats.skew(analysis_data[col]):.4f}")
            else:
                print(f"  all conditions pooled: {stats.skew(wide.to_numpy().ravel()):.4f}")
            transformation = _ask_choice("Do you want to transform the target variable before testing?", {
                'none': "No transformation",
                'log': "Log transformation (strong right skew, positive values)",
                'sqrt': "Square-root transformation (moderate right skew, e.g. counts)",
                'boxcox': "Box-Cox transformation (estimates the best power transformation)",
            })
            if transformation != 'none':
                if design == 'independent':
                    for col in target_columns:
                        analysis_data[col], note = _transform(analysis_data[col], transformation)
                        print(f"'{col}' transformed with {note}.")
                else:
                    wide, note = _transform(wide, transformation)
                    print(f"Values transformed with {note}.")

        # --------------------------------------------------------------
        # 7. Assumption checks
        # --------------------------------------------------------------
        _header("ASSUMPTION CHECKS")
        assumptions = {}
        all_normal, equal_var, sphericity = True, True, True
        group_data, plot_data, expected_counts, mauchly = {}, {}, None, None

        if goal == 'compare' and design == 'independent':
            for col in target_columns:
                col_groups = {g: analysis_data.loc[analysis_data[independent_column] == g, col] for g in groups}
                print(f"\nDescriptive statistics of '{col}' by '{independent_column}':")
                _describe_samples(col_groups)

                print(f"\nShapiro-Wilk normality test of '{col}' in each group "
                      "(H0: the data is normally distributed. H1: the data is not normally distributed):")
                normality = {g: _shapiro_check(g, v, alpha) for g, v in col_groups.items()}
                print("\nLevene's test for equality of variances "
                      "(H0: the group variances are equal. H1: at least one variance differs):")
                levene = _levene_check(list(col_groups.values()), alpha, col)

                all_normal &= all(r['normal'] for r in normality.values() if r)
                equal_var &= levene['equal_variance']
                assumptions[col] = {'normality': normality, 'levene': levene}
                plot_data.update({f"{col} | {g}" if n_outcomes == 'multiple' else g: v for g, v in col_groups.items()})
                if col == target_column:
                    group_data = col_groups

            min_n = analysis_data[independent_column].value_counts().min()
            if n_outcomes == 'multiple':
                print(f"\nSmallest group size = {min_n} (must exceed the number of outcomes, {len(target_columns)}). "
                      "Univariate normality and equal variances are used as a proxy for multivariate normality "
                      "and homogeneity of covariance matrices.")
            if not all_normal and min_n >= 30:
                print("\nNote: every group has n >= 30, so parametric tests are fairly robust to non-normality "
                      "(central limit theorem). Shapiro-Wilk is very sensitive with large samples - check the Q-Q plots.")

        elif goal == 'compare':
            print(f"\nDescriptive statistics by condition ({len(wide)} subjects):")
            _describe_samples({c: wide[c] for c in groups})
            if n_groups == 2:
                differences = wide[groups[0]] - wide[groups[1]]
                print(f"\nShapiro-Wilk normality test of the paired differences ('{groups[0]}' - '{groups[1]}') "
                      "(H0: the differences are normally distributed. H1: they are not):")
                normality = {'differences': _shapiro_check('differences', differences, alpha)}
                plot_data = {'paired differences': differences}
            else:
                print("\nShapiro-Wilk normality test of each condition "
                      "(H0: the data is normally distributed. H1: the data is not normally distributed):")
                normality = {c: _shapiro_check(c, wide[c], alpha) for c in groups}
                plot_data = {c: wide[c] for c in groups}
            all_normal = all(r['normal'] for r in normality.values() if r)
            assumptions['normality'] = normality

            if n_groups >= 3:
                mauchly = _mauchly(wide)
                sphericity = mauchly['p_value'] > alpha
                print("\nMauchly's test of sphericity (H0: the variances of the differences between all pairs of "
                      "conditions are equal. H1: sphericity is violated):")
                print(f"  W = {mauchly['W']:.4f}, chi2({_format_df(mauchly['df'])}) = {mauchly['chi2']:.4f}, "
                      f"p = {mauchly['p_value']:.4f} -> {'sphericity holds' if sphericity else 'sphericity VIOLATED'}")
                print(f"  Greenhouse-Geisser epsilon = {mauchly['epsilon_gg']:.4f}")
                assumptions['sphericity'] = mauchly

        elif goal == 'association':
            print(f"\nContingency table ('{independent_column}' x '{target_column}'):")
            print(table.to_string())
            expected_counts = stats.contingency.expected_freq(table.to_numpy())
            share_low = (expected_counts < 5).mean()
            print(f"\nExpected frequencies:\n{pd.DataFrame(expected_counts, index=table.index, columns=table.columns).round(2).to_string()}")
            print(f"\nCells with expected count < 5: {share_low:.0%} (should be <= 20%); "
                  f"minimum expected count = {expected_counts.min():.2f} (should be >= 1).")
            if share_low > 0.2 or expected_counts.min() < 1:
                print("Warning: the expected-frequency assumption is violated, so the chi-square p-value may be "
                      "unreliable. Consider merging sparse categories (or Fisher's exact test for a 2x2 table).")
            assumptions['expected_frequencies'] = {'share_below_5': share_low, 'minimum': expected_counts.min()}

        else:
            print(f"\nObserved counts of '{target_column}':\n{observed.to_string()}")
            expected_type = _ask_choice("What is the expected distribution?", {
                'equal': "Equal proportions in every category",
                'custom': "Custom proportions that I will enter",
            })
            if expected_type == 'equal':
                proportions = np.full(len(observed), 1 / len(observed))
            else:
                while True:
                    raw = _ask(f"Enter the expected proportions for {', '.join(observed.index)} (in this order, "
                               "comma separated, e.g. 0.5, 0.3, 0.2): ")
                    try:
                        proportions = np.array([float(x) for x in raw.split(',')])
                    except ValueError:
                        print("Please enter numbers only.")
                        continue
                    if len(proportions) != len(observed) or np.any(proportions <= 0):
                        print(f"Please enter {len(observed)} positive numbers.")
                        continue
                    proportions = proportions / proportions.sum()
                    break
            expected_counts = proportions * observed.sum()
            print(f"\nExpected counts:\n{pd.Series(expected_counts, index=observed.index).round(2).to_string()}")
            if np.any(expected_counts < 5):
                print("Warning: some expected counts are below 5, so the chi-square p-value may be unreliable.")
            assumptions['expected_frequencies'] = {'minimum': expected_counts.min()}

        if plot_data and _ask_yes_no("\nDo you want to see histograms and Q-Q plots to visually assess normality?"):
            _plot_normality(plot_data, f"Normality check: {target_column}")

        # --------------------------------------------------------------
        # 8. Ask for the specific test (with a recommendation)
        # --------------------------------------------------------------
        if goal == 'compare' and design == 'independent' and n_outcomes == 'one':
            if n_groups == 2:
                options = {
                    'student_t': "Student's t-test (normal data, equal variances)",
                    'welch_t': "Welch's t-test (normal data, unequal variances)",
                    'mann_whitney': "Mann-Whitney U test (non-parametric, no normality assumption)",
                }
                recommended = 'mann_whitney' if not all_normal else 'student_t' if equal_var else 'welch_t'
            else:
                options = {
                    'one_way_anova': "One-way ANOVA (normal data, equal variances)",
                    'welch_anova': "Welch's ANOVA (normal data, unequal variances)",
                    'kruskal': "Kruskal-Wallis H test (non-parametric, no normality assumption)",
                }
                recommended = 'kruskal' if not all_normal else 'one_way_anova' if equal_var else 'welch_anova'
        elif goal == 'compare' and design == 'independent':
            options = {'manova': "One-way MANOVA (multiple continuous outcomes across independent groups)"}
            recommended = 'manova'
            if not (all_normal and equal_var):
                print("\nWarning: MANOVA assumptions look questionable. Pillai's trace (reported first) is the most "
                      "robust statistic; consider a transformation or separate Kruskal-Wallis tests per outcome.")
        elif goal == 'compare':
            if n_groups == 2:
                options = {
                    'paired_t': "Paired t-test (normally distributed differences)",
                    'wilcoxon': "Wilcoxon signed-rank test (non-parametric, no normality assumption)",
                }
                recommended = 'paired_t' if all_normal else 'wilcoxon'
            else:
                options = {
                    'rm_anova': "Repeated measures ANOVA (normal data; Greenhouse-Geisser correction if sphericity fails)",
                    'friedman': "Friedman test (non-parametric, no normality assumption)",
                }
                recommended = 'rm_anova' if all_normal else 'friedman'
        elif goal == 'association':
            options = {'chi2_independence': "Chi-square test of independence"}
            recommended = 'chi2_independence'
        else:
            options = {'chi2_gof': "Pearson's chi-square goodness-of-fit test"}
            recommended = 'chi2_gof'

        reason = ("normality is rejected" if not all_normal else
                  "the data look normal" + ("" if equal_var else " but the variances differ"))
        if goal == 'compare':
            print(f"\nBased on the assumption checks ({reason}), the recommended test is: {options[recommended]}")
        options = {k: v + ("  <-- recommended" if k == recommended else "") for k, v in options.items()}
        test = _ask_choice("Which test do you want to perform?", options)

        # --------------------------------------------------------------
        # 9. Perform the test and print the result
        # --------------------------------------------------------------
        alternative = 'two-sided'
        if test in ('student_t', 'welch_t', 'mann_whitney', 'paired_t', 'wilcoxon'):
            a, b = groups[0], groups[1]
            alternative = _ask_choice("Which alternative hypothesis?", {
                'two-sided': f"Two-sided: '{a}' and '{b}' differ",
                'greater': f"One-sided: '{a}' is greater than '{b}'",
                'less': f"One-sided: '{a}' is less than '{b}'",
            })
        direction = {'two-sided': 'differs from', 'greater': 'is greater than', 'less': 'is less than'}[alternative]

        samples = list(group_data.values())
        n_total = sum(len(s) for s in samples)
        result = {}

        if test in ('student_t', 'welch_t'):
            x, y = group_data[a], group_data[b]
            res = stats.ttest_ind(x, y, equal_var=(test == 'student_t'), alternative=alternative)
            result = {
                'test': "Student's t-test" if test == 'student_t' else "Welch's t-test",
                'statistic_name': 't', 'statistic': res.statistic, 'p_value': res.pvalue, 'df': res.df,
                'effect_size': {'name': "Cohen's d", 'value': _cohens_d(x, y)},
                'h0': f"The mean {target_column} in '{a}' equals the mean in '{b}'.",
                'h1': f"The mean {target_column} in '{a}' {direction} the mean in '{b}'.",
            }
        elif test == 'mann_whitney':
            x, y = group_data[a], group_data[b]
            res = stats.mannwhitneyu(x, y, alternative=alternative)
            result = {
                'test': "Mann-Whitney U test",
                'statistic_name': 'U', 'statistic': res.statistic, 'p_value': res.pvalue, 'df': None,
                'effect_size': {'name': 'rank-biserial correlation', 'value': 2 * res.statistic / (len(x) * len(y)) - 1},
                'h0': f"The distribution of {target_column} is the same in '{a}' and '{b}'.",
                'h1': f"The distribution of {target_column} in '{a}' {direction} that in '{b}'.",
            }
        elif test == 'one_way_anova':
            res = stats.f_oneway(*samples)
            result = {
                'test': "One-way ANOVA",
                'statistic_name': 'F', 'statistic': res.statistic, 'p_value': res.pvalue,
                'df': (n_groups - 1, n_total - n_groups),
                'effect_size': {'name': 'eta squared', 'value': _eta_squared(samples)},
                'h0': f"The mean {target_column} is equal in all groups of '{independent_column}'.",
                'h1': f"At least one group of '{independent_column}' has a different mean {target_column}.",
            }
        elif test == 'welch_anova':
            f_stat, df1, df2, p_value = _welch_anova(samples)
            result = {
                'test': "Welch's ANOVA",
                'statistic_name': 'F', 'statistic': f_stat, 'p_value': p_value, 'df': (df1, df2),
                'effect_size': {'name': 'eta squared', 'value': _eta_squared(samples)},
                'h0': f"The mean {target_column} is equal in all groups of '{independent_column}'.",
                'h1': f"At least one group of '{independent_column}' has a different mean {target_column}.",
            }
        elif test == 'kruskal':
            res = stats.kruskal(*samples)
            result = {
                'test': "Kruskal-Wallis H test",
                'statistic_name': 'H', 'statistic': res.statistic, 'p_value': res.pvalue, 'df': n_groups - 1,
                'effect_size': {'name': 'epsilon squared', 'value': res.statistic / (n_total - 1)},
                'h0': f"The distribution of {target_column} is the same in all groups of '{independent_column}'.",
                'h1': f"At least one group of '{independent_column}' has a different distribution of {target_column}.",
            }
        elif test == 'manova':
            safe_names = {col: f"dv{i}" for i, col in enumerate(target_columns)}
            safe_data = analysis_data.rename(columns={**safe_names, independent_column: 'group'})
            formula = " + ".join(safe_names.values()) + " ~ C(group)"
            stat_table = MANOVA.from_formula(formula, data=safe_data).mv_test().results['C(group)']['stat'].astype(float)
            print("\nMANOVA multivariate test statistics:")
            print(stat_table.round(4).to_string())
            pillai = stat_table.loc["Pillai's trace"]
            result = {
                'test': "One-way MANOVA (Pillai's trace)",
                'statistic_name': f"approx. F; Pillai's trace = {pillai['Value']:.4f}",
                'statistic': pillai['F Value'], 'p_value': pillai['Pr > F'],
                'df': (pillai['Num DF'], pillai['Den DF']),
                'effect_size': {'name': 'partial eta squared (Pillai V / s)',
                                'value': pillai['Value'] / min(n_groups - 1, len(target_columns))},
                'h0': f"The mean vector of ({', '.join(target_columns)}) is equal in all groups of '{independent_column}'.",
                'h1': f"At least one group of '{independent_column}' has a different mean vector.",
                'all_statistics': stat_table,
            }
        elif test in ('paired_t', 'wilcoxon'):
            x, y = wide[a], wide[b]
            if test == 'paired_t':
                res = stats.ttest_rel(x, y, alternative=alternative)
                differences = x - y
                result = {
                    'test': "Paired t-test",
                    'statistic_name': 't', 'statistic': res.statistic, 'p_value': res.pvalue, 'df': res.df,
                    'effect_size': {'name': "Cohen's dz", 'value': differences.mean() / differences.std(ddof=1)},
                    'h0': f"The mean difference in {target_column} between '{a}' and '{b}' is zero.",
                    'h1': f"The mean {target_column} in '{a}' {direction} the mean in '{b}'.",
                }
            else:
                res = stats.wilcoxon(x, y, alternative=alternative)
                result = {
                    'test': "Wilcoxon signed-rank test",
                    'statistic_name': 'W', 'statistic': res.statistic, 'p_value': res.pvalue, 'df': None,
                    'effect_size': {'name': 'matched-pairs rank-biserial correlation', 'value': _matched_rank_biserial(x, y)},
                    'h0': f"The differences in {target_column} between '{a}' and '{b}' are symmetric around zero.",
                    'h1': f"{target_column} in '{a}' {direction} that in '{b}'.",
                }
        elif test == 'rm_anova':
            f_stat, df1, df2, p_value, partial_eta2 = _rm_anova(wide)
            notes = []
            if mauchly is not None and not sphericity:
                eps = mauchly['epsilon_gg']
                notes.append(f"Sphericity violated - Greenhouse-Geisser correction applied (epsilon = {eps:.4f}); "
                             f"uncorrected p = {p_value:.4g}.")
                df1, df2 = df1 * eps, df2 * eps
                p_value = stats.f.sf(f_stat, df1, df2)
            result = {
                'test': "Repeated measures ANOVA",
                'statistic_name': 'F', 'statistic': f_stat, 'p_value': p_value, 'df': (df1, df2),
                'effect_size': {'name': 'partial eta squared', 'value': partial_eta2},
                'h0': f"The mean {target_column} is equal across all conditions.",
                'h1': f"At least one condition has a different mean {target_column}.",
                'notes': notes,
            }
        elif test == 'friedman':
            res = stats.friedmanchisquare(*[wide[c] for c in groups])
            result = {
                'test': "Friedman test",
                'statistic_name': 'chi-square', 'statistic': res.statistic, 'p_value': res.pvalue, 'df': n_groups - 1,
                'effect_size': {'name': "Kendall's W", 'value': res.statistic / (len(wide) * (n_groups - 1))},
                'h0': f"The distribution of {target_column} is the same across all conditions.",
                'h1': f"At least one condition has a different distribution of {target_column}.",
            }
        elif test == 'chi2_independence':
            res = stats.chi2_contingency(table)
            notes = ["Yates' continuity correction applied (2x2 table)."] if table.shape == (2, 2) else []
            result = {
                'test': "Chi-square test of independence",
                'statistic_name': 'chi-square', 'statistic': res.statistic, 'p_value': res.pvalue, 'df': res.dof,
                'effect_size': {'name': "Cramer's V", 'value': stats.contingency.association(table.to_numpy(), method='cramer')},
                'h0': f"'{independent_column}' and '{target_column}' are independent.",
                'h1': f"'{independent_column}' and '{target_column}' are associated.",
                'notes': notes,
            }
        elif test == 'chi2_gof':
            res = stats.chisquare(observed.to_numpy(), f_exp=expected_counts)
            result = {
                'test': "Pearson's chi-square goodness-of-fit test",
                'statistic_name': 'chi-square', 'statistic': res.statistic, 'p_value': res.pvalue, 'df': len(observed) - 1,
                'effect_size': {'name': "Cohen's w", 'value': np.sqrt(res.statistic / observed.sum())},
                'h0': f"'{target_column}' follows the expected distribution.",
                'h1': f"'{target_column}' does not follow the expected distribution.",
            }

        _print_result(result, alpha)
        significant = result['p_value'] < alpha
        result.update({'significant': significant, 'alpha': alpha, 'alternative': alternative,
                       'transformation': transformation, 'assumptions': assumptions, 'post_hoc': {}})

        # --------------------------------------------------------------
        # 10. Offer a post-hoc / further validation test
        # --------------------------------------------------------------
        post_hoc_menu = {
            'one_way_anova': {'tukey': "Tukey HSD (assumes equal variances)  <-- recommended",
                              'games_howell': "Games-Howell (does not assume equal variances)"},
            'welch_anova': {'games_howell': "Games-Howell (does not assume equal variances)  <-- recommended",
                            'tukey': "Tukey HSD (assumes equal variances)"},
            'kruskal': {'dunn': "Dunn's test  <-- recommended"},
            'manova': {'univariate': "Follow-up one-way ANOVA per outcome (Bonferroni) with Tukey HSD"},
            'rm_anova': {'pairwise_paired_t': "Pairwise paired t-tests (multiplicity corrected)"},
            'friedman': {'pairwise_wilcoxon': "Pairwise Wilcoxon signed-rank tests (multiplicity corrected)"},
            'chi2_independence': {'residuals': "Adjusted standardised residuals (which cells drive the association)"},
            'chi2_gof': {'residuals': "Standardised residuals (which categories deviate from expected)"},
        }.get(test, {})

        if not post_hoc_menu:
            print("\nNo post-hoc test is needed: with two groups/conditions the test above already tells you "
                  "which groups differ.")
        else:
            if not significant:
                print("\nThe result is not significant, so a post-hoc test is usually not warranted.")
            prompt = "\nDo you want to perform a post-hoc / further validation test?"
            while post_hoc_menu and _ask_yes_no(prompt):
                choice = _ask_choice("Which post-hoc test?", post_hoc_menu)
                post_hoc_menu.pop(choice)
                prompt = "\nDo you want to perform another post-hoc test?"

                if choice in ('dunn', 'pairwise_paired_t', 'pairwise_wilcoxon'):
                    correction = _ask_choice("Which multiple-comparison correction?", {
                        'holm': "Holm (recommended - controls family-wise error, less conservative)",
                        'bonferroni': "Bonferroni (most conservative)",
                        'fdr_bh': "Benjamini-Hochberg (controls the false discovery rate)",
                    })

                if choice == 'tukey':
                    _header("POST-HOC: Tukey HSD")
                    post_hoc = _tukey(analysis_data[target_column], analysis_data[independent_column], alpha)
                elif choice == 'games_howell':
                    _header("POST-HOC: Games-Howell")
                    post_hoc = _games_howell(group_data, alpha)
                elif choice == 'dunn':
                    _header(f"POST-HOC: Dunn's test ({correction} correction)")
                    post_hoc = _dunn(group_data, correction, alpha)
                elif choice in ('pairwise_paired_t', 'pairwise_wilcoxon'):
                    name = "Pairwise paired t-tests" if choice == 'pairwise_paired_t' else "Pairwise Wilcoxon signed-rank tests"
                    _header(f"POST-HOC: {name} ({correction} correction)")
                    post_hoc = _pairwise_related(wide, choice, correction, alpha)
                elif choice == 'univariate':
                    adjusted_alpha = alpha / len(target_columns)
                    _header(f"POST-HOC: univariate ANOVAs (Bonferroni alpha = {adjusted_alpha:.4f})")
                    post_hoc = {}
                    for col in target_columns:
                        col_samples = [analysis_data.loc[analysis_data[independent_column] == g, col] for g in groups]
                        res = stats.f_oneway(*col_samples)
                        print(f"\n'{col}': F({n_groups - 1}, {n_total - n_groups}) = {res.statistic:.4f}, p = {res.pvalue:.4g}")
                        post_hoc[col] = {'F': res.statistic, 'p_value': res.pvalue}
                        if res.pvalue < adjusted_alpha:
                            tukey = _tukey(analysis_data[col], analysis_data[independent_column], alpha)
                            print(tukey.to_string(index=False))
                            post_hoc[col]['tukey'] = tukey
                        else:
                            print("  Not significant at the adjusted alpha - no Tukey HSD needed.")
                elif choice == 'residuals' and test == 'chi2_independence':
                    _header("POST-HOC: adjusted standardised residuals")
                    n = table.to_numpy().sum()
                    row_share = table.sum(axis=1).to_numpy() / n
                    col_share = table.sum(axis=0).to_numpy() / n
                    residuals = (table - expected_counts) / np.sqrt(expected_counts * np.outer(1 - row_share, 1 - col_share))
                    post_hoc = residuals
                    print("|residual| > 1.96 means the cell differs from independence at the 5% level "
                          "(positive = more observations than expected).")
                else:
                    _header("POST-HOC: standardised residuals")
                    post_hoc = pd.DataFrame({
                        'observed': observed, 'expected': expected_counts,
                        'residual': (observed - expected_counts) / np.sqrt(expected_counts),
                    })
                    print("|residual| > 1.96 means the category deviates from the expected count at the 5% level.")

                if isinstance(post_hoc, pd.DataFrame):
                    print(post_hoc.round(4).to_string(index=choice not in ('tukey', 'games_howell', 'dunn',
                                                                            'pairwise_paired_t', 'pairwise_wilcoxon')))
                result['post_hoc'][choice] = post_hoc

        print("\nAnalysis complete.")
        return result

    except _UserQuit:
        print("Exiting the program.")
        return {}


if __name__ == '__main__':
    import sys

    csv_path = sys.argv[1] if len(sys.argv) > 1 else input("Enter the path to the csv file: ").strip()
    statistical_test(csv_path)
