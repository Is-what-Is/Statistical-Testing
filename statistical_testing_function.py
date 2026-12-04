import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import matplotlib.pyplot as plt

'''This is for one-factor statistical testing. It is not for regression analysis.

    The function reads the data from csv, but assumes the data is already cleaned and transformed,
    and ask a series of questions the user answers to perform the appropriate statistical test.
'''

def statistical_test(file_name: str, significance_level: float = 0.05) -> dict:

    # Load data from csv file
    try:
        data = pd.read_csv(file_name)
    except FileNotFoundError:
        raise FileNotFoundError(f"The file {file_name} was not found in the directory.")
    except pd.errors.EmptyDataError:
        raise ValueError(f"The file {file_name} is empty.")
    except pd.errors.ParserError:
        raise ValueError(f"The file {file_name} could not be parsed. Please check the format.")

    # drop any rows with missing values
    data.dropna(inplace=True)

    # Check if the data is empty after dropping missing values
    if data.empty:
        raise ValueError("The data is empty after dropping missing values.")

    # make all columns title lower case
    data.columns = data.columns.str.strip().str.lower()

    # summarise the dataset
    data.describe(include='all')



    while True:    
            target_column = input(f"Please enter the name of the target variable column from the following (or enter 'q' to quit): {', '.join(data.columns)}: ").strip().lower()

            if target_column == 'q':
                print("Exiting the program.")
                break

            # Validate the target column
            if target_column not in data.columns:
                print(f"Invalid target column. Please choose from: {', '.join(data.columns)}")
                continue

            # Test whether the target variable is continuous or categorical
            if pd.api.types.is_numeric_dtype(data[target_column]):
                target_type = 'continuous'
                print(f"The target variable '{target_column}' is identified as {target_type}.")
                confirm = input("Is this correct? 'yes' to confirm target column / 'no' to re-enter): ").strip().lower()
                if confirm == 'no':
                    print("Please choose a different target variable column.")
                    continue
                elif confirm == 'yes':
                    print(f"The target variable '{target_column}' is confirmed as {target_type}.")
                    break
                else:
                    print("Invalid input. Please enter 'yes' or 'no'.")
                    continue
            elif pd.api.types.is_datetime64_any_dtype(data[target_column]):
                target_type = 'continuous - datetime'
                print(f"The target variable '{target_column}' is identified as {target_type}. This is not a valid target variable for statistical testing. Please choose a different column.")
                continue
            elif (pd.api.types.is_bool_dtype(data[target_column])
                or isinstance(data[target_column].dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(data[target_column])
                or pd.api.types.is_string_dtype(data[target_column])):
                target_type = 'categorical'
                print(f"The target variable '{target_column}' is identified as {target_type}.")
                target_unique_values = data[target_column].unique()
                count_unique_values = len(target_unique_values)
                if count_unique_values > 15:
                    print(f"The target variable '{target_column}' is identified as {target_type} with {count_unique_values} unique values. This may not be suitable for statistical testing. Please choose a different column.")
                    continue
                else:
                    print(f"Unique values in '{target_column}': {', '.join(target_unique_values)}")
                    confirm = input("Is this correct? 'yes' to confirm target column / 'no' to re-enter): ").strip().lower()
                    if confirm == 'no':
                        print("Please choose a different target variable column.")
                        continue
                    elif confirm == 'yes':
                        print(f"The target variable '{target_column}' is confirmed as {target_type}.")
                        break
            else:
                target_type = 'unknown'
                print(f"The target variable '{target_column}' is identified as {target_type}. Please choose a different column.")
                continue

            break
    

    # after selecting the target column we can remove it from the list of independent columns
    independent_columns = [col for col in data.columns if col != target_column]

    # ask whether this is a paired test or not
    while True:
        print("A paired test is used when the observations are related or matched in some way, such as before-and-after measurements on the same subjects, or measurements on matched pairs of subjects.")
        print("An unpaired test is used when the observations are independent of each other")
        print("Please note that this program assumes that the data is already structured for a paired test, with each pair of observations in the same row and the target variable is the effect variable to be tested. Please ensure your data is structured correctly.")
        paired_test_input = input("Is this a paired test? (yes/no): ").strip().lower()
        if paired_test_input == 'yes':
            paired_test = True
            print("You have selected a paired test.")
            break
        elif paired_test_input == 'no':
            paired_test = False
            print("You have selected an unpaired test.")
            break
        else:
            print("Invalid input. Please enter 'yes' or 'no'.")
            continue

    while True:
        if paired_test_input == 'yes':
            print("Becuase you selected a paired test, the independent variable is assumed to be the same for all observations, so is not required. Please ensure your data is structured correctly.")
            break

        # ask the user which column the independent variable is in
        independent_column = input(f"Please enter the name of the independent variable column from the following (or enter 'q' to quit): {', '.join(independent_columns)}: ").strip().lower()

        if independent_column == 'q':
            print("Exiting the program.")
            break

        # Validate the independent column
        if independent_column not in independent_columns:
            print(f"Invalid independent column. Please choose from: {', '.join(independent_columns)}")
            continue

        # Validate that the independent variable is not the same as the target variable
        if independent_column == target_column:
            print("The independent variable cannot be the same as the target variable. Please choose a different column.")
            continue

        if pd.api.types.is_numeric_dtype(data[independent_column]):
            print("The independent variable must be categorical. Please choose a different column. If you want to use a numerical independent variable, please consider using regression analysis instead.")
            force_independant_column_category = input("Is the independant column meant to be categorical and do you want to force the independent variable to be treated as categorical? (yes/no): ").strip().lower()
            if force_independant_column_category == 'yes':
                unique_values = data[independent_column].unique()
                print(f"The unique values in the independent variable column '{independent_column}' are: {unique_values}")
                confirm_force = input("Are you sure you want to force this column to be treated as categorical? (yes/no): ").strip().lower()
                if confirm_force == 'yes':
                    data[independent_column] = data[independent_column].astype('category')
                else:
                    print("Please choose a different independent variable column.")
                    continue
                break
            else:
                continue
        elif pd.pd.types.is_datetime64_any_dtype(data[independent_column]):
            print("The independent variable must be categorical. Please choose a different column.")
            continue
        elif (pd.api.types.is_bool_dtype(data[independent_column])
            or isinstance(data[independent_column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(data[independent_column])
            or pd.api.types.is_string_dtype(data[independent_column]    )
        ):
            category_unique_values = data[independent_column].unique()
            category_unique_values_count = len(category_unique_values)
            if category_unique_values_count > 15:
                print(f"The independent variable '{independent_column}' has {category_unique_values_count} unique values. This may not be suitable for statistical testing. Please choose a different column.")
                continue
            elif category_unique_values_count < 2:
                print(f"The independent variable '{independent_column}' has only {category_unique_values_count} unique value. This is not suitable for statistical testing. Please choose a different column.")
                continue
            else:
                print(f"There are {category_unique_values_count} unique values in the independent variable column '{independent_column}', which are: {category_unique_values}")
                continue_test_confirmation = input("Do you want to continue with this independent variable? (yes/no): ").strip().lower()
                if continue_test_confirmation == 'yes':
                    break
                else:
                    print("Please choose a different independent variable column.")
                    continue

    if target_type == 'continuous' and not paired_test:
        # perform a normility test on the target variable for each group of the independent variable
        print(f"Performing Shapiro-Wilk normality test on the target variable '{target_column}' for each group of the independent variable '{independent_column}'...")
        print("H0: The data is normally distributed. H1: The data is not normally distributed.")
        normally_distributed_dict = {}
        for group in data[independent_column].unique():
            group_data = data[data[independent_column] == group][target_column]
            shapiro_test_statistic, shapiro_p_value = stats.shapiro(group_data)
            if shapiro_p_value > significance_level:
                print(f"For group '{group}', the p-value = {shapiro_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. The data is normally distributed.")
                normally_distributed_dict[group] = True
            else:
                print(f"For group '{group}', the p-value = {shapiro_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. The data is not normally distributed.")
                normally_distributed_dict[group] = False
        # visually assess normality with histogram and Q-Q plot for each group of the independent variable
        print(f"Here is a histogram and a Q-Q plot of the target variable '{target_column}' to visually assess normality.")
        for group in data[independent_column].unique():
            group_data = data[data[independent_column] == group][target_column]
            # histogram and qq-plot
            fig, ax = plt.subplots(1,2, figsize=(12,5))
            # plot histogram of the target variable
            ax[0].hist(group_data, bins=30, edgecolor='black')
            ax[0].set_title(f'Histogram of {target_column} for group {group}')
            ax[0].set_xlabel(target_column)
            ax[0].set_ylabel('Frequency')

            # fit normal distribution to the data
            mu, std = stats.norm.fit(group_data)
            xmin, xmax = ax[0].get_xlim()
            x = np.linspace(xmin, xmax, 100)
            p = stats.norm.pdf(x, mu, std)

            # plot the normal distribution curve with the histogram
            ax[0].plot(x,p, 'r-', linewidth=2, label=f'Normal Distribution Fit ($\mu={mu:.2f}$, $\sigma={std:.2f}$)')

            # plot Q-Q plot
            stats.probplot(group_data, dist="norm", plot=ax[1])
            ax[1].set_title(f'Q-Q Plot of {target_column} for group {group}')
            ax[1].set_xlabel('Theoretical Quantiles')
            ax[1].set_ylabel('Sample Quantiles')

            plt.tight_layout()
            plt.savefig(f"normality_test_{target_column}_{group}.png", dpi=300, bbox_inches='tight')
            plt.show()


    
if target_type == 'continuous' and not paired_test:
    print("Checking whether standard deviations of the target variable are equal across the groups of the independent variable...")
    # perform Levene's test for equal variances
    print("Performing Levene's test for equal variances across the groups of the independent variable...")
    print("H0: The variances are equal across the groups. H1: At least one group has a different variance.")
    levene_test_statistic, levene_p_value = stats.levene(*(data[data[independent_column] == group][target_column] for group in data[independent_column].unique()))
    if levene_p_value > significance_level:
        print(f"The p-value = {levene_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. The variances are equal across the groups.")
        equal_variances = True
    else:
        print(f"The p-value = {levene_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. The variances are not equal across the groups.")
        equal_variances = False


results = {
    'target_column': target_column,
    'target_type': target_type,
    'independent_column': independent_column if not paired_test else None,
    'paired_test': paired_test,
    'significance_level': significance_level,
    'normality_results': normally_distributed_dict if target_type == 'continuous' and not paired_test else None,
    'equal_variances': equal_variances if target_type == 'continuous' and not paired_test else None,
}

if target_type == 'continuous' and len(data[independent_column].unique()) == 2 and not paired_test:
    if equal_variances and all(normally_distributed_dict.values()):
        print("The target variable is continuous, two normally distributed groups with equal variances, we can perform a student's t-test.")
        results['test_type'] = "Student's t-test"
        while True:
            tailed_input = input("Do you want to perform a one-tailed or two-tailed test? (one/two): ").strip().lower()
            if tailed_input == 'one':
                while True:
                    direction_input = input(f"Do you want to test if the mean of group 1 {data[independent_column].unique()[0]} is greater than or less than the mean of group 2 {data[independent_column].unique()[1]}? (greater/less): ").strip().lower()
                    if direction_input in ['greater', 'less']:
                        group1 = data[data[independent_column] == data[independent_column].unique()[0]][target_column]
                        group2 = data[data[independent_column] == data[independent_column].unique()[1]][target_column]
                        t_test_statistic, t_p_value = stats.ttest_ind(group1, group2, alternative=direction_input, significance_level=significance_level)
                        results['t_test_statistic'] = t_test_statistic
                        results['t_p_value'] = t_p_value
                        if t_p_value > significance_level:
                            print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in means across the groups.")
                        else:
                            print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in means across the groups.")
                        break
                    else:
                        print("Invalid input. Please enter 'greater' or 'less'.")
                        continue
                break
            elif tailed_input == 'two':
                test_statistic, t_p_value = stats.ttest_ind(*(data[data[independent_column] == group][target_column] for group in data[independent_column].unique()), significance_level=significance_level)
                results['t_test_statistic'] = test_statistic
                results['t_p_value'] = t_p_value
                if t_p_value > significance_level:
                    print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in means across the groups.")
                else:
                    print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in means across the groups.")
                break
            else:
                print("Invalid input. Please enter 'one' or 'two'.")
                continue

    elif not equal_variances and all(normally_distributed_dict.values()):
        print("The target variable is continuous, two normally distributed groups with unequal variances, we can perform Welch's t-test.")
        results['test_type'] = "Welch's t-test"
        while True:
                    tailed_input = input("Do you want to perform a one-tailed or two-tailed test? (one/two): ").strip().lower()
                    if tailed_input == 'one':
                        while True:
                            direction_input = input(f"Do you want to test if the mean of group 1 {data[independent_column].unique()[0]} is greater than or less than the mean of group 2 {data[independent_column].unique()[1]}? (greater/less): ").strip().lower()
                            if direction_input in ['greater', 'less']:
                                group1 = data[data[independent_column] == data[independent_column].unique()[0]][target_column]
                                group2 = data[data[independent_column] == data[independent_column].unique()[1]][target_column]
                                t_test_statistic, t_p_value = stats.ttest_ind(group1, group2, alternative=direction_input, significance_level=significance_level, equal_var=False)
                                results['t_test_statistic'] = t_test_statistic
                                results['t_p_value'] = t_p_value
                                if t_p_value > significance_level:
                                    print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in means across the groups.")
                                else:
                                    print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in means across the groups.")
                                break
                            else:
                                print("Invalid input. Please enter 'greater' or 'less'.")
                                continue
                        break
                    elif tailed_input == 'two':
                        test_statistic, t_p_value = stats.ttest_ind(*(data[data[independent_column] == group][target_column] for group in data[independent_column].unique()), significance_level=significance_level, equal_var=False)
                        results['t_test_statistic'] = test_statistic
                        results['t_p_value'] = t_p_value
                        if t_p_value > significance_level:
                            print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in means across the groups.")
                        else:
                            print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in means across the groups.")
                        break
                    else:
                        print("Invalid input. Please enter 'one' or 'two'.")
                        continue

    else:
        print("The target variable is continuous, but the groups are not normally distributed. We can perform a non-parametric test, such as the Mann-Whitney U test.")
        results['test_type'] = "Mann-Whitney U test"
        while True:
            tailed_input = input("Do you want to perform a one-tailed or two-tailed test? (one/two): ").strip().lower()
            if tailed_input == 'one':
                while True:
                    direction_input = input(f"Do you want to test if the median of group 1 {data[independent_column].unique()[0]} is greater than or less than the median of group 2 {data[independent_column].unique()[1]}? (greater/less): ").strip().lower()
                    if direction_input in ['greater', 'less']:
                        group1 = data[data[independent_column] == data[independent_column].unique()[0]][target_column]
                        group2 = data[data[independent_column] == data[independent_column].unique()[1]][target_column]
                        u_statistic, u_p_value = stats.mannwhitneyu(group1, group2, alternative=direction_input)
                        results['u_statistic'] = u_statistic
                        results['u_p_value'] = u_p_value
                        if u_p_value > significance_level:
                            print(f"The p-value = {u_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in medians across the groups.")
                        else:
                            print(f"The p-value = {u_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in medians across the groups.")
                        break
                    else:
                        print("Invalid input. Please enter 'greater' or 'less'.")
                        continue
                break
            elif tailed_input == 'two':
                u_statistic, u_p_value = stats.mannwhitneyu(*(data[data[independent_column] == group][target_column] for group in data[independent_column].unique()), alternative='two-sided')
                results['u_statistic'] = u_statistic
                results['u_p_value'] = u_p_value
                if u_p_value > significance_level:
                    print(f"The p-value = {u_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in medians across the groups.")
                else:
                    print(f"The p-value = {u_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in medians across the groups.")
            else:
                print("Invalid input. Please enter 'one' or 'two'.")
                continue

    if target_type == 'continuous' and paired_test:
    print("Checking whether the target variable ({target_column}) is normally distributed...")
    # perform Shapiro-Wilk test for normality on the differences
    print("Performing Shapiro-Wilk test for normality on {target_column}...")
    print("H0: The {target_column} is normally distributed. H1: The {target_column} is not normally distributed.")
    shapiro_test_statistic, shapiro_p_value = stats.shapiro(data[target_column])
    if shapiro_p_value > significance_level:
        print(f"The p-value = {shapiro_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. The differences are normally distributed.")
        paired_normally_distributed = True
    else:
        print(f"The p-value = {shapiro_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. The differences are not normally distributed.")
        normally_distributed = False


    if target_type == 'continuous' and paired_test and paired_normally_distributed:
        print("The target variable is continuous, normally distributed,and the test is paired. We can perform a paired t-test.")
        print("checking whether the differences between the paired observations are normally distributed...")

        results['test_type'] = "Paired t-test"
        while True:
            tailed_input = input("Do you want to perform a one-tailed or two-tailed test? (one/two): ").strip().lower()
            if tailed_input == 'one':
                while True:
                    direction_input = input(f"Do you want to test if the mean of the first group is greater than or less than the mean of the second group? (greater/less): ").strip().lower()
                    if direction_input in ['greater', 'less']:
                        group1 = data[data[independent_column] == data[independent_column].unique()[0]][target_column]
                        group2 = data[data[independent_column] == data[independent_column].unique()[1]][target_column]
                        t_test_statistic, t_p_value = stats.ttest(data[target_column], alternative=direction_input)
                        results['t_test_statistic'] = t_test_statistic
                        results['t_p_value'] = t_p_value
                        if t_p_value > significance_level:
                            print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in means across the groups.")
                        else:
                            print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in means across the groups.")
                        break
                    else:
                        print("Invalid input. Please enter 'greater' or 'less'.")
                        continue
                break
            elif tailed_input == 'two':
                t_test_statistic, t_p_value = stats.ttest(data[target_column], alternative='two-sided')
                results['t_test_statistic'] = t_test_statistic
                results['t_p_value'] = t_p_value
                if t_p_value > significance_level:
                    print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in means across the groups.")
                else:
                    print(f"The p-value = {t_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in means across the groups.")
    elif target_type == 'continuous' and paired_test and not paired_normally_distributed:
        print("The target variable is continuous, but the differences between the paired observations are not normally distributed. We can perform a non-parametric test, such as the Wilcoxon signed-rank test.")
        results['test_type'] = "Wilcoxon signed-rank test"
        while True:
            tailed_input = input("Do you want to perform a one-tailed or two-tailed test? (one/two): ").strip().lower()
            if tailed_input == 'one':
                while True:
                    direction_input = input(f"Do you want to test if the median of the first group is greater than or less than the median of the second group? (greater/less): ").strip().lower()
                    if direction_input in ['greater', 'less']:
                        w_statistic, w_p_value = stats.wilcoxon(data[target_column], alternative=direction_input)
                        results['w_statistic'] = w_statistic
                        results['w_p_value'] = w_p_value
                        if w_p_value > significance_level:
                            print(f"The p-value = {w_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in medians across the groups.")
                        else:
                            print(f"The p-value = {w_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in medians across the groups.")
                        break
                    else:
                        print("Invalid input. Please enter 'greater' or 'less'.")
                        continue
                break
            elif tailed_input == 'two':
                w_statistic, w_p_value = stats.wilcoxon(data[target_column], alternative='two-sided')
                results['w_statistic'] = w_statistic
                results['w_p_value'] = w_p_value
                if w_p_value > significance_level:
                    print(f"The p-value = {w_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis.")
                else:
                    print(f"The p-value = {w_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in medians across the groups.")

    if target_type == 'continous' and not paired_test and len(data[independent_column].unique()) > 2:
        if all(normally_distributed_dict.values()) and equal_variances:
            print("The target variable is continuous, normally distributed, and the variances are equal across the groups. We can perform a one-way ANOVA test.")
            results['test_type'] = "One-way ANOVA"
            anova_test_statistic, anova_p_value = stats.f_oneway(*(data[data[independent_column] == group][target_column] for group in data[independent_column].unique()))
            results['anova_test_statistic'] = anova_test_statistic
            results['anova_p_value'] = anova_p_value
            if anova_p_value > significance_level:
                print(f"The p-value = {anova_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in means across the groups.")
            else:
                print(f"The p-value = {anova_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in means across the groups.")
        elif all(normally_distributed_dict.values()) and not equal_variances:
            print("The target variable is continuous, normally distributed, but the variances are not equal across the groups. We can perform a Welch's ANOVA test.")
            results['test_type'] = "Welch's ANOVA"
            welch_anova_test_statistic, welch_anova_p_value = stats.ttest_ind(*(data[data[independent_column] == group][target_column] for group in data[independent_column].unique()), equal_var=False)
            results['welch_anova_test_statistic'] = welch_anova_test_statistic
            results['welch_anova_p_value'] = welch_anova_p_value
            if welch_anova_p_value > significance_level:
                print(f"The p-value = {welch_anova_p_value:.4f}). At a significance level of {significance_level}, we fail to reject the null hypothesis. There is no significant difference in means across the groups.")
            else:
                print(f"The p-value = {welch_anova_p_value:.4f}). At a significance level of {significance_level}, we reject the null hypothesis. There is a significant difference in means across the groups.")
        else: 