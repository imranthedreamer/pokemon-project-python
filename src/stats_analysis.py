"""
SciPy Statistical Analysis Module.
Performs hypothesis testing, ANOVA, two-sample T-tests, Chi-square tests, normality checks, and correlation significance analysis.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, List, Tuple


def run_anova_gen_bst(df: pd.DataFrame) -> Dict[str, Any]:
    """
    One-way ANOVA & Kruskal-Wallis non-parametric test comparing Base Stat Total across Generations.
    H0: Mean Base Stat Total is equal across all Generations.
    H1: At least one Generation has a different mean Base Stat Total.
    """
    gen_groups = [group['base_stat_total'].values for _, group in df.groupby('generation')]
    
    f_stat, f_pvalue = stats.f_oneway(*gen_groups)
    kw_stat, kw_pvalue = stats.kruskal(*gen_groups)

    gen_summary = df.groupby('generation')['base_stat_total'].agg(['count', 'mean', 'std', 'median']).round(2)

    return {
        'test_name': 'Generational Base Stat Total ANOVA',
        'f_statistic': float(f_stat),
        'f_pvalue': float(f_pvalue),
        'kruskal_statistic': float(kw_stat),
        'kruskal_pvalue': float(kw_pvalue),
        'significant_at_05': f_pvalue < 0.05,
        'group_summary': gen_summary
    }


def run_t_test_legendary(df: pd.DataFrame, stat_col: str = 'base_stat_total') -> Dict[str, Any]:
    """
    Two-sample Independent T-test and Mann-Whitney U test comparing Legendary vs Non-Legendary Pokémon.
    H0: Legendary and Non-Legendary Pokémon have identical stat distributions.
    H1: Legendary Pokémon have significantly higher stats.
    """
    legendary = df[df['is_legendary'] == True][stat_col].values
    non_legendary = df[df['is_legendary'] == False][stat_col].values

    t_stat, t_pvalue = stats.ttest_ind(legendary, non_legendary, equal_var=False)
    u_stat, u_pvalue = stats.mannwhitneyu(legendary, non_legendary, alternative='greater')

    return {
        'test_name': f'Legendary vs Non-Legendary ({stat_col.title()})',
        'legendary_mean': float(np.mean(legendary)),
        'non_legendary_mean': float(np.mean(non_legendary)),
        'mean_difference': float(np.mean(legendary) - np.mean(non_legendary)),
        't_statistic': float(t_stat),
        't_pvalue': float(t_pvalue),
        'mann_whitney_u': float(u_stat),
        'mann_whitney_pvalue': float(u_pvalue),
        'significant_at_05': t_pvalue < 0.05
    }


def run_t_test_dual_type(df: pd.DataFrame, stat_col: str = 'base_stat_total') -> Dict[str, Any]:
    """
    Two-sample T-test comparing Dual-Type vs Single-Type Pokémon.
    H0: Dual-type and Single-type Pokémon have the same mean stats.
    H1: Dual-type Pokémon have significantly higher stats.
    """
    dual_type = df[df['is_dual_type'] == True][stat_col].values
    single_type = df[df['is_dual_type'] == False][stat_col].values

    t_stat, t_pvalue = stats.ttest_ind(dual_type, single_type, equal_var=False)
    u_stat, u_pvalue = stats.mannwhitneyu(dual_type, single_type, alternative='greater')

    return {
        'test_name': f'Dual-Type vs Single-Type ({stat_col.title()})',
        'dual_mean': float(np.mean(dual_type)),
        'single_mean': float(np.mean(single_type)),
        'mean_diff': float(np.mean(dual_type) - np.mean(single_type)),
        't_statistic': float(t_stat),
        't_pvalue': float(t_pvalue),
        'mann_whitney_u': float(u_stat),
        'mann_whitney_pvalue': float(u_pvalue),
        'significant_at_05': t_pvalue < 0.05
    }


def run_chi_square_type_gen(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Chi-Square Test of Independence between Primary Type (type_1) and Generation.
    H0: Primary Type distribution is independent of Generation.
    H1: Primary Type distribution is dependent on Generation.
    """
    contingency = pd.crosstab(df['type_1'], df['generation'])
    chi2, p_val, dof, expected = stats.chi2_contingency(contingency)

    return {
        'test_name': 'Primary Type vs Generation Independence',
        'chi2_statistic': float(chi2),
        'p_value': float(p_val),
        'degrees_of_freedom': int(dof),
        'significant_at_05': p_val < 0.05,
        'contingency_table': contingency
    }


def run_normality_tests(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Shapiro-Wilk & D'Agostino-Pearson Normality tests for numerical stats.
    """
    results = []
    for col in columns:
        data = df[col].dropna().values
        shapiro_stat, shapiro_p = stats.shapiro(data[:500])  # Shapiro limit 5000
        dagostino_stat, dagostino_p = stats.normaltest(data)

        results.append({
            'Feature': col.replace('_', ' ').title(),
            'Shapiro W-Stat': round(shapiro_stat, 4),
            'Shapiro p-val': round(shapiro_p, 5),
            'D\'Agostino K2': round(dagostino_stat, 4),
            'D\'Agostino p-val': round(dagostino_p, 5),
            'Normal Distribution?': 'Yes' if shapiro_p > 0.05 else 'No (Skewed)'
        })

    return pd.DataFrame(results)


def compute_spearman_pvalues(df: pd.DataFrame, numeric_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Spearman Rank Correlation coefficients and their associated p-values using scipy.stats.spearmanr.
    """
    data = df[numeric_cols].dropna().values
    corr_matrix, pvalue_matrix = stats.spearmanr(data)

    corr_df = pd.DataFrame(corr_matrix, index=numeric_cols, columns=numeric_cols)
    pval_df = pd.DataFrame(pvalue_matrix, index=numeric_cols, columns=numeric_cols)

    return corr_df, pval_df
