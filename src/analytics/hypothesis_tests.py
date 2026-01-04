"""
Statistical Hypothesis Testing Module.

This module contains functions for conducting various statistical tests
to answer business questions about the e-commerce data.
"""
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import (
    mannwhitneyu,
    chi2_contingency,
    ttest_ind,
    f_oneway,
    kruskal,
    spearmanr,
    pearsonr
)

from utils.config import Config
from utils.db import DatabaseConnection, get_analytics_data

logger = logging.getLogger(__name__)


def test_delivery_impact_on_reviews() -> Dict:
    """
    Test if late deliveries impact review scores.

    H0: Late delivery has no effect on review scores
    H1: Late delivery negatively affects review scores

    Uses Mann-Whitney U test (non-parametric) since review scores
    are ordinal data.

    Returns:
        Dictionary with test results.
    """
    logger.info("Testing: Do late deliveries impact review scores?")

    # Load data
    query = """
        SELECT
            is_late_delivery,
            review_score
        FROM analytics.fact_orders
        WHERE review_score IS NOT NULL
        AND review_score > 0
        AND is_late_delivery IS NOT NULL
    """
    df = DatabaseConnection.read_sql(query)

    # Split groups
    late_reviews = df[df['is_late_delivery'] == True]['review_score']
    ontime_reviews = df[df['is_late_delivery'] == False]['review_score']

    # Calculate descriptive stats
    late_mean = late_reviews.mean()
    ontime_mean = ontime_reviews.mean()

    # Mann-Whitney U test
    statistic, p_value = mannwhitneyu(
        late_reviews,
        ontime_reviews,
        alternative='less'  # Testing if late is less than on-time
    )

    # Calculate effect size (rank-biserial correlation)
    n1, n2 = len(late_reviews), len(ontime_reviews)
    effect_size = 1 - (2 * statistic) / (n1 * n2)

    alpha = Config.ALPHA
    conclusion = "Reject H0" if p_value < alpha else "Fail to reject H0"

    result = {
        'test_name': 'Delivery Impact on Reviews',
        'test_date': str(datetime.now().date()),
        'null_hypothesis': 'Late delivery has no effect on review scores',
        'alternative_hypothesis': 'Late delivery negatively affects review scores',
        'test_type': 'Mann-Whitney U',
        'test_statistic': float(statistic),
        'p_value': float(p_value),
        'alpha': alpha,
        'conclusion': conclusion,
        'interpretation': (
            f"Late deliveries {'significantly' if p_value < alpha else 'do not significantly'} "
            f"reduce review scores. Late delivery avg: {late_mean:.2f}, "
            f"On-time avg: {ontime_mean:.2f}"
        ),
        'sample_size_1': int(n1),
        'sample_size_2': int(n2),
        'effect_size': float(effect_size),
        'group_1_mean': float(late_mean),
        'group_2_mean': float(ontime_mean)
    }

    logger.info(f"Result: {result['conclusion']} (p={p_value:.4f})")
    return result


def test_category_price_association() -> Dict:
    """
    Test if product category and price tier are associated.

    H0: Product category and price tier are independent
    H1: Product category and price tier are associated

    Uses Chi-Square test of independence.

    Returns:
        Dictionary with test results.
    """
    logger.info("Testing: Are product category and price tier associated?")

    # Load data
    query = """
        SELECT
            product_category,
            total_amount
        FROM analytics.fact_orders
        WHERE product_category IS NOT NULL
        AND product_category != 'unknown'
        AND total_amount > 0
    """
    df = DatabaseConnection.read_sql(query)

    # Create price tiers using quartiles
    df['price_tier'] = pd.qcut(
        df['total_amount'],
        q=4,
        labels=['Budget', 'Economy', 'Mid-Range', 'Premium']
    )

    # Get top categories for cleaner analysis
    top_categories = df['product_category'].value_counts().head(10).index
    df_filtered = df[df['product_category'].isin(top_categories)]

    # Create contingency table
    contingency = pd.crosstab(df_filtered['product_category'], df_filtered['price_tier'])

    # Chi-square test
    chi2, p_value, dof, expected = chi2_contingency(contingency)

    # Calculate Cramer's V for effect size
    n = contingency.sum().sum()
    min_dim = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0

    alpha = Config.ALPHA
    conclusion = "Reject H0" if p_value < alpha else "Fail to reject H0"

    result = {
        'test_name': 'Category-Price Association',
        'test_date': str(datetime.now().date()),
        'null_hypothesis': 'Product category and price tier are independent',
        'alternative_hypothesis': 'Product category and price tier are associated',
        'test_type': 'Chi-Square',
        'test_statistic': float(chi2),
        'p_value': float(p_value),
        'alpha': alpha,
        'conclusion': conclusion,
        'interpretation': (
            f"Product category and price tier {'are' if p_value < alpha else 'are not'} "
            f"significantly associated. Cramer's V: {cramers_v:.3f}"
        ),
        'sample_size_1': int(len(df_filtered)),
        'sample_size_2': int(dof),
        'effect_size': float(cramers_v)
    }

    logger.info(f"Result: {result['conclusion']} (p={p_value:.4f})")
    return result


def test_state_spending_difference() -> Dict:
    """
    Test if average spending differs significantly across states.

    H0: Average spending is the same across all states
    H1: At least one state has different average spending

    Uses Kruskal-Wallis H-test (non-parametric ANOVA).

    Returns:
        Dictionary with test results.
    """
    logger.info("Testing: Does average spending differ across states?")

    # Load data
    query = """
        SELECT
            customer_state,
            total_spent
        FROM analytics.dim_customers
        WHERE customer_state IS NOT NULL
        AND total_spent > 0
    """
    df = DatabaseConnection.read_sql(query)

    # Get states with enough samples
    state_counts = df['customer_state'].value_counts()
    valid_states = state_counts[state_counts >= 30].index
    df_filtered = df[df['customer_state'].isin(valid_states)]

    # Prepare groups
    groups = [
        group['total_spent'].values
        for _, group in df_filtered.groupby('customer_state')
    ]

    # Kruskal-Wallis test
    statistic, p_value = kruskal(*groups)

    # Calculate effect size (epsilon squared)
    n = len(df_filtered)
    k = len(groups)
    epsilon_squared = (statistic - k + 1) / (n - k)

    alpha = Config.ALPHA
    conclusion = "Reject H0" if p_value < alpha else "Fail to reject H0"

    # Get state with highest and lowest average
    state_means = df_filtered.groupby('customer_state')['total_spent'].mean()
    highest_state = state_means.idxmax()
    lowest_state = state_means.idxmin()

    result = {
        'test_name': 'State Spending Difference',
        'test_date': str(datetime.now().date()),
        'null_hypothesis': 'Average spending is the same across all states',
        'alternative_hypothesis': 'At least one state has different average spending',
        'test_type': 'Kruskal-Wallis H',
        'test_statistic': float(statistic),
        'p_value': float(p_value),
        'alpha': alpha,
        'conclusion': conclusion,
        'interpretation': (
            f"Spending {'differs' if p_value < alpha else 'does not differ'} "
            f"significantly across states. Highest: {highest_state} "
            f"(${state_means[highest_state]:.2f}), Lowest: {lowest_state} "
            f"(${state_means[lowest_state]:.2f})"
        ),
        'sample_size_1': int(len(df_filtered)),
        'sample_size_2': int(len(valid_states)),
        'effect_size': float(epsilon_squared)
    }

    logger.info(f"Result: {result['conclusion']} (p={p_value:.4f})")
    return result


def test_review_score_order_correlation() -> Dict:
    """
    Test if review scores correlate with number of orders.

    H0: No correlation between review scores and order count
    H1: There is a correlation

    Uses Spearman correlation (non-parametric).

    Returns:
        Dictionary with test results.
    """
    logger.info("Testing: Do review scores correlate with order frequency?")

    # Load data
    query = """
        SELECT
            avg_review_given,
            order_count
        FROM analytics.dim_customers
        WHERE avg_review_given IS NOT NULL
        AND avg_review_given > 0
        AND order_count > 0
    """
    df = DatabaseConnection.read_sql(query)

    # Spearman correlation
    correlation, p_value = spearmanr(df['avg_review_given'], df['order_count'])

    alpha = Config.ALPHA
    conclusion = "Reject H0" if p_value < alpha else "Fail to reject H0"

    # Interpret correlation strength
    abs_corr = abs(correlation)
    if abs_corr < 0.1:
        strength = "negligible"
    elif abs_corr < 0.3:
        strength = "weak"
    elif abs_corr < 0.5:
        strength = "moderate"
    elif abs_corr < 0.7:
        strength = "strong"
    else:
        strength = "very strong"

    result = {
        'test_name': 'Review-Order Correlation',
        'test_date': str(datetime.now().date()),
        'null_hypothesis': 'No correlation between review scores and order count',
        'alternative_hypothesis': 'There is a correlation',
        'test_type': 'Spearman Correlation',
        'test_statistic': float(correlation),
        'p_value': float(p_value),
        'alpha': alpha,
        'conclusion': conclusion,
        'interpretation': (
            f"{'Significant' if p_value < alpha else 'No significant'} "
            f"{strength} {'positive' if correlation > 0 else 'negative'} "
            f"correlation (ρ={correlation:.3f}) between reviews and orders."
        ),
        'sample_size_1': int(len(df)),
        'sample_size_2': 0,
        'effect_size': float(correlation)
    }

    logger.info(f"Result: {result['conclusion']} (ρ={correlation:.3f}, p={p_value:.4f})")
    return result


def test_delivery_time_by_region() -> Dict:
    """
    Test if delivery times differ by customer region.

    H0: Delivery times are the same across regions
    H1: Delivery times differ by region

    Uses Kruskal-Wallis test.

    Returns:
        Dictionary with test results.
    """
    logger.info("Testing: Do delivery times differ by region?")

    # Load data
    query = """
        SELECT
            customer_state,
            delivery_days
        FROM analytics.fact_orders
        WHERE delivery_days IS NOT NULL
        AND delivery_days > 0
        AND customer_state IS NOT NULL
    """
    df = DatabaseConnection.read_sql(query)

    # Get states with enough samples
    state_counts = df['customer_state'].value_counts()
    valid_states = state_counts[state_counts >= 50].index
    df_filtered = df[df['customer_state'].isin(valid_states)]

    # Prepare groups
    groups = [
        group['delivery_days'].values
        for _, group in df_filtered.groupby('customer_state')
    ]

    # Kruskal-Wallis test
    statistic, p_value = kruskal(*groups)

    alpha = Config.ALPHA
    conclusion = "Reject H0" if p_value < alpha else "Fail to reject H0"

    # Get state stats
    state_means = df_filtered.groupby('customer_state')['delivery_days'].mean()
    fastest_state = state_means.idxmin()
    slowest_state = state_means.idxmax()

    result = {
        'test_name': 'Regional Delivery Time Difference',
        'test_date': str(datetime.now().date()),
        'null_hypothesis': 'Delivery times are the same across regions',
        'alternative_hypothesis': 'Delivery times differ by region',
        'test_type': 'Kruskal-Wallis H',
        'test_statistic': float(statistic),
        'p_value': float(p_value),
        'alpha': alpha,
        'conclusion': conclusion,
        'interpretation': (
            f"Delivery times {'differ' if p_value < alpha else 'do not differ'} "
            f"significantly by region. Fastest: {fastest_state} "
            f"({state_means[fastest_state]:.1f} days), Slowest: {slowest_state} "
            f"({state_means[slowest_state]:.1f} days)"
        ),
        'sample_size_1': int(len(df_filtered)),
        'sample_size_2': int(len(valid_states)),
        'effect_size': 0.0
    }

    logger.info(f"Result: {result['conclusion']} (p={p_value:.4f})")
    return result


def save_hypothesis_results(results: List[Dict]) -> None:
    """
    Save hypothesis test results to the database.

    Args:
        results: List of test result dictionaries.
    """
    config = Config.get_instance()

    # Filter out None results
    valid_results = [r for r in results if r is not None]

    if not valid_results:
        logger.warning("No valid hypothesis test results to save")
        return

    df = pd.DataFrame(valid_results)

    # Convert test_date to proper format if it's a date object
    if 'test_date' in df.columns:
        df['test_date'] = pd.to_datetime(df['test_date'])

    # Add created_at timestamp
    df['created_at'] = datetime.now()

    DatabaseConnection.write_dataframe(
        df=df,
        table_name="hypothesis_tests",
        schema=config.RESULTS_SCHEMA,
        if_exists="append"
    )

    logger.info(f"Saved {len(valid_results)} hypothesis test results")


def run_all_hypothesis_tests() -> List[Dict]:
    """
    Run all hypothesis tests and save results.

    Returns:
        List of all test results.
    """
    logger.info("Running all hypothesis tests...")

    tests = [
        test_delivery_impact_on_reviews,
        test_category_price_association,
        test_state_spending_difference,
        test_review_score_order_correlation,
        test_delivery_time_by_region
    ]

    results = []
    for test_func in tests:
        try:
            result = test_func()
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to run {test_func.__name__}: {e}")

    # Save results
    save_hypothesis_results(results)

    # Summary
    passed = sum(1 for r in results if r['conclusion'] == 'Reject H0')
    logger.info(f"Completed {len(results)} tests: {passed} rejected H0")

    return results
