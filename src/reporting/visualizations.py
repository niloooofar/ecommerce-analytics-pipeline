"""
Visualization Module for E-Commerce Analytics.

This module creates various charts and visualizations for the analytics results.
"""
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils.config import Config
from utils.db import DatabaseConnection, get_analytics_data

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def get_reports_dir() -> Path:
    """Get the reports directory path."""
    config = Config.get_instance()
    reports_dir = config.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir


def plot_rfm_distribution(save: bool = True) -> Optional[str]:
    """
    Create RFM segment distribution visualization.

    Args:
        save: Whether to save the plot to file.

    Returns:
        Path to saved file if save=True, else None.
    """
    logger.info("Creating RFM distribution plot...")

    # Get data
    query = """
        SELECT rfm_segment, COUNT(*) as customer_count
        FROM results.customer_segments
        WHERE rfm_segment IS NOT NULL
        GROUP BY rfm_segment
        ORDER BY customer_count DESC
    """
    df = DatabaseConnection.read_sql(query)

    if df.empty:
        logger.warning("No RFM data available for plotting")
        return None

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bar chart
    colors = sns.color_palette("husl", len(df))
    bars = axes[0].barh(df['rfm_segment'], df['customer_count'], color=colors)
    axes[0].set_xlabel('Number of Customers')
    axes[0].set_ylabel('RFM Segment')
    axes[0].set_title('Customer Distribution by RFM Segment')

    # Add value labels
    for bar, count in zip(bars, df['customer_count']):
        axes[0].text(bar.get_width() + 50, bar.get_y() + bar.get_height()/2,
                     f'{count:,}', va='center', fontsize=9)

    # Pie chart
    axes[1].pie(df['customer_count'], labels=df['rfm_segment'],
                autopct='%1.1f%%', colors=colors, startangle=90)
    axes[1].set_title('RFM Segment Proportions')

    plt.tight_layout()

    if save:
        filepath = get_reports_dir() / 'rfm_distribution.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved RFM distribution plot to {filepath}")
        return str(filepath)

    plt.show()
    return None


def plot_segment_distribution(save: bool = True) -> Optional[str]:
    """
    Create cluster segment distribution visualization.

    Args:
        save: Whether to save the plot to file.

    Returns:
        Path to saved file if save=True, else None.
    """
    logger.info("Creating segment distribution plot...")

    # Get data
    query = """
        SELECT
            cluster_name,
            COUNT(*) as customer_count
        FROM results.customer_segments
        WHERE cluster_name IS NOT NULL
        GROUP BY cluster_name
        ORDER BY customer_count DESC
    """
    df = DatabaseConnection.read_sql(query)

    if df.empty:
        logger.warning("No segmentation data available for plotting")
        return None

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = sns.color_palette("viridis", len(df))
    bars = ax.bar(df['cluster_name'], df['customer_count'], color=colors)

    ax.set_xlabel('Customer Segment')
    ax.set_ylabel('Number of Customers')
    ax.set_title('Customer Distribution by Cluster Segment')

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}',
                ha='center', va='bottom', fontsize=10)

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    if save:
        filepath = get_reports_dir() / 'segment_distribution.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved segment distribution plot to {filepath}")
        return str(filepath)

    plt.show()
    return None


def plot_churn_risk_distribution(save: bool = True) -> Optional[str]:
    """
    Create churn risk distribution visualization.

    Args:
        save: Whether to save the plot to file.

    Returns:
        Path to saved file if save=True, else None.
    """
    logger.info("Creating churn risk distribution plot...")

    # Get data
    query = """
        SELECT
            churn_risk,
            COUNT(*) as customer_count,
            AVG(churn_probability) as avg_probability
        FROM results.customer_segments
        WHERE churn_risk IS NOT NULL
        GROUP BY churn_risk
        ORDER BY avg_probability DESC
    """
    df = DatabaseConnection.read_sql(query)

    if df.empty:
        logger.warning("No churn data available for plotting")
        return None

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bar chart with risk colors
    risk_colors = {'High': '#e74c3c', 'Medium': '#f39c12', 'Low': '#27ae60'}
    colors = [risk_colors.get(r, '#3498db') for r in df['churn_risk']]

    bars = axes[0].bar(df['churn_risk'], df['customer_count'], color=colors)
    axes[0].set_xlabel('Churn Risk Level')
    axes[0].set_ylabel('Number of Customers')
    axes[0].set_title('Customer Distribution by Churn Risk')

    for bar in bars:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height):,}',
                     ha='center', va='bottom', fontsize=10)

    # Probability distribution (histogram)
    prob_query = """
        SELECT churn_probability
        FROM results.customer_segments
        WHERE churn_probability IS NOT NULL
    """
    prob_df = DatabaseConnection.read_sql(prob_query)

    axes[1].hist(prob_df['churn_probability'], bins=30, color='#3498db',
                 edgecolor='white', alpha=0.7)
    axes[1].axvline(x=0.5, color='red', linestyle='--', label='50% threshold')
    axes[1].set_xlabel('Churn Probability')
    axes[1].set_ylabel('Number of Customers')
    axes[1].set_title('Distribution of Churn Probabilities')
    axes[1].legend()

    plt.tight_layout()

    if save:
        filepath = get_reports_dir() / 'churn_risk_distribution.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved churn risk distribution plot to {filepath}")
        return str(filepath)

    plt.show()
    return None


def plot_revenue_by_segment(save: bool = True) -> Optional[str]:
    """
    Create revenue by segment visualization.

    Args:
        save: Whether to save the plot to file.

    Returns:
        Path to saved file if save=True, else None.
    """
    logger.info("Creating revenue by segment plot...")

    # Get data
    query = """
        SELECT
            cs.rfm_segment,
            COUNT(*) as customer_count,
            SUM(dc.total_spent) as total_revenue,
            AVG(dc.total_spent) as avg_revenue
        FROM results.customer_segments cs
        JOIN analytics.dim_customers dc
            ON cs.customer_unique_id = dc.customer_unique_id
        WHERE cs.rfm_segment IS NOT NULL
        GROUP BY cs.rfm_segment
        ORDER BY total_revenue DESC
    """
    df = DatabaseConnection.read_sql(query)

    if df.empty:
        logger.warning("No revenue data available for plotting")
        return None

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Total revenue by segment
    colors = sns.color_palette("coolwarm", len(df))
    bars = axes[0].barh(df['rfm_segment'], df['total_revenue'] / 1000, color=colors)
    axes[0].set_xlabel('Total Revenue (thousands)')
    axes[0].set_ylabel('RFM Segment')
    axes[0].set_title('Total Revenue by Customer Segment')

    # Average revenue by segment
    bars2 = axes[1].barh(df['rfm_segment'], df['avg_revenue'], color=colors)
    axes[1].set_xlabel('Average Revenue per Customer')
    axes[1].set_ylabel('RFM Segment')
    axes[1].set_title('Average Revenue by Customer Segment')

    plt.tight_layout()

    if save:
        filepath = get_reports_dir() / 'revenue_by_segment.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved revenue by segment plot to {filepath}")
        return str(filepath)

    plt.show()
    return None


def plot_feature_importance(model_name: str = 'churn_random_forest', save: bool = True) -> Optional[str]:
    """
    Create feature importance visualization for ML models.

    Args:
        model_name: Name of the model to plot feature importance for.
        save: Whether to save the plot to file.

    Returns:
        Path to saved file if save=True, else None.
    """
    logger.info(f"Creating feature importance plot for {model_name}...")

    # Get data
    query = """
        SELECT feature_name, importance_score
        FROM results.feature_importance
        WHERE model_name = :model_name
        ORDER BY importance_score DESC
        LIMIT 10
    """
    df = DatabaseConnection.read_sql(query, {'model_name': model_name})

    if df.empty:
        logger.warning(f"No feature importance data available for {model_name}")
        return None

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = sns.color_palette("viridis", len(df))
    bars = ax.barh(df['feature_name'], df['importance_score'], color=colors)

    ax.set_xlabel('Importance Score')
    ax.set_ylabel('Feature')
    ax.set_title(f'Feature Importance - {model_name.replace("_", " ").title()}')

    # Add value labels
    for bar, score in zip(bars, df['importance_score']):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center', fontsize=9)

    plt.tight_layout()

    if save:
        filepath = get_reports_dir() / f'feature_importance_{model_name}.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved feature importance plot to {filepath}")
        return str(filepath)

    plt.show()
    return None


def plot_hypothesis_results(save: bool = True) -> Optional[str]:
    """
    Create hypothesis test results summary visualization.

    Args:
        save: Whether to save the plot to file.

    Returns:
        Path to saved file if save=True, else None.
    """
    logger.info("Creating hypothesis results plot...")

    # Get data
    query = """
        SELECT
            test_name,
            p_value,
            conclusion,
            effect_size
        FROM results.hypothesis_tests
        ORDER BY test_date DESC, id DESC
        LIMIT 5
    """
    df = DatabaseConnection.read_sql(query)

    if df.empty:
        logger.warning("No hypothesis test data available for plotting")
        return None

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # P-value comparison
    colors = ['#27ae60' if c == 'Reject H0' else '#e74c3c' for c in df['conclusion']]
    bars = axes[0].barh(df['test_name'], df['p_value'], color=colors)
    axes[0].axvline(x=0.05, color='red', linestyle='--', linewidth=2, label='α = 0.05')
    axes[0].set_xlabel('P-Value')
    axes[0].set_ylabel('Hypothesis Test')
    axes[0].set_title('P-Values by Hypothesis Test')
    axes[0].legend()
    axes[0].set_xlim(0, max(df['p_value'].max() * 1.2, 0.1))

    # Effect sizes
    effect_colors = sns.color_palette("coolwarm", len(df))
    bars2 = axes[1].barh(df['test_name'], df['effect_size'].abs(), color=effect_colors)
    axes[1].set_xlabel('Effect Size (absolute)')
    axes[1].set_ylabel('Hypothesis Test')
    axes[1].set_title('Effect Sizes by Hypothesis Test')

    plt.tight_layout()

    if save:
        filepath = get_reports_dir() / 'hypothesis_results.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved hypothesis results plot to {filepath}")
        return str(filepath)

    plt.show()
    return None


def plot_rfm_heatmap(save: bool = True) -> Optional[str]:
    """
    Create RFM score heatmap visualization.

    Args:
        save: Whether to save the plot to file.

    Returns:
        Path to saved file if save=True, else None.
    """
    logger.info("Creating RFM heatmap...")

    # Get data
    query = """
        SELECT
            rfm_recency_score as recency,
            rfm_frequency_score as frequency,
            COUNT(*) as customer_count
        FROM results.customer_segments
        WHERE rfm_recency_score IS NOT NULL
        AND rfm_frequency_score IS NOT NULL
        GROUP BY rfm_recency_score, rfm_frequency_score
    """
    df = DatabaseConnection.read_sql(query)

    if df.empty:
        logger.warning("No RFM score data available for heatmap")
        return None

    # Pivot for heatmap
    pivot = df.pivot(index='recency', columns='frequency', values='customer_count')
    pivot = pivot.fillna(0)

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlGnBu',
                cbar_kws={'label': 'Number of Customers'}, ax=ax)

    ax.set_xlabel('Frequency Score')
    ax.set_ylabel('Recency Score')
    ax.set_title('RFM Score Distribution Heatmap')

    plt.tight_layout()

    if save:
        filepath = get_reports_dir() / 'rfm_heatmap.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved RFM heatmap to {filepath}")
        return str(filepath)

    plt.show()
    return None


def generate_all_visualizations() -> Dict[str, str]:
    """
    Generate all visualizations and return paths.

    Returns:
        Dictionary mapping visualization name to file path.
    """
    logger.info("Generating all visualizations...")

    results = {}

    viz_functions = [
        ('rfm_distribution', plot_rfm_distribution),
        ('segment_distribution', plot_segment_distribution),
        ('churn_risk', plot_churn_risk_distribution),
        ('revenue_by_segment', plot_revenue_by_segment),
        ('feature_importance', plot_feature_importance),
        ('hypothesis_results', plot_hypothesis_results),
        ('rfm_heatmap', plot_rfm_heatmap)
    ]

    for name, func in viz_functions:
        try:
            path = func(save=True)
            if path:
                results[name] = path
        except Exception as e:
            logger.error(f"Failed to generate {name}: {e}")

    logger.info(f"Generated {len(results)} visualizations")
    return results
