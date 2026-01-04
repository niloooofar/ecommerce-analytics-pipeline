"""
RFM (Recency, Frequency, Monetary) Analysis Module.

RFM analysis is a customer segmentation technique that uses:
- Recency: How recently a customer made a purchase
- Frequency: How often they purchase
- Monetary: How much they spend
"""
import logging
from datetime import datetime
from typing import Dict, Tuple

import pandas as pd
import numpy as np

from utils.config import Config
from utils.db import DatabaseConnection, get_analytics_data

logger = logging.getLogger(__name__)


def calculate_rfm_scores(reference_date: datetime = None) -> pd.DataFrame:
    """
    Calculate RFM scores for all customers.

    Args:
        reference_date: Reference date for recency calculation.
                       Defaults to max order date in the data.

    Returns:
        DataFrame with customer RFM metrics and scores.
    """
    logger.info("Calculating RFM scores...")
    config = Config.get_instance()

    # Get customer data from analytics schema
    customers = get_analytics_data("dim_customers")

    # Get order data for recency calculation
    query = """
        SELECT
            customer_unique_id,
            MAX(order_date) as last_order_date,
            COUNT(DISTINCT order_id) as frequency,
            SUM(total_amount) as monetary
        FROM analytics.fact_orders
        WHERE order_status = 'delivered'
        GROUP BY customer_unique_id
    """
    rfm_data = DatabaseConnection.read_sql(query)

    # Set reference date (latest order date in data)
    if reference_date is None:
        reference_date = pd.to_datetime(rfm_data['last_order_date']).max()
    else:
        reference_date = pd.to_datetime(reference_date)

    logger.info(f"Using reference date: {reference_date}")

    # Calculate recency (days since last order)
    rfm_data['last_order_date'] = pd.to_datetime(rfm_data['last_order_date'])
    rfm_data['recency_days'] = (reference_date - rfm_data['last_order_date']).dt.days

    # Ensure proper data types
    rfm_data['frequency'] = rfm_data['frequency'].astype(int)
    rfm_data['monetary'] = rfm_data['monetary'].astype(float).round(2)

    # Calculate RFM scores using quintiles (1-5)
    # For Recency, lower is better (more recent), so we reverse the score
    rfm_data['rfm_recency_score'] = pd.qcut(
        rfm_data['recency_days'],
        q=5,
        labels=[5, 4, 3, 2, 1],
        duplicates='drop'
    ).astype(int)

    # For Frequency and Monetary, higher is better
    rfm_data['rfm_frequency_score'] = pd.qcut(
        rfm_data['frequency'].rank(method='first'),
        q=5,
        labels=[1, 2, 3, 4, 5],
        duplicates='drop'
    ).astype(int)

    rfm_data['rfm_monetary_score'] = pd.qcut(
        rfm_data['monetary'].rank(method='first'),
        q=5,
        labels=[1, 2, 3, 4, 5],
        duplicates='drop'
    ).astype(int)

    # Create combined RFM score string
    rfm_data['rfm_score'] = (
        rfm_data['rfm_recency_score'].astype(str) +
        rfm_data['rfm_frequency_score'].astype(str) +
        rfm_data['rfm_monetary_score'].astype(str)
    )

    logger.info(f"Calculated RFM scores for {len(rfm_data)} customers")
    return rfm_data


def assign_rfm_segments(rfm_data: pd.DataFrame) -> pd.DataFrame:
    """
    Assign customer segments based on RFM scores.

    Args:
        rfm_data: DataFrame with RFM scores.

    Returns:
        DataFrame with assigned segments.
    """
    logger.info("Assigning RFM segments...")

    def get_segment(row: pd.Series) -> str:
        """Determine segment based on RFM scores."""
        r = row['rfm_recency_score']
        f = row['rfm_frequency_score']
        m = row['rfm_monetary_score']

        # Champions: Best customers
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"

        # Loyal Customers: High frequency and monetary
        if f >= 4 and m >= 4:
            return "Loyal Customers"

        # Potential Loyalists: Recent with average frequency
        if r >= 4 and f >= 2:
            return "Potential Loyalists"

        # New Customers: Very recent, low frequency
        if r >= 4 and f == 1:
            return "New Customers"

        # Promising: Recent, low frequency and monetary
        if r >= 3 and f <= 2 and m <= 2:
            return "Promising"

        # Need Attention: Above average recency, frequency, and monetary
        if r >= 2 and r <= 3 and f >= 2 and f <= 3 and m >= 2 and m <= 3:
            return "Need Attention"

        # About to Sleep: Below average on all metrics
        if r <= 3 and f <= 2:
            return "About to Sleep"

        # At Risk: Haven't purchased recently but were good customers
        if r <= 2 and f >= 3:
            return "At Risk"

        # Can't Lose Them: Were best customers, haven't purchased recently
        if r <= 2 and f >= 4 and m >= 4:
            return "Can't Lose Them"

        # Hibernating: Low recency and frequency
        if r <= 2 and f <= 2:
            return "Hibernating"

        # Lost: Lowest scores
        if r == 1 and f == 1:
            return "Lost"

        return "Other"

    rfm_data['rfm_segment'] = rfm_data.apply(get_segment, axis=1)

    # Log segment distribution
    segment_dist = rfm_data['rfm_segment'].value_counts()
    logger.info(f"Segment distribution:\n{segment_dist}")

    return rfm_data


def get_segment_summary(rfm_data: pd.DataFrame) -> pd.DataFrame:
    """
    Get summary statistics for each RFM segment.

    Args:
        rfm_data: DataFrame with RFM data and segments.

    Returns:
        DataFrame with segment summaries.
    """
    summary = rfm_data.groupby('rfm_segment').agg({
        'customer_unique_id': 'count',
        'recency_days': 'mean',
        'frequency': 'mean',
        'monetary': ['mean', 'sum']
    }).round(2)

    summary.columns = [
        'customer_count',
        'avg_recency_days',
        'avg_frequency',
        'avg_monetary',
        'total_revenue'
    ]

    summary['customer_percentage'] = (
        summary['customer_count'] / summary['customer_count'].sum() * 100
    ).round(2)

    summary['revenue_percentage'] = (
        summary['total_revenue'] / summary['total_revenue'].sum() * 100
    ).round(2)

    return summary.sort_values('total_revenue', ascending=False)


def save_rfm_results(rfm_data: pd.DataFrame) -> int:
    """
    Save RFM results to the results schema.

    Args:
        rfm_data: DataFrame with RFM data.

    Returns:
        Number of rows saved.
    """
    config = Config.get_instance()

    # Select columns for results table
    results = rfm_data[[
        'customer_unique_id',
        'recency_days',
        'frequency',
        'monetary',
        'rfm_recency_score',
        'rfm_frequency_score',
        'rfm_monetary_score',
        'rfm_score',
        'rfm_segment'
    ]].copy()

    # Add timestamp
    results['updated_at'] = datetime.now()

    # Check if table exists and has data
    try:
        existing = DatabaseConnection.read_sql(
            "SELECT customer_unique_id FROM results.customer_segments LIMIT 1"
        )
        # Update existing records
        # For simplicity, we'll replace the entire table
        rows = DatabaseConnection.write_dataframe(
            df=results,
            table_name="customer_segments",
            schema=config.RESULTS_SCHEMA,
            if_exists="replace"
        )
    except Exception:
        # Table doesn't exist or is empty
        rows = DatabaseConnection.write_dataframe(
            df=results,
            table_name="customer_segments",
            schema=config.RESULTS_SCHEMA,
            if_exists="replace"
        )

    logger.info(f"Saved RFM results for {rows} customers")
    return rows


def run_rfm_analysis() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run complete RFM analysis pipeline.

    Returns:
        Tuple of (rfm_data, segment_summary)
    """
    logger.info("Starting RFM analysis pipeline...")

    # Calculate RFM scores
    rfm_data = calculate_rfm_scores()

    # Assign segments
    rfm_data = assign_rfm_segments(rfm_data)

    # Get summary
    summary = get_segment_summary(rfm_data)

    # Save results
    save_rfm_results(rfm_data)

    logger.info("RFM analysis complete")
    return rfm_data, summary
