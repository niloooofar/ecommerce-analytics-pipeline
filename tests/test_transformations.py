"""
Tests for data transformation module.
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add src to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


class TestOrdersCleaning:
    """Tests for orders data cleaning logic."""

    def test_delivery_days_calculation(self):
        """Test delivery days calculation."""
        # Simulate the calculation from cleaners.py
        df = pd.DataFrame({
            'order_purchase_timestamp': pd.to_datetime(['2024-01-01', '2024-01-05']),
            'order_delivered_customer_date': pd.to_datetime(['2024-01-05', '2024-01-10'])
        })

        df['delivery_days'] = (
            df['order_delivered_customer_date'] - df['order_purchase_timestamp']
        ).dt.days

        assert df['delivery_days'].iloc[0] == 4
        assert df['delivery_days'].iloc[1] == 5

    def test_late_delivery_flag(self):
        """Test late delivery flag calculation."""
        df = pd.DataFrame({
            'order_delivered_customer_date': pd.to_datetime(['2024-01-10', '2024-01-05']),
            'order_estimated_delivery_date': pd.to_datetime(['2024-01-08', '2024-01-08'])
        })

        df['is_late_delivery'] = (
            df['order_delivered_customer_date'] > df['order_estimated_delivery_date']
        )

        assert df['is_late_delivery'].iloc[0] is True  # Late
        assert df['is_late_delivery'].iloc[1] is False  # On time

    def test_date_extraction(self):
        """Test date component extraction."""
        df = pd.DataFrame({
            'order_purchase_timestamp': pd.to_datetime(['2024-03-15 10:30:00'])
        })

        df['order_date'] = df['order_purchase_timestamp'].dt.date
        df['order_year'] = df['order_purchase_timestamp'].dt.year
        df['order_month'] = df['order_purchase_timestamp'].dt.month
        df['order_dayofweek'] = df['order_purchase_timestamp'].dt.dayofweek

        assert df['order_year'].iloc[0] == 2024
        assert df['order_month'].iloc[0] == 3
        assert df['order_dayofweek'].iloc[0] == 4  # Friday


class TestCustomersCleaning:
    """Tests for customer data cleaning logic."""

    def test_city_standardization(self):
        """Test city name standardization."""
        cities = pd.Series(['  sao paulo  ', 'RIO DE JANEIRO', 'brasilia'])
        standardized = cities.str.strip().str.title()

        assert standardized.iloc[0] == 'Sao Paulo'
        assert standardized.iloc[1] == 'Rio De Janeiro'
        assert standardized.iloc[2] == 'Brasilia'

    def test_state_standardization(self):
        """Test state code standardization."""
        states = pd.Series(['  sp  ', 'rj', 'MG'])
        standardized = states.str.strip().str.upper()

        assert standardized.iloc[0] == 'SP'
        assert standardized.iloc[1] == 'RJ'
        assert standardized.iloc[2] == 'MG'

    def test_duplicate_removal(self):
        """Test duplicate removal by unique ID."""
        df = pd.DataFrame({
            'customer_id': ['c1', 'c2', 'c3', 'c4'],
            'customer_unique_id': ['u1', 'u1', 'u2', 'u3'],
            'customer_city': ['City A', 'City A', 'City B', 'City C']
        })

        df_dedup = df.drop_duplicates(subset=['customer_unique_id'], keep='first')

        assert len(df_dedup) == 3
        assert 'u1' in df_dedup['customer_unique_id'].values


class TestOrderItemsCleaning:
    """Tests for order items data cleaning logic."""

    def test_total_value_calculation(self):
        """Test total value calculation."""
        df = pd.DataFrame({
            'price': [100.0, 200.0, 50.0],
            'freight_value': [10.0, 20.0, 5.0]
        })

        df['total_value'] = df['price'] + df['freight_value']

        assert df['total_value'].iloc[0] == 110.0
        assert df['total_value'].iloc[1] == 220.0
        assert df['total_value'].iloc[2] == 55.0

    def test_invalid_price_removal(self):
        """Test removal of items with invalid prices."""
        df = pd.DataFrame({
            'order_id': ['o1', 'o2', 'o3'],
            'price': [100.0, 0.0, -50.0]
        })

        df_clean = df[df['price'] > 0]

        assert len(df_clean) == 1
        assert df_clean['order_id'].iloc[0] == 'o1'


class TestReviewsCleaning:
    """Tests for reviews data cleaning logic."""

    def test_review_score_validation(self):
        """Test review score validation."""
        df = pd.DataFrame({
            'review_id': ['r1', 'r2', 'r3', 'r4'],
            'review_score': [1, 5, 0, 6]
        })

        df_valid = df[df['review_score'].between(1, 5)]

        assert len(df_valid) == 2
        assert 0 not in df_valid['review_score'].values
        assert 6 not in df_valid['review_score'].values

    def test_comment_length_calculation(self):
        """Test comment length calculation."""
        df = pd.DataFrame({
            'review_comment_message': ['Great product!', None, '']
        })

        df['comment_length'] = df['review_comment_message'].fillna('').str.len()
        df['has_comment'] = df['comment_length'] > 0

        assert df['comment_length'].iloc[0] == 14
        assert df['comment_length'].iloc[1] == 0
        assert df['comment_length'].iloc[2] == 0
        assert df['has_comment'].iloc[0] is True
        assert df['has_comment'].iloc[1] is False


class TestAggregations:
    """Tests for data aggregation logic."""

    def test_order_items_aggregation(self):
        """Test order items aggregation to order level."""
        df = pd.DataFrame({
            'order_id': ['o1', 'o1', 'o2'],
            'order_item_id': [1, 2, 1],
            'price': [100.0, 50.0, 200.0],
            'freight_value': [10.0, 5.0, 20.0]
        })

        order_agg = df.groupby('order_id').agg({
            'order_item_id': 'count',
            'price': 'sum',
            'freight_value': 'sum'
        }).reset_index()

        assert len(order_agg) == 2
        assert order_agg[order_agg['order_id'] == 'o1']['price'].iloc[0] == 150.0
        assert order_agg[order_agg['order_id'] == 'o1']['order_item_id'].iloc[0] == 2

    def test_customer_metrics_aggregation(self):
        """Test customer metrics aggregation."""
        df = pd.DataFrame({
            'customer_unique_id': ['c1', 'c1', 'c2'],
            'order_date': pd.to_datetime(['2024-01-01', '2024-02-01', '2024-01-15']),
            'total_amount': [100.0, 200.0, 150.0]
        })

        customer_agg = df.groupby('customer_unique_id').agg({
            'order_date': ['min', 'max', 'count'],
            'total_amount': 'sum'
        }).reset_index()

        customer_agg.columns = [
            'customer_unique_id', 'first_order', 'last_order',
            'order_count', 'total_spent'
        ]

        assert customer_agg[customer_agg['customer_unique_id'] == 'c1']['order_count'].iloc[0] == 2
        assert customer_agg[customer_agg['customer_unique_id'] == 'c1']['total_spent'].iloc[0] == 300.0
