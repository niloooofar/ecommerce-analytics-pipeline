"""
Data cleaning functions for the E-Commerce Analytics Pipeline.
"""
import logging
from typing import Optional

import pandas as pd
import numpy as np

from utils.db import get_staging_data

logger = logging.getLogger(__name__)


def clean_orders() -> pd.DataFrame:
    """
    Clean and prepare orders data.

    Returns:
        Cleaned orders DataFrame.
    """
    logger.info("Cleaning orders data...")

    df = get_staging_data("orders")

    # Convert timestamps
    timestamp_cols = [
        'order_purchase_timestamp',
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'order_estimated_delivery_date'
    ]

    for col in timestamp_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

    # Calculate delivery days
    df['delivery_days'] = (
        df['order_delivered_customer_date'] - df['order_purchase_timestamp']
    ).dt.days

    # Calculate estimated delivery days
    df['estimated_delivery_days'] = (
        df['order_estimated_delivery_date'] - df['order_purchase_timestamp']
    ).dt.days

    # Flag late deliveries
    df['is_late_delivery'] = (
        df['order_delivered_customer_date'] > df['order_estimated_delivery_date']
    )

    # Extract date components
    df['order_date'] = df['order_purchase_timestamp'].dt.date
    df['order_year'] = df['order_purchase_timestamp'].dt.year
    df['order_month'] = df['order_purchase_timestamp'].dt.month
    df['order_dayofweek'] = df['order_purchase_timestamp'].dt.dayofweek

    # Filter to only delivered orders for analysis (optional, can include all)
    # df = df[df['order_status'] == 'delivered']

    logger.info(f"Cleaned orders: {len(df)} rows")
    return df


def clean_customers() -> pd.DataFrame:
    """
    Clean and prepare customers data.

    Returns:
        Cleaned customers DataFrame.
    """
    logger.info("Cleaning customers data...")

    df = get_staging_data("customers")

    # Standardize city names (title case)
    df['customer_city'] = df['customer_city'].str.strip().str.title()

    # Standardize state codes (uppercase)
    df['customer_state'] = df['customer_state'].str.strip().str.upper()

    # Remove any duplicates based on customer_unique_id
    df = df.drop_duplicates(subset=['customer_unique_id'], keep='first')

    logger.info(f"Cleaned customers: {len(df)} unique customers")
    return df


def clean_products() -> pd.DataFrame:
    """
    Clean and prepare products data.

    Returns:
        Cleaned products DataFrame.
    """
    logger.info("Cleaning products data...")

    df = get_staging_data("products")

    # Get category translations
    try:
        translations = get_staging_data("category_translation")
        df = df.merge(
            translations,
            on='product_category_name',
            how='left'
        )
    except Exception as e:
        logger.warning(f"Could not load category translations: {e}")
        df['product_category_name_english'] = df['product_category_name']

    # Fill missing category names
    df['product_category_name'] = df['product_category_name'].fillna('unknown')
    df['product_category_name_english'] = df['product_category_name_english'].fillna(
        df['product_category_name']
    )

    # Calculate product volume (for shipping analysis)
    df['product_volume_cm3'] = (
        df['product_length_cm'].fillna(0) *
        df['product_height_cm'].fillna(0) *
        df['product_width_cm'].fillna(0)
    )

    logger.info(f"Cleaned products: {len(df)} products")
    return df


def clean_order_items() -> pd.DataFrame:
    """
    Clean and prepare order items data.

    Returns:
        Cleaned order items DataFrame.
    """
    logger.info("Cleaning order items data...")

    df = get_staging_data("order_items")

    # Convert shipping limit date
    df['shipping_limit_date'] = pd.to_datetime(df['shipping_limit_date'], errors='coerce')

    # Ensure price and freight are numeric
    df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0)
    df['freight_value'] = pd.to_numeric(df['freight_value'], errors='coerce').fillna(0)

    # Calculate total item value
    df['total_value'] = df['price'] + df['freight_value']

    # Remove items with invalid prices
    df = df[df['price'] > 0]

    logger.info(f"Cleaned order items: {len(df)} items")
    return df


def clean_reviews() -> pd.DataFrame:
    """
    Clean and prepare reviews data.

    Returns:
        Cleaned reviews DataFrame.
    """
    logger.info("Cleaning reviews data...")

    df = get_staging_data("reviews")

    # Convert timestamps
    df['review_creation_date'] = pd.to_datetime(df['review_creation_date'], errors='coerce')
    df['review_answer_timestamp'] = pd.to_datetime(df['review_answer_timestamp'], errors='coerce')

    # Ensure review score is valid
    df['review_score'] = pd.to_numeric(df['review_score'], errors='coerce')
    df = df[df['review_score'].between(1, 5)]

    # Calculate comment length
    df['comment_length'] = df['review_comment_message'].fillna('').str.len()
    df['has_comment'] = df['comment_length'] > 0

    # Keep only one review per order (the most recent)
    df = df.sort_values('review_creation_date', ascending=False)
    df = df.drop_duplicates(subset=['order_id'], keep='first')

    logger.info(f"Cleaned reviews: {len(df)} reviews")
    return df


def clean_sellers() -> pd.DataFrame:
    """
    Clean and prepare sellers data.

    Returns:
        Cleaned sellers DataFrame.
    """
    logger.info("Cleaning sellers data...")

    df = get_staging_data("sellers")

    # Standardize city names
    df['seller_city'] = df['seller_city'].str.strip().str.title()

    # Standardize state codes
    df['seller_state'] = df['seller_state'].str.strip().str.upper()

    logger.info(f"Cleaned sellers: {len(df)} sellers")
    return df


def merge_order_data() -> pd.DataFrame:
    """
    Merge all order-related data into a single denormalized DataFrame.

    Returns:
        Merged DataFrame with orders, items, customers, reviews, and products.
    """
    logger.info("Merging order data...")

    # Load and clean data
    orders = clean_orders()
    customers = clean_customers()
    order_items = clean_order_items()
    reviews = clean_reviews()
    products = clean_products()

    # Aggregate order items to order level
    order_items_agg = order_items.groupby('order_id').agg({
        'order_item_id': 'count',
        'price': 'sum',
        'freight_value': 'sum',
        'product_id': 'first',  # Keep first product for category
        'seller_id': 'first'    # Keep first seller
    }).reset_index()

    order_items_agg.columns = [
        'order_id', 'total_items', 'total_amount', 'total_freight',
        'product_id', 'seller_id'
    ]

    # Merge orders with customers
    df = orders.merge(
        customers[['customer_id', 'customer_unique_id', 'customer_city', 'customer_state']],
        on='customer_id',
        how='left'
    )

    # Merge with order items aggregate
    df = df.merge(order_items_agg, on='order_id', how='left')

    # Merge with reviews
    df = df.merge(
        reviews[['order_id', 'review_score', 'comment_length']],
        on='order_id',
        how='left'
    )

    # Merge with products to get category
    df = df.merge(
        products[['product_id', 'product_category_name_english']],
        on='product_id',
        how='left'
    )
    df = df.rename(columns={'product_category_name_english': 'product_category'})

    # Fill missing values
    df['review_score'] = df['review_score'].fillna(0)
    df['comment_length'] = df['comment_length'].fillna(0)
    df['total_items'] = df['total_items'].fillna(0)
    df['total_amount'] = df['total_amount'].fillna(0)
    df['total_freight'] = df['total_freight'].fillna(0)
    df['product_category'] = df['product_category'].fillna('unknown')

    logger.info(f"Merged order data: {len(df)} rows")
    return df
