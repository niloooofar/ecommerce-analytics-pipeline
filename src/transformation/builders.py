"""
Analytics table builders for the E-Commerce Analytics Pipeline.
"""
import logging
from typing import Dict

import pandas as pd
import numpy as np

from utils.config import Config
from utils.db import DatabaseConnection, get_staging_data
from .cleaners import (
    clean_orders,
    clean_customers,
    clean_order_items,
    clean_reviews,
    clean_products,
    clean_sellers,
    merge_order_data
)

logger = logging.getLogger(__name__)


def build_fact_orders() -> int:
    """
    Build the fact_orders table in the analytics schema.

    Returns:
        Number of rows inserted.
    """
    logger.info("Building fact_orders table...")
    config = Config.get_instance()

    # Get merged order data
    df = merge_order_data()

    # Select columns for fact table
    fact_orders = df[[
        'order_id',
        'customer_id',
        'customer_unique_id',
        'order_status',
        'order_date',
        'order_purchase_timestamp',
        'order_delivered_customer_date',
        'order_estimated_delivery_date',
        'delivery_days',
        'estimated_delivery_days',
        'is_late_delivery',
        'total_items',
        'total_amount',
        'total_freight',
        'review_score',
        'comment_length',
        'seller_id',
        'product_category',
        'customer_city',
        'customer_state'
    ]].copy()

    # Rename columns for fact table
    fact_orders = fact_orders.rename(columns={
        'order_purchase_timestamp': 'order_timestamp',
        'order_delivered_customer_date': 'delivery_date',
        'order_estimated_delivery_date': 'estimated_delivery_date',
        'comment_length': 'review_comment_length'
    })

    # Convert date columns
    fact_orders['order_date'] = pd.to_datetime(fact_orders['order_date'])
    fact_orders['delivery_date'] = pd.to_datetime(fact_orders['delivery_date'])
    fact_orders['estimated_delivery_date'] = pd.to_datetime(fact_orders['estimated_delivery_date'])

    # Write to analytics schema
    rows = DatabaseConnection.write_dataframe(
        df=fact_orders,
        table_name="fact_orders",
        schema=config.ANALYTICS_SCHEMA,
        if_exists="replace"
    )

    logger.info(f"Built fact_orders: {rows} rows")
    return rows


def build_dim_customers() -> int:
    """
    Build the dim_customers table in the analytics schema.

    Returns:
        Number of rows inserted.
    """
    logger.info("Building dim_customers table...")
    config = Config.get_instance()

    # Get merged order data
    df = merge_order_data()

    # Filter to delivered orders for customer metrics
    delivered = df[df['order_status'] == 'delivered'].copy()

    # Aggregate by customer
    customer_metrics = delivered.groupby('customer_unique_id').agg({
        'customer_city': 'first',
        'customer_state': 'first',
        'order_date': ['min', 'max', 'count'],
        'total_amount': 'sum',
        'review_score': 'mean',
        'delivery_days': 'mean',
        'is_late_delivery': 'sum'
    }).reset_index()

    # Flatten column names
    customer_metrics.columns = [
        'customer_unique_id',
        'customer_city',
        'customer_state',
        'first_order_date',
        'last_order_date',
        'order_count',
        'total_spent',
        'avg_review_given',
        'avg_delivery_days',
        'total_late_deliveries'
    ]

    # Calculate average order value
    customer_metrics['avg_order_value'] = (
        customer_metrics['total_spent'] / customer_metrics['order_count']
    ).round(2)

    # Round float columns
    customer_metrics['avg_review_given'] = customer_metrics['avg_review_given'].round(2)
    customer_metrics['avg_delivery_days'] = customer_metrics['avg_delivery_days'].round(1)
    customer_metrics['total_spent'] = customer_metrics['total_spent'].round(2)

    # Convert dates
    customer_metrics['first_order_date'] = pd.to_datetime(customer_metrics['first_order_date'])
    customer_metrics['last_order_date'] = pd.to_datetime(customer_metrics['last_order_date'])

    # Write to analytics schema
    rows = DatabaseConnection.write_dataframe(
        df=customer_metrics,
        table_name="dim_customers",
        schema=config.ANALYTICS_SCHEMA,
        if_exists="replace"
    )

    logger.info(f"Built dim_customers: {rows} rows")
    return rows


def build_dim_products() -> int:
    """
    Build the dim_products table in the analytics schema.

    Returns:
        Number of rows inserted.
    """
    logger.info("Building dim_products table...")
    config = Config.get_instance()

    # Get clean data
    products = clean_products()
    order_items = clean_order_items()
    reviews = clean_reviews()

    # Merge order items with orders to get review scores
    orders = clean_orders()
    order_items_with_reviews = order_items.merge(
        reviews[['order_id', 'review_score']],
        on='order_id',
        how='left'
    )

    # Aggregate metrics by product
    product_metrics = order_items_with_reviews.groupby('product_id').agg({
        'order_item_id': 'count',
        'price': ['mean', 'sum'],
        'freight_value': 'mean',
        'review_score': 'mean'
    }).reset_index()

    # Flatten column names
    product_metrics.columns = [
        'product_id',
        'total_quantity_sold',
        'avg_price',
        'total_revenue',
        'avg_freight_value',
        'avg_review_score'
    ]

    # Merge with product details
    dim_products = products[['product_id', 'product_category_name', 'product_category_name_english']].merge(
        product_metrics,
        on='product_id',
        how='left'
    )

    # Rename columns
    dim_products = dim_products.rename(columns={
        'product_category_name': 'category_name',
        'product_category_name_english': 'category_name_english'
    })

    # Fill missing values
    dim_products['total_quantity_sold'] = dim_products['total_quantity_sold'].fillna(0).astype(int)
    dim_products['total_revenue'] = dim_products['total_revenue'].fillna(0).round(2)
    dim_products['avg_price'] = dim_products['avg_price'].fillna(0).round(2)
    dim_products['avg_freight_value'] = dim_products['avg_freight_value'].fillna(0).round(2)
    dim_products['avg_review_score'] = dim_products['avg_review_score'].round(2)

    # Write to analytics schema
    rows = DatabaseConnection.write_dataframe(
        df=dim_products,
        table_name="dim_products",
        schema=config.ANALYTICS_SCHEMA,
        if_exists="replace"
    )

    logger.info(f"Built dim_products: {rows} rows")
    return rows


def build_dim_sellers() -> int:
    """
    Build the dim_sellers table in the analytics schema.

    Returns:
        Number of rows inserted.
    """
    logger.info("Building dim_sellers table...")
    config = Config.get_instance()

    # Get clean data
    sellers = clean_sellers()
    order_items = clean_order_items()
    orders = clean_orders()
    reviews = clean_reviews()

    # Merge order items with orders
    items_with_orders = order_items.merge(
        orders[['order_id', 'delivery_days', 'order_status']],
        on='order_id',
        how='left'
    )

    # Merge with reviews
    items_with_reviews = items_with_orders.merge(
        reviews[['order_id', 'review_score']],
        on='order_id',
        how='left'
    )

    # Filter to delivered orders
    delivered = items_with_reviews[items_with_reviews['order_status'] == 'delivered']

    # Aggregate by seller
    seller_metrics = delivered.groupby('seller_id').agg({
        'order_id': 'nunique',
        'total_value': 'sum',
        'review_score': 'mean',
        'delivery_days': 'mean'
    }).reset_index()

    seller_metrics.columns = [
        'seller_id',
        'total_orders',
        'total_revenue',
        'avg_review_score',
        'avg_delivery_days'
    ]

    # Merge with seller details
    dim_sellers = sellers.merge(
        seller_metrics,
        on='seller_id',
        how='left'
    )

    # Fill missing values
    dim_sellers['total_orders'] = dim_sellers['total_orders'].fillna(0).astype(int)
    dim_sellers['total_revenue'] = dim_sellers['total_revenue'].fillna(0).round(2)
    dim_sellers['avg_review_score'] = dim_sellers['avg_review_score'].round(2)
    dim_sellers['avg_delivery_days'] = dim_sellers['avg_delivery_days'].round(1)

    # Write to analytics schema
    rows = DatabaseConnection.write_dataframe(
        df=dim_sellers,
        table_name="dim_sellers",
        schema=config.ANALYTICS_SCHEMA,
        if_exists="replace"
    )

    logger.info(f"Built dim_sellers: {rows} rows")
    return rows


def build_all_analytics_tables() -> Dict[str, int]:
    """
    Build all analytics tables.

    Returns:
        Dictionary mapping table names to row counts.
    """
    logger.info("Building all analytics tables...")

    results = {}

    builders = [
        ("fact_orders", build_fact_orders),
        ("dim_customers", build_dim_customers),
        ("dim_products", build_dim_products),
        ("dim_sellers", build_dim_sellers)
    ]

    for table_name, builder_func in builders:
        try:
            rows = builder_func()
            results[table_name] = rows
            logger.info(f"Successfully built {table_name}: {rows} rows")
        except Exception as e:
            logger.error(f"Failed to build {table_name}: {e}")
            results[table_name] = -1
            raise

    logger.info(f"Completed building analytics tables: {results}")
    return results
