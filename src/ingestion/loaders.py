"""
Data ingestion module for loading CSV files into the staging schema.
"""
import logging
import os
import zipfile
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from utils.config import Config
from utils.db import DatabaseConnection

logger = logging.getLogger(__name__)


def download_kaggle_dataset(force: bool = False) -> Path:
    """
    Download the Olist Brazilian E-Commerce dataset from Kaggle.

    Args:
        force: If True, download even if files already exist.

    Returns:
        Path to the directory containing the CSV files.
    """
    config = Config.get_instance()
    raw_dir = config.paths.raw_data_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Check if files already exist
    sample_file = raw_dir / config.CSV_FILES["orders"]
    if sample_file.exists() and not force:
        logger.info("Dataset already exists, skipping download")
        return raw_dir

    # Try to download via Kaggle API
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        logger.info(f"Downloading dataset: {config.KAGGLE_DATASET}")
        api.dataset_download_files(
            config.KAGGLE_DATASET,
            path=str(raw_dir),
            unzip=True
        )
        logger.info(f"Dataset downloaded to {raw_dir}")
        return raw_dir

    except Exception as e:
        logger.warning(f"Kaggle API download failed: {e}")

        # Check if files were manually placed
        if sample_file.exists():
            logger.info("Found manually downloaded files, continuing...")
            return raw_dir

        # No files available - provide clear instructions
        error_msg = (
            f"CSV files not found in {raw_dir}. "
            "Please download the dataset manually:\n"
            "1. Go to: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce\n"
            "2. Download and extract the ZIP file\n"
            f"3. Place all CSV files in: {raw_dir}"
        )
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)


def load_csv_to_staging(
    table_name: str,
    csv_filename: str,
    dtype_mapping: Optional[Dict] = None,
    parse_dates: Optional[list] = None
) -> int:
    """
    Load a single CSV file into the staging schema.

    Args:
        table_name: Name of the target staging table.
        csv_filename: Name of the CSV file.
        dtype_mapping: Optional dictionary of column data types.
        parse_dates: Optional list of columns to parse as dates.

    Returns:
        Number of rows loaded.
    """
    config = Config.get_instance()
    csv_path = config.paths.raw_data_dir / csv_filename

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    logger.info(f"Loading {csv_filename} into staging.{table_name}")

    # Read CSV with optional type specifications
    df = pd.read_csv(
        csv_path,
        dtype=dtype_mapping,
        parse_dates=parse_dates
    )

    # Clean column names (lowercase, replace spaces)
    df.columns = df.columns.str.lower().str.replace(' ', '_')

    # Write to staging
    rows_written = DatabaseConnection.write_dataframe(
        df=df,
        table_name=table_name,
        schema=config.STAGING_SCHEMA,
        if_exists="replace"
    )

    logger.info(f"Loaded {rows_written} rows into staging.{table_name}")
    return rows_written


def load_orders() -> int:
    """Load orders CSV to staging."""
    return load_csv_to_staging(
        table_name="orders",
        csv_filename=Config.CSV_FILES["orders"],
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]
    )


def load_customers() -> int:
    """Load customers CSV to staging."""
    return load_csv_to_staging(
        table_name="customers",
        csv_filename=Config.CSV_FILES["customers"]
    )


def load_products() -> int:
    """Load products CSV to staging."""
    return load_csv_to_staging(
        table_name="products",
        csv_filename=Config.CSV_FILES["products"]
    )


def load_order_items() -> int:
    """Load order items CSV to staging."""
    return load_csv_to_staging(
        table_name="order_items",
        csv_filename=Config.CSV_FILES["order_items"],
        parse_dates=["shipping_limit_date"]
    )


def load_reviews() -> int:
    """Load reviews CSV to staging."""
    return load_csv_to_staging(
        table_name="reviews",
        csv_filename=Config.CSV_FILES["reviews"],
        parse_dates=["review_creation_date", "review_answer_timestamp"]
    )


def load_sellers() -> int:
    """Load sellers CSV to staging."""
    return load_csv_to_staging(
        table_name="sellers",
        csv_filename=Config.CSV_FILES["sellers"]
    )


def load_category_translation() -> int:
    """Load category translation CSV to staging."""
    return load_csv_to_staging(
        table_name="category_translation",
        csv_filename=Config.CSV_FILES["category_translation"]
    )


def load_all_csvs_to_staging() -> Dict[str, int]:
    """
    Load all CSV files into the staging schema.

    Returns:
        Dictionary mapping table names to row counts.
    """
    results = {}

    loaders = [
        ("orders", load_orders),
        ("customers", load_customers),
        ("products", load_products),
        ("order_items", load_order_items),
        ("reviews", load_reviews),
        ("sellers", load_sellers),
        ("category_translation", load_category_translation)
    ]

    for table_name, loader_func in loaders:
        try:
            rows = loader_func()
            results[table_name] = rows
            logger.info(f"Successfully loaded {table_name}: {rows} rows")
        except Exception as e:
            logger.error(f"Failed to load {table_name}: {e}")
            results[table_name] = -1

    return results


def verify_staging_data() -> Dict[str, Dict]:
    """
    Verify that all staging tables have been loaded correctly.

    Returns:
        Dictionary with verification results for each table.
    """
    config = Config.get_instance()
    verification_results = {}

    for table_name in Config.CSV_FILES.keys():
        try:
            row_count = DatabaseConnection.get_row_count(table_name, config.STAGING_SCHEMA)
            exists = DatabaseConnection.table_exists(table_name, config.STAGING_SCHEMA)

            verification_results[table_name] = {
                "exists": exists,
                "row_count": row_count,
                "status": "OK" if exists and row_count > 0 else "ERROR"
            }
        except Exception as e:
            verification_results[table_name] = {
                "exists": False,
                "row_count": 0,
                "status": f"ERROR: {str(e)}"
            }

    return verification_results
