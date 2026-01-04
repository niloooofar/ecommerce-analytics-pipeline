"""
Configuration management for the E-Commerce Analytics Pipeline.
"""
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DatabaseConfig:
    """Database connection configuration."""
    host: str
    port: int
    database: str
    user: str
    password: str

    @property
    def connection_string(self) -> str:
        """Return SQLAlchemy connection string."""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


@dataclass
class PathConfig:
    """Path configuration for data and reports."""
    base_dir: Path
    data_dir: Path
    raw_data_dir: Path
    reports_dir: Path

    @classmethod
    def from_base(cls, base_dir: str = "/opt/airflow") -> "PathConfig":
        """Create PathConfig from base directory."""
        base = Path(base_dir)
        return cls(
            base_dir=base,
            data_dir=base / "data",
            raw_data_dir=base / "data" / "raw",
            reports_dir=base / "reports"
        )


class Config:
    """Main configuration class for the pipeline."""

    # Kaggle dataset information
    KAGGLE_DATASET = "olistbr/brazilian-ecommerce"

    # CSV file names from the Olist dataset
    CSV_FILES = {
        "orders": "olist_orders_dataset.csv",
        "customers": "olist_customers_dataset.csv",
        "products": "olist_products_dataset.csv",
        "order_items": "olist_order_items_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "category_translation": "product_category_name_translation.csv"
    }

    # Database schemas
    STAGING_SCHEMA = "staging"
    ANALYTICS_SCHEMA = "analytics"
    RESULTS_SCHEMA = "results"

    # RFM Configuration
    RFM_SEGMENTS = {
        "Champions": {"r": [4, 5], "f": [4, 5], "m": [4, 5]},
        "Loyal Customers": {"r": [3, 5], "f": [3, 5], "m": [3, 5]},
        "Potential Loyalist": {"r": [3, 5], "f": [1, 3], "m": [1, 3]},
        "New Customers": {"r": [4, 5], "f": [1, 1], "m": [1, 1]},
        "Promising": {"r": [3, 4], "f": [1, 1], "m": [1, 1]},
        "Need Attention": {"r": [2, 3], "f": [2, 3], "m": [2, 3]},
        "About to Sleep": {"r": [2, 3], "f": [1, 2], "m": [1, 2]},
        "At Risk": {"r": [1, 2], "f": [3, 5], "m": [3, 5]},
        "Can't Lose Them": {"r": [1, 2], "f": [4, 5], "m": [4, 5]},
        "Hibernating": {"r": [1, 2], "f": [1, 2], "m": [1, 2]},
        "Lost": {"r": [1, 1], "f": [1, 1], "m": [1, 1]}
    }

    # Churn Configuration
    CHURN_THRESHOLD_DAYS = 90  # Days since last order to consider churned

    # Clustering Configuration
    DEFAULT_N_CLUSTERS = 5

    # Statistical Testing
    ALPHA = 0.05  # Significance level

    def __init__(self):
        """Initialize configuration from environment variables."""
        self.db = DatabaseConfig(
            host=os.getenv("APP_DB_HOST", "localhost"),
            port=int(os.getenv("APP_DB_PORT", "15433")),
            database=os.getenv("APP_DB_NAME", "ecommerce"),
            user=os.getenv("APP_DB_USER", "ecommerce_user"),
            password=os.getenv("APP_DB_PASSWORD", "ecommerce_pass")
        )
        self.paths = PathConfig.from_base(os.getenv("AIRFLOW_HOME", "/opt/airflow"))

    @classmethod
    def get_instance(cls) -> "Config":
        """Get singleton instance of Config."""
        if not hasattr(cls, '_instance'):
            cls._instance = cls()
        return cls._instance
