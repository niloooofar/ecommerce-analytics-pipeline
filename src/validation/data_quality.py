"""
Data quality validation module for the E-Commerce Analytics Pipeline.
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd

from utils.config import Config
from utils.db import DatabaseConnection

logger = logging.getLogger(__name__)


@dataclass
class QualityCheckResult:
    """Result of a data quality check."""
    check_name: str
    table_name: str
    passed: bool
    message: str
    details: Dict = field(default_factory=dict)


class DataQualityChecker:
    """
    Data quality checker for validating staging and analytics data.
    """

    def __init__(self, schema: str = "staging"):
        """Initialize checker with target schema."""
        self.schema = schema
        self.results: List[QualityCheckResult] = []

    def check_table_not_empty(self, table_name: str) -> QualityCheckResult:
        """Check that a table is not empty."""
        row_count = DatabaseConnection.get_row_count(table_name, self.schema)
        passed = row_count > 0

        result = QualityCheckResult(
            check_name="table_not_empty",
            table_name=table_name,
            passed=passed,
            message=f"Table has {row_count} rows" if passed else "Table is empty",
            details={"row_count": row_count}
        )
        self.results.append(result)
        return result

    def check_no_duplicates(
        self,
        table_name: str,
        key_columns: List[str]
    ) -> QualityCheckResult:
        """Check for duplicate records based on key columns."""
        key_cols_str = ", ".join(key_columns)
        query = f"""
            SELECT {key_cols_str}, COUNT(*) as cnt
            FROM {self.schema}.{table_name}
            GROUP BY {key_cols_str}
            HAVING COUNT(*) > 1
            LIMIT 10
        """

        duplicates_df = DatabaseConnection.read_sql(query)
        duplicate_count = len(duplicates_df)
        passed = duplicate_count == 0

        result = QualityCheckResult(
            check_name="no_duplicates",
            table_name=table_name,
            passed=passed,
            message=f"No duplicates found" if passed else f"Found {duplicate_count} duplicate key combinations",
            details={
                "key_columns": key_columns,
                "duplicate_count": duplicate_count,
                "sample_duplicates": duplicates_df.to_dict() if not passed else {}
            }
        )
        self.results.append(result)
        return result

    def check_null_percentage(
        self,
        table_name: str,
        column_name: str,
        max_null_percentage: float = 0.0
    ) -> QualityCheckResult:
        """Check that null percentage for a column is below threshold."""
        query = f"""
            SELECT
                COUNT(*) as total_rows,
                SUM(CASE WHEN {column_name} IS NULL THEN 1 ELSE 0 END) as null_count
            FROM {self.schema}.{table_name}
        """

        result_df = DatabaseConnection.read_sql(query)
        total_rows = result_df['total_rows'].iloc[0]
        null_count = result_df['null_count'].iloc[0]

        null_percentage = (null_count / total_rows * 100) if total_rows > 0 else 0
        passed = null_percentage <= max_null_percentage

        result = QualityCheckResult(
            check_name="null_percentage",
            table_name=table_name,
            passed=passed,
            message=f"{column_name}: {null_percentage:.2f}% nulls (threshold: {max_null_percentage}%)",
            details={
                "column": column_name,
                "null_count": int(null_count),
                "total_rows": int(total_rows),
                "null_percentage": null_percentage,
                "threshold": max_null_percentage
            }
        )
        self.results.append(result)
        return result

    def check_referential_integrity(
        self,
        source_table: str,
        source_column: str,
        target_table: str,
        target_column: str
    ) -> QualityCheckResult:
        """Check referential integrity between two tables."""
        query = f"""
            SELECT COUNT(*) as orphan_count
            FROM {self.schema}.{source_table} s
            LEFT JOIN {self.schema}.{target_table} t
                ON s.{source_column} = t.{target_column}
            WHERE t.{target_column} IS NULL
            AND s.{source_column} IS NOT NULL
        """

        result_df = DatabaseConnection.read_sql(query)
        orphan_count = result_df['orphan_count'].iloc[0]
        passed = orphan_count == 0

        result = QualityCheckResult(
            check_name="referential_integrity",
            table_name=f"{source_table}->{target_table}",
            passed=passed,
            message=f"All references valid" if passed else f"Found {orphan_count} orphan records",
            details={
                "source_table": source_table,
                "source_column": source_column,
                "target_table": target_table,
                "target_column": target_column,
                "orphan_count": int(orphan_count)
            }
        )
        self.results.append(result)
        return result

    def check_value_range(
        self,
        table_name: str,
        column_name: str,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None
    ) -> QualityCheckResult:
        """Check that values in a column are within expected range."""
        query = f"""
            SELECT
                MIN({column_name}) as min_val,
                MAX({column_name}) as max_val,
                COUNT(*) as total_count
            FROM {self.schema}.{table_name}
            WHERE {column_name} IS NOT NULL
        """

        result_df = DatabaseConnection.read_sql(query)
        actual_min = result_df['min_val'].iloc[0]
        actual_max = result_df['max_val'].iloc[0]

        passed = True
        messages = []

        if min_value is not None and actual_min < min_value:
            passed = False
            messages.append(f"Min value {actual_min} is below threshold {min_value}")

        if max_value is not None and actual_max > max_value:
            passed = False
            messages.append(f"Max value {actual_max} exceeds threshold {max_value}")

        if passed:
            messages.append(f"Values in range [{actual_min}, {actual_max}]")

        result = QualityCheckResult(
            check_name="value_range",
            table_name=table_name,
            passed=passed,
            message="; ".join(messages),
            details={
                "column": column_name,
                "actual_min": float(actual_min) if actual_min else None,
                "actual_max": float(actual_max) if actual_max else None,
                "expected_min": min_value,
                "expected_max": max_value
            }
        )
        self.results.append(result)
        return result

    def get_summary(self) -> Dict:
        """Get summary of all quality check results."""
        total_checks = len(self.results)
        passed_checks = sum(1 for r in self.results if r.passed)
        failed_checks = total_checks - passed_checks

        return {
            "total_checks": total_checks,
            "passed": passed_checks,
            "failed": failed_checks,
            "pass_rate": (passed_checks / total_checks * 100) if total_checks > 0 else 0,
            "failed_checks": [
                {"check": r.check_name, "table": r.table_name, "message": r.message}
                for r in self.results if not r.passed
            ]
        }


def check_nulls(table_name: str, columns: List[str], schema: str = "staging") -> List[QualityCheckResult]:
    """Check null percentages for specified columns."""
    checker = DataQualityChecker(schema)
    results = []

    for column in columns:
        result = checker.check_null_percentage(table_name, column, max_null_percentage=5.0)
        results.append(result)

    return results


def check_duplicates(
    table_name: str,
    key_columns: List[str],
    schema: str = "staging"
) -> QualityCheckResult:
    """Check for duplicates in a table."""
    checker = DataQualityChecker(schema)
    return checker.check_no_duplicates(table_name, key_columns)


def check_data_types(df: pd.DataFrame, expected_types: Dict[str, str]) -> Dict[str, bool]:
    """Check that DataFrame columns have expected data types."""
    results = {}

    for column, expected_type in expected_types.items():
        if column not in df.columns:
            results[column] = False
            continue

        actual_type = str(df[column].dtype)

        # Simple type matching
        if expected_type == "numeric":
            results[column] = pd.api.types.is_numeric_dtype(df[column])
        elif expected_type == "datetime":
            results[column] = pd.api.types.is_datetime64_any_dtype(df[column])
        elif expected_type == "string":
            results[column] = df[column].dtype == "object" or pd.api.types.is_string_dtype(df[column])
        else:
            results[column] = actual_type == expected_type

    return results


def run_all_quality_checks() -> Dict:
    """
    Run comprehensive quality checks on staging data.

    Returns:
        Dictionary with all quality check results.
    """
    config = Config.get_instance()
    checker = DataQualityChecker(config.STAGING_SCHEMA)

    logger.info("Running data quality checks on staging tables...")

    # Check tables are not empty
    tables = ["orders", "customers", "products", "order_items", "reviews", "sellers"]
    for table in tables:
        checker.check_table_not_empty(table)

    # Check for duplicates
    checker.check_no_duplicates("orders", ["order_id"])
    checker.check_no_duplicates("customers", ["customer_id"])
    checker.check_no_duplicates("products", ["product_id"])
    checker.check_no_duplicates("sellers", ["seller_id"])

    # Check critical columns for nulls
    checker.check_null_percentage("orders", "order_id", max_null_percentage=0)
    checker.check_null_percentage("orders", "customer_id", max_null_percentage=0)
    checker.check_null_percentage("order_items", "order_id", max_null_percentage=0)
    checker.check_null_percentage("order_items", "product_id", max_null_percentage=0)

    # Check value ranges
    checker.check_value_range("reviews", "review_score", min_value=1, max_value=5)
    checker.check_value_range("order_items", "price", min_value=0)
    checker.check_value_range("order_items", "freight_value", min_value=0)

    # Check referential integrity
    checker.check_referential_integrity("orders", "customer_id", "customers", "customer_id")
    checker.check_referential_integrity("order_items", "order_id", "orders", "order_id")
    checker.check_referential_integrity("order_items", "product_id", "products", "product_id")
    checker.check_referential_integrity("reviews", "order_id", "orders", "order_id")

    summary = checker.get_summary()
    logger.info(f"Quality checks completed: {summary['passed']}/{summary['total_checks']} passed")

    return summary
