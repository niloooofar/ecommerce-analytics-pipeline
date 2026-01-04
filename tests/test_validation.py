"""
Tests for data validation module.
"""
import pytest
import pandas as pd
import numpy as np

# Add src to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from validation.data_quality import (
    QualityCheckResult,
    DataQualityChecker,
    check_data_types
)


class TestQualityCheckResult:
    """Tests for QualityCheckResult dataclass."""

    def test_create_passed_result(self):
        """Test creating a passed quality check result."""
        result = QualityCheckResult(
            check_name="test_check",
            table_name="test_table",
            passed=True,
            message="Check passed",
            details={"rows": 100}
        )

        assert result.passed is True
        assert result.check_name == "test_check"
        assert result.table_name == "test_table"
        assert result.details["rows"] == 100

    def test_create_failed_result(self):
        """Test creating a failed quality check result."""
        result = QualityCheckResult(
            check_name="test_check",
            table_name="test_table",
            passed=False,
            message="Check failed",
            details={"error": "Missing values"}
        )

        assert result.passed is False
        assert "failed" in result.message.lower()


class TestCheckDataTypes:
    """Tests for check_data_types function."""

    def test_numeric_type_check(self):
        """Test checking numeric data types."""
        df = pd.DataFrame({
            'id': [1, 2, 3],
            'value': [1.5, 2.5, 3.5],
            'name': ['a', 'b', 'c']
        })

        expected = {
            'id': 'numeric',
            'value': 'numeric',
            'name': 'string'
        }

        results = check_data_types(df, expected)

        assert results['id'] is True
        assert results['value'] is True
        assert results['name'] is True

    def test_datetime_type_check(self):
        """Test checking datetime data types."""
        df = pd.DataFrame({
            'date': pd.to_datetime(['2024-01-01', '2024-01-02']),
            'value': [1, 2]
        })

        expected = {
            'date': 'datetime',
            'value': 'numeric'
        }

        results = check_data_types(df, expected)

        assert results['date'] is True
        assert results['value'] is True

    def test_missing_column(self):
        """Test handling missing columns."""
        df = pd.DataFrame({
            'id': [1, 2, 3]
        })

        expected = {
            'id': 'numeric',
            'missing_col': 'string'
        }

        results = check_data_types(df, expected)

        assert results['id'] is True
        assert results['missing_col'] is False


class TestDataQualityChecker:
    """Tests for DataQualityChecker class (unit tests without DB)."""

    def test_checker_initialization(self):
        """Test checker initialization."""
        checker = DataQualityChecker(schema="test_schema")

        assert checker.schema == "test_schema"
        assert len(checker.results) == 0

    def test_get_summary_empty(self):
        """Test getting summary with no results."""
        checker = DataQualityChecker()
        summary = checker.get_summary()

        assert summary['total_checks'] == 0
        assert summary['passed'] == 0
        assert summary['failed'] == 0

    def test_get_summary_with_results(self):
        """Test getting summary with mixed results."""
        checker = DataQualityChecker()

        # Add some mock results
        checker.results.append(QualityCheckResult(
            check_name="check1", table_name="table1",
            passed=True, message="OK"
        ))
        checker.results.append(QualityCheckResult(
            check_name="check2", table_name="table1",
            passed=True, message="OK"
        ))
        checker.results.append(QualityCheckResult(
            check_name="check3", table_name="table1",
            passed=False, message="Failed"
        ))

        summary = checker.get_summary()

        assert summary['total_checks'] == 3
        assert summary['passed'] == 2
        assert summary['failed'] == 1
        assert summary['pass_rate'] == pytest.approx(66.67, rel=0.1)
        assert len(summary['failed_checks']) == 1


class TestDataValidationEdgeCases:
    """Tests for edge cases in data validation."""

    def test_empty_dataframe_type_check(self):
        """Test type checking on empty DataFrame."""
        df = pd.DataFrame({'col1': pd.Series([], dtype=float)})

        expected = {'col1': 'numeric'}
        results = check_data_types(df, expected)

        assert results['col1'] is True

    def test_mixed_types_in_column(self):
        """Test handling mixed types in a column."""
        # Pandas will coerce to object type
        df = pd.DataFrame({
            'mixed': [1, 'two', 3.0]
        })

        expected = {'mixed': 'numeric'}
        results = check_data_types(df, expected)

        # Should fail because column has mixed types
        assert results['mixed'] is False

    def test_null_handling_in_numeric(self):
        """Test that nulls don't affect numeric type detection."""
        df = pd.DataFrame({
            'value': [1.0, 2.0, np.nan, 4.0]
        })

        expected = {'value': 'numeric'}
        results = check_data_types(df, expected)

        assert results['value'] is True
