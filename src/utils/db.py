"""
Database connection utilities for the E-Commerce Analytics Pipeline.
"""
import logging
from contextlib import contextmanager
from typing import Generator, Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from .config import Config

logger = logging.getLogger(__name__)


class DatabaseConnection:
    """Database connection manager with connection pooling."""

    _engine: Optional[Engine] = None

    @classmethod
    def get_engine(cls) -> Engine:
        """Get or create database engine with connection pooling."""
        if cls._engine is None:
            config = Config.get_instance()
            cls._engine = create_engine(
                config.db.connection_string,
                pool_size=5,
                max_overflow=10,
                pool_pre_ping=True
            )
            logger.info(f"Created database engine for {config.db.host}:{config.db.port}")
        return cls._engine

    @classmethod
    @contextmanager
    def get_connection(cls) -> Generator:
        """Get a database connection from the pool."""
        engine = cls.get_engine()
        connection = engine.connect()
        try:
            yield connection
        finally:
            connection.close()

    @classmethod
    def execute_query(cls, query: str, params: Optional[dict] = None) -> None:
        """Execute a query without returning results."""
        engine = cls.get_engine()
        with engine.begin() as conn:
            conn.execute(text(query), params or {})
            logger.debug(f"Executed query: {query[:100]}...")

    @classmethod
    def read_sql(cls, query: str, params: Optional[dict] = None) -> pd.DataFrame:
        """Execute a query and return results as DataFrame."""
        engine = cls.get_engine()
        df = pd.read_sql(text(query), engine, params=params)
        logger.debug(f"Read {len(df)} rows from query: {query[:100]}...")
        return df

    @classmethod
    def write_dataframe(
        cls,
        df: pd.DataFrame,
        table_name: str,
        schema: str,
        if_exists: str = "replace",
        index: bool = False
    ) -> int:
        """Write DataFrame to database table."""
        engine = cls.get_engine()
        rows = df.to_sql(
            table_name,
            engine,
            schema=schema,
            if_exists=if_exists,
            index=index,
            method="multi",
            chunksize=1000
        )
        logger.info(f"Wrote {len(df)} rows to {schema}.{table_name}")
        return len(df)

    @classmethod
    def table_exists(cls, table_name: str, schema: str) -> bool:
        """Check if a table exists in the database."""
        query = """
            SELECT EXISTS (
                SELECT FROM information_schema.tables
                WHERE table_schema = :schema
                AND table_name = :table
            )
        """
        with cls.get_connection() as conn:
            result = conn.execute(text(query), {"schema": schema, "table": table_name})
            return result.scalar()

    @classmethod
    def get_row_count(cls, table_name: str, schema: str) -> int:
        """Get the row count of a table."""
        query = f"SELECT COUNT(*) FROM {schema}.{table_name}"
        with cls.get_connection() as conn:
            result = conn.execute(text(query))
            return result.scalar()

    @classmethod
    def truncate_table(cls, table_name: str, schema: str) -> None:
        """Truncate a table."""
        query = f"TRUNCATE TABLE {schema}.{table_name} CASCADE"
        cls.execute_query(query)
        logger.info(f"Truncated table {schema}.{table_name}")


def get_staging_data(table_name: str) -> pd.DataFrame:
    """Convenience function to get data from staging schema."""
    config = Config.get_instance()
    query = f"SELECT * FROM {config.STAGING_SCHEMA}.{table_name}"
    return DatabaseConnection.read_sql(query)


def get_analytics_data(table_name: str) -> pd.DataFrame:
    """Convenience function to get data from analytics schema."""
    config = Config.get_instance()
    query = f"SELECT * FROM {config.ANALYTICS_SCHEMA}.{table_name}"
    return DatabaseConnection.read_sql(query)


def get_results_data(table_name: str) -> pd.DataFrame:
    """Convenience function to get data from results schema."""
    config = Config.get_instance()
    query = f"SELECT * FROM {config.RESULTS_SCHEMA}.{table_name}"
    return DatabaseConnection.read_sql(query)
