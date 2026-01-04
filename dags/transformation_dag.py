"""
Data Transformation DAG

This DAG handles the transformation of raw staging data into clean,
analytics-ready tables. It performs data quality checks, cleaning,
and builds the fact and dimension tables.

Schedule: Triggered after ingestion_dag completes
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.sensors.external_task import ExternalTaskSensor

# Default arguments for the DAG
default_args = {
    'owner': 'data_team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}


def task_run_quality_checks(**context):
    """Run data quality checks on staging data."""
    from validation.data_quality import run_all_quality_checks

    summary = run_all_quality_checks()

    # Log results
    print(f"Quality Check Results:")
    print(f"  Total checks: {summary['total_checks']}")
    print(f"  Passed: {summary['passed']}")
    print(f"  Failed: {summary['failed']}")
    print(f"  Pass rate: {summary['pass_rate']:.1f}%")

    # Fail if pass rate is too low
    if summary['pass_rate'] < 80:
        failed_checks = summary.get('failed_checks', [])
        raise ValueError(
            f"Quality check pass rate too low ({summary['pass_rate']:.1f}%). "
            f"Failed checks: {failed_checks}"
        )

    return summary


def task_build_fact_orders(**context):
    """Build the fact_orders table."""
    from transformation.builders import build_fact_orders

    rows = build_fact_orders()
    print(f"Built fact_orders with {rows} rows")
    return rows


def task_build_dim_customers(**context):
    """Build the dim_customers table."""
    from transformation.builders import build_dim_customers

    rows = build_dim_customers()
    print(f"Built dim_customers with {rows} rows")
    return rows


def task_build_dim_products(**context):
    """Build the dim_products table."""
    from transformation.builders import build_dim_products

    rows = build_dim_products()
    print(f"Built dim_products with {rows} rows")
    return rows


def task_build_dim_sellers(**context):
    """Build the dim_sellers table."""
    from transformation.builders import build_dim_sellers

    rows = build_dim_sellers()
    print(f"Built dim_sellers with {rows} rows")
    return rows


def task_validate_analytics(**context):
    """Validate the analytics tables after building."""
    from validation.data_quality import DataQualityChecker

    checker = DataQualityChecker(schema='analytics')

    # Check that tables are not empty
    tables = ['fact_orders', 'dim_customers', 'dim_products', 'dim_sellers']

    for table in tables:
        result = checker.check_table_not_empty(table)
        if not result.passed:
            raise ValueError(f"Analytics table {table} is empty!")

    # Check key columns
    checker.check_null_percentage('fact_orders', 'order_id', max_null_percentage=0)
    checker.check_null_percentage('dim_customers', 'customer_unique_id', max_null_percentage=0)

    summary = checker.get_summary()
    print(f"Analytics validation: {summary['passed']}/{summary['total_checks']} passed")

    if summary['failed'] > 0:
        raise ValueError(f"Analytics validation failed: {summary['failed_checks']}")

    return summary


# Define the DAG
with DAG(
    dag_id='transformation_dag',
    default_args=default_args,
    description='Transform staging data into analytics tables',
    schedule_interval=None,  # Triggered after ingestion
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['transformation', 'analytics'],
    doc_md=__doc__
) as dag:

    # Start task
    start = EmptyOperator(task_id='start')

    # Wait for ingestion to complete (optional - can be triggered manually)
    # wait_for_ingestion = ExternalTaskSensor(
    #     task_id='wait_for_ingestion',
    #     external_dag_id='ingestion_dag',
    #     external_task_id='end',
    #     mode='reschedule',
    #     timeout=3600
    # )

    # Data quality checks
    quality_checks = PythonOperator(
        task_id='run_quality_checks',
        python_callable=task_run_quality_checks,
        provide_context=True
    )

    # Build dimension tables (can run in parallel)
    build_dim_customers = PythonOperator(
        task_id='build_dim_customers',
        python_callable=task_build_dim_customers,
        provide_context=True
    )

    build_dim_products = PythonOperator(
        task_id='build_dim_products',
        python_callable=task_build_dim_products,
        provide_context=True
    )

    build_dim_sellers = PythonOperator(
        task_id='build_dim_sellers',
        python_callable=task_build_dim_sellers,
        provide_context=True
    )

    # Build fact table
    build_fact_orders = PythonOperator(
        task_id='build_fact_orders',
        python_callable=task_build_fact_orders,
        provide_context=True
    )

    # Validate analytics tables
    validate_analytics = PythonOperator(
        task_id='validate_analytics',
        python_callable=task_validate_analytics,
        provide_context=True
    )

    # End task
    end = EmptyOperator(task_id='end')

    # Define task dependencies
    start >> quality_checks

    quality_checks >> [
        build_dim_customers,
        build_dim_products,
        build_dim_sellers,
        build_fact_orders
    ]

    [
        build_dim_customers,
        build_dim_products,
        build_dim_sellers,
        build_fact_orders
    ] >> validate_analytics >> end
