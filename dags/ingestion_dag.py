"""
Data Ingestion DAG

This DAG handles the initial data loading from CSV files into the staging schema.
It downloads the Kaggle dataset (if needed) and loads all CSV files.

Schedule: Manual trigger (or can be scheduled for periodic refresh)
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator

# Default arguments for the DAG
default_args = {
    'owner': 'data_team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}


def task_download_dataset(**context):
    """Download the Kaggle dataset if not already present."""
    from ingestion.loaders import download_kaggle_dataset

    raw_dir = download_kaggle_dataset(force=False)
    return str(raw_dir)


def task_load_orders(**context):
    """Load orders data to staging."""
    from ingestion.loaders import load_orders

    rows = load_orders()
    return rows


def task_load_customers(**context):
    """Load customers data to staging."""
    from ingestion.loaders import load_customers

    rows = load_customers()
    return rows


def task_load_products(**context):
    """Load products data to staging."""
    from ingestion.loaders import load_products

    rows = load_products()
    return rows


def task_load_order_items(**context):
    """Load order items data to staging."""
    from ingestion.loaders import load_order_items

    rows = load_order_items()
    return rows


def task_load_reviews(**context):
    """Load reviews data to staging."""
    from ingestion.loaders import load_reviews

    rows = load_reviews()
    return rows


def task_load_sellers(**context):
    """Load sellers data to staging."""
    from ingestion.loaders import load_sellers

    rows = load_sellers()
    return rows


def task_load_category_translation(**context):
    """Load category translation data to staging."""
    from ingestion.loaders import load_category_translation

    rows = load_category_translation()
    return rows


def task_verify_staging(**context):
    """Verify that all staging tables have been loaded."""
    from ingestion.loaders import verify_staging_data

    results = verify_staging_data()

    # Check for errors
    errors = [
        f"{table}: {info['status']}"
        for table, info in results.items()
        if info['status'] != 'OK'
    ]

    if errors:
        raise ValueError(f"Staging verification failed: {errors}")

    # Log success
    total_rows = sum(info['row_count'] for info in results.values())
    print(f"Staging verification passed. Total rows: {total_rows}")

    return results


# Define the DAG
with DAG(
    dag_id='ingestion_dag',
    default_args=default_args,
    description='Load CSV data into staging schema',
    schedule_interval=None,  # Manual trigger
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['ingestion', 'staging'],
    doc_md=__doc__
) as dag:

    # Start task
    start = EmptyOperator(task_id='start')

    # Download dataset
    download_data = PythonOperator(
        task_id='download_dataset',
        python_callable=task_download_dataset,
        provide_context=True
    )

    # Load tasks (can run in parallel)
    load_orders = PythonOperator(
        task_id='load_orders',
        python_callable=task_load_orders,
        provide_context=True
    )

    load_customers = PythonOperator(
        task_id='load_customers',
        python_callable=task_load_customers,
        provide_context=True
    )

    load_products = PythonOperator(
        task_id='load_products',
        python_callable=task_load_products,
        provide_context=True
    )

    load_order_items = PythonOperator(
        task_id='load_order_items',
        python_callable=task_load_order_items,
        provide_context=True
    )

    load_reviews = PythonOperator(
        task_id='load_reviews',
        python_callable=task_load_reviews,
        provide_context=True
    )

    load_sellers = PythonOperator(
        task_id='load_sellers',
        python_callable=task_load_sellers,
        provide_context=True
    )

    load_categories = PythonOperator(
        task_id='load_category_translation',
        python_callable=task_load_category_translation,
        provide_context=True
    )

    # Verify staging data
    verify_staging = PythonOperator(
        task_id='verify_staging',
        python_callable=task_verify_staging,
        provide_context=True
    )

    # End task
    end = EmptyOperator(task_id='end')

    # Define task dependencies
    start >> download_data

    download_data >> [
        load_orders,
        load_customers,
        load_products,
        load_order_items,
        load_reviews,
        load_sellers,
        load_categories
    ]

    [
        load_orders,
        load_customers,
        load_products,
        load_order_items,
        load_reviews,
        load_sellers,
        load_categories
    ] >> verify_staging >> end
