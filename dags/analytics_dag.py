"""
Analytics DAG

This DAG runs all analytical models including:
- RFM Analysis
- Customer Segmentation (K-Means)
- Churn Prediction
- Hypothesis Testing

Schedule: Weekly (can also be triggered manually)
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.task_group import TaskGroup

# Default arguments for the DAG
default_args = {
    'owner': 'data_team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}


# RFM Analysis Tasks
def task_calculate_rfm(**context):
    """Calculate RFM scores for all customers."""
    from analytics.rfm import calculate_rfm_scores, assign_rfm_segments, save_rfm_results

    # Calculate RFM
    rfm_data = calculate_rfm_scores()

    # Assign segments
    rfm_data = assign_rfm_segments(rfm_data)

    # Save results
    rows = save_rfm_results(rfm_data)

    # Push segment distribution to XCom
    segment_dist = rfm_data['rfm_segment'].value_counts().to_dict()
    context['ti'].xcom_push(key='rfm_segment_distribution', value=segment_dist)

    print(f"RFM analysis complete: {rows} customers processed")
    return rows


# Customer Segmentation Tasks
def task_run_segmentation(**context):
    """Run K-Means customer segmentation."""
    from analytics.segmentation import run_customer_segmentation

    customers, results = run_customer_segmentation(n_clusters=5)

    # Push metrics to XCom
    context['ti'].xcom_push(key='segmentation_metrics', value=results['metrics'])
    context['ti'].xcom_push(key='cluster_names', value=results['cluster_names'])

    print(f"Segmentation complete. Silhouette score: {results['metrics']['silhouette_score']:.3f}")
    return len(customers)


# Churn Prediction Tasks
def task_train_churn_model(**context):
    """Train the churn prediction model."""
    from analytics.churn_model import train_churn_model

    predictor, metrics = train_churn_model(
        churn_threshold_days=90,
        model_type="random_forest"
    )

    # Push metrics to XCom
    context['ti'].xcom_push(key='churn_metrics', value=metrics)

    print(f"Churn model trained. ROC-AUC: {metrics['roc_auc']:.3f}")
    return metrics


def task_predict_churn(**context):
    """Predict churn for all customers."""
    from analytics.churn_model import predict_churn

    customers = predict_churn()

    # Calculate risk distribution
    risk_dist = customers['churn_risk'].value_counts().to_dict()
    context['ti'].xcom_push(key='churn_risk_distribution', value=risk_dist)

    print(f"Churn prediction complete: {len(customers)} customers")
    return len(customers)


# Hypothesis Testing Tasks
def task_test_delivery_reviews(**context):
    """Test delivery impact on reviews."""
    from analytics.hypothesis_tests import test_delivery_impact_on_reviews

    result = test_delivery_impact_on_reviews()
    context['ti'].xcom_push(key='delivery_review_test', value=result)

    print(f"Test: {result['test_name']} - {result['conclusion']} (p={result['p_value']:.4f})")
    return result


def task_test_category_price(**context):
    """Test category-price association."""
    from analytics.hypothesis_tests import test_category_price_association

    result = test_category_price_association()
    context['ti'].xcom_push(key='category_price_test', value=result)

    print(f"Test: {result['test_name']} - {result['conclusion']} (p={result['p_value']:.4f})")
    return result


def task_test_state_spending(**context):
    """Test state spending difference."""
    from analytics.hypothesis_tests import test_state_spending_difference

    result = test_state_spending_difference()
    context['ti'].xcom_push(key='state_spending_test', value=result)

    print(f"Test: {result['test_name']} - {result['conclusion']} (p={result['p_value']:.4f})")
    return result


def task_test_review_correlation(**context):
    """Test review-order correlation."""
    from analytics.hypothesis_tests import test_review_score_order_correlation

    result = test_review_score_order_correlation()
    context['ti'].xcom_push(key='review_correlation_test', value=result)

    print(f"Test: {result['test_name']} - {result['conclusion']} (p={result['p_value']:.4f})")
    return result


def task_test_delivery_region(**context):
    """Test delivery time by region."""
    from analytics.hypothesis_tests import test_delivery_time_by_region

    result = test_delivery_time_by_region()
    context['ti'].xcom_push(key='delivery_region_test', value=result)

    print(f"Test: {result['test_name']} - {result['conclusion']} (p={result['p_value']:.4f})")
    return result


def task_save_hypothesis_results(**context):
    """Save all hypothesis test results."""
    from analytics.hypothesis_tests import save_hypothesis_results

    ti = context['ti']

    # Collect all test results from XCom
    results = [
        ti.xcom_pull(key='delivery_review_test', task_ids='hypothesis_tests.test_delivery_reviews'),
        ti.xcom_pull(key='category_price_test', task_ids='hypothesis_tests.test_category_price'),
        ti.xcom_pull(key='state_spending_test', task_ids='hypothesis_tests.test_state_spending'),
        ti.xcom_pull(key='review_correlation_test', task_ids='hypothesis_tests.test_review_correlation'),
        ti.xcom_pull(key='delivery_region_test', task_ids='hypothesis_tests.test_delivery_region')
    ]

    # Filter out None results
    results = [r for r in results if r is not None]

    # Save to database
    save_hypothesis_results(results)

    print(f"Saved {len(results)} hypothesis test results")
    return len(results)


def task_analytics_summary(**context):
    """Generate summary of all analytics runs."""
    ti = context['ti']

    summary = {
        'run_date': datetime.now().isoformat(),
        'rfm_segments': ti.xcom_pull(key='rfm_segment_distribution', task_ids='rfm.calculate_rfm'),
        'segmentation_metrics': ti.xcom_pull(key='segmentation_metrics', task_ids='segmentation.run_segmentation'),
        'churn_metrics': ti.xcom_pull(key='churn_metrics', task_ids='churn.train_model'),
        'churn_distribution': ti.xcom_pull(key='churn_risk_distribution', task_ids='churn.predict_churn')
    }

    print("=" * 60)
    print("ANALYTICS PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Run Date: {summary['run_date']}")
    print(f"\nRFM Segments: {summary.get('rfm_segments', 'N/A')}")
    print(f"\nSegmentation Silhouette: {summary.get('segmentation_metrics', {}).get('silhouette_score', 'N/A')}")
    print(f"\nChurn Model AUC: {summary.get('churn_metrics', {}).get('roc_auc', 'N/A')}")
    print(f"\nChurn Risk Distribution: {summary.get('churn_distribution', 'N/A')}")
    print("=" * 60)

    return summary


# Define the DAG
with DAG(
    dag_id='analytics_dag',
    default_args=default_args,
    description='Run ML analytics: RFM, Segmentation, Churn, Hypothesis Tests',
    schedule_interval='@weekly',
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['analytics', 'ml', 'hypothesis'],
    doc_md=__doc__
) as dag:

    # Start task
    start = EmptyOperator(task_id='start')

    # RFM Analysis Task Group
    with TaskGroup(group_id='rfm') as rfm_group:
        calculate_rfm = PythonOperator(
            task_id='calculate_rfm',
            python_callable=task_calculate_rfm,
            provide_context=True
        )

    # Customer Segmentation Task Group
    with TaskGroup(group_id='segmentation') as segmentation_group:
        run_segmentation = PythonOperator(
            task_id='run_segmentation',
            python_callable=task_run_segmentation,
            provide_context=True
        )

    # Churn Prediction Task Group
    with TaskGroup(group_id='churn') as churn_group:
        train_model = PythonOperator(
            task_id='train_model',
            python_callable=task_train_churn_model,
            provide_context=True
        )

        predict = PythonOperator(
            task_id='predict_churn',
            python_callable=task_predict_churn,
            provide_context=True
        )

        train_model >> predict

    # Hypothesis Testing Task Group
    with TaskGroup(group_id='hypothesis_tests') as hypothesis_group:
        test_delivery = PythonOperator(
            task_id='test_delivery_reviews',
            python_callable=task_test_delivery_reviews,
            provide_context=True
        )

        test_category = PythonOperator(
            task_id='test_category_price',
            python_callable=task_test_category_price,
            provide_context=True
        )

        test_state = PythonOperator(
            task_id='test_state_spending',
            python_callable=task_test_state_spending,
            provide_context=True
        )

        test_review = PythonOperator(
            task_id='test_review_correlation',
            python_callable=task_test_review_correlation,
            provide_context=True
        )

        test_region = PythonOperator(
            task_id='test_delivery_region',
            python_callable=task_test_delivery_region,
            provide_context=True
        )

        save_results = PythonOperator(
            task_id='save_hypothesis_results',
            python_callable=task_save_hypothesis_results,
            provide_context=True
        )

        [test_delivery, test_category, test_state, test_review, test_region] >> save_results

    # Summary task
    analytics_summary = PythonOperator(
        task_id='analytics_summary',
        python_callable=task_analytics_summary,
        provide_context=True
    )

    # End task
    end = EmptyOperator(task_id='end')

    # Define task dependencies
    # RFM must run first (provides base for other analyses)
    start >> rfm_group

    # Segmentation and Churn can run in parallel after RFM
    rfm_group >> [segmentation_group, churn_group]

    # Hypothesis tests can run in parallel with ML tasks
    start >> hypothesis_group

    # Summary after all analyses complete
    [segmentation_group, churn_group, hypothesis_group] >> analytics_summary >> end
