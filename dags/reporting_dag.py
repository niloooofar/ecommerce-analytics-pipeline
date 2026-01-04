"""
Reporting DAG

This DAG generates visualizations and PDF reports from the analytics results.

Schedule: Weekly (after analytics_dag completes)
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
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}


def task_plot_rfm_distribution(**context):
    """Generate RFM distribution plot."""
    from reporting.visualizations import plot_rfm_distribution

    path = plot_rfm_distribution(save=True)
    print(f"Generated RFM distribution: {path}")
    return path


def task_plot_segment_distribution(**context):
    """Generate cluster segment distribution plot."""
    from reporting.visualizations import plot_segment_distribution

    path = plot_segment_distribution(save=True)
    print(f"Generated segment distribution: {path}")
    return path


def task_plot_churn_risk(**context):
    """Generate churn risk distribution plot."""
    from reporting.visualizations import plot_churn_risk_distribution

    path = plot_churn_risk_distribution(save=True)
    print(f"Generated churn risk distribution: {path}")
    return path


def task_plot_revenue_segment(**context):
    """Generate revenue by segment plot."""
    from reporting.visualizations import plot_revenue_by_segment

    path = plot_revenue_by_segment(save=True)
    print(f"Generated revenue by segment: {path}")
    return path


def task_plot_feature_importance(**context):
    """Generate feature importance plot."""
    from reporting.visualizations import plot_feature_importance

    path = plot_feature_importance(model_name='churn_random_forest', save=True)
    print(f"Generated feature importance: {path}")
    return path


def task_plot_hypothesis_results(**context):
    """Generate hypothesis results plot."""
    from reporting.visualizations import plot_hypothesis_results

    path = plot_hypothesis_results(save=True)
    print(f"Generated hypothesis results: {path}")
    return path


def task_plot_rfm_heatmap(**context):
    """Generate RFM heatmap."""
    from reporting.visualizations import plot_rfm_heatmap

    path = plot_rfm_heatmap(save=True)
    print(f"Generated RFM heatmap: {path}")
    return path


def task_generate_pdf_report(**context):
    """Generate comprehensive PDF report."""
    from reporting.pdf_generator import generate_weekly_report

    path = generate_weekly_report()
    print(f"Generated PDF report: {path}")

    # Push path to XCom for downstream tasks
    context['ti'].xcom_push(key='pdf_report_path', value=path)
    return path


def task_report_summary(**context):
    """Generate and log report summary."""
    from reporting.pdf_generator import generate_quick_summary

    summary = generate_quick_summary()

    print("=" * 60)
    print("REPORTING PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Generated at: {summary['generated_at']}")
    print(f"\nExecutive Summary:")
    for key, value in summary['executive_summary'].items():
        print(f"  {key}: {value}")
    print(f"\nModel Metrics:")
    for model, metrics in summary['model_metrics'].items():
        print(f"  {model}:")
        for metric, value in metrics.items():
            print(f"    {metric}: {value}")
    print("=" * 60)

    # Get PDF path from XCom
    ti = context['ti']
    pdf_path = ti.xcom_pull(key='pdf_report_path', task_ids='generate_pdf_report')
    print(f"\nPDF Report: {pdf_path}")

    return summary


# Define the DAG
with DAG(
    dag_id='reporting_dag',
    default_args=default_args,
    description='Generate visualizations and PDF reports',
    schedule_interval='@weekly',
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['reporting', 'visualization'],
    doc_md=__doc__
) as dag:

    # Start task
    start = EmptyOperator(task_id='start')

    # Visualization tasks (can run in parallel)
    plot_rfm = PythonOperator(
        task_id='plot_rfm_distribution',
        python_callable=task_plot_rfm_distribution,
        provide_context=True
    )

    plot_segments = PythonOperator(
        task_id='plot_segment_distribution',
        python_callable=task_plot_segment_distribution,
        provide_context=True
    )

    plot_churn = PythonOperator(
        task_id='plot_churn_risk',
        python_callable=task_plot_churn_risk,
        provide_context=True
    )

    plot_revenue = PythonOperator(
        task_id='plot_revenue_segment',
        python_callable=task_plot_revenue_segment,
        provide_context=True
    )

    plot_importance = PythonOperator(
        task_id='plot_feature_importance',
        python_callable=task_plot_feature_importance,
        provide_context=True
    )

    plot_hypothesis = PythonOperator(
        task_id='plot_hypothesis_results',
        python_callable=task_plot_hypothesis_results,
        provide_context=True
    )

    plot_heatmap = PythonOperator(
        task_id='plot_rfm_heatmap',
        python_callable=task_plot_rfm_heatmap,
        provide_context=True
    )

    # PDF report generation (after visualizations)
    generate_pdf = PythonOperator(
        task_id='generate_pdf_report',
        python_callable=task_generate_pdf_report,
        provide_context=True
    )

    # Summary task
    report_summary = PythonOperator(
        task_id='report_summary',
        python_callable=task_report_summary,
        provide_context=True
    )

    # End task
    end = EmptyOperator(task_id='end')

    # Define task dependencies
    start >> [
        plot_rfm,
        plot_segments,
        plot_churn,
        plot_revenue,
        plot_importance,
        plot_hypothesis,
        plot_heatmap
    ]

    [
        plot_rfm,
        plot_segments,
        plot_churn,
        plot_revenue,
        plot_importance,
        plot_hypothesis,
        plot_heatmap
    ] >> generate_pdf >> report_summary >> end
