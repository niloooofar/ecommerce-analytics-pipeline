"""
PDF Report Generator Module.

This module generates a comprehensive PDF report with all analytics results.
"""
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
    PageBreak
)

from utils.config import Config
from utils.db import DatabaseConnection

logger = logging.getLogger(__name__)


def get_reports_dir() -> Path:
    """Get the reports directory path."""
    config = Config.get_instance()
    reports_dir = config.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir


def get_executive_summary() -> Dict:
    """Get executive summary data."""
    summary = {}

    # Total customers
    query = "SELECT COUNT(*) as count FROM analytics.dim_customers"
    result = DatabaseConnection.read_sql(query)
    summary['total_customers'] = int(result['count'].iloc[0])

    # Total revenue
    query = "SELECT SUM(total_spent) as total FROM analytics.dim_customers"
    result = DatabaseConnection.read_sql(query)
    summary['total_revenue'] = float(result['total'].iloc[0] or 0)

    # Churn risk breakdown
    query = """
        SELECT churn_risk, COUNT(*) as count
        FROM results.customer_segments
        WHERE churn_risk IS NOT NULL
        GROUP BY churn_risk
    """
    try:
        result = DatabaseConnection.read_sql(query)
        summary['churn_breakdown'] = dict(zip(result['churn_risk'], result['count']))
    except Exception:
        summary['churn_breakdown'] = {}

    # RFM segment breakdown
    query = """
        SELECT rfm_segment, COUNT(*) as count
        FROM results.customer_segments
        WHERE rfm_segment IS NOT NULL
        GROUP BY rfm_segment
        ORDER BY count DESC
        LIMIT 5
    """
    try:
        result = DatabaseConnection.read_sql(query)
        summary['top_segments'] = dict(zip(result['rfm_segment'], result['count']))
    except Exception:
        summary['top_segments'] = {}

    return summary


def get_model_metrics() -> Dict:
    """Get the latest model metrics."""
    metrics = {}

    # Churn model metrics
    query = """
        SELECT metric_name, metric_value
        FROM results.model_metrics
        WHERE model_name LIKE 'churn%%'
        ORDER BY run_date DESC, created_at DESC
        LIMIT 10
    """
    try:
        result = DatabaseConnection.read_sql(query)
        metrics['churn_model'] = dict(zip(result['metric_name'], result['metric_value']))
    except Exception:
        metrics['churn_model'] = {}

    # Segmentation metrics
    query = """
        SELECT metric_name, metric_value
        FROM results.model_metrics
        WHERE model_name = 'customer_segmentation'
        ORDER BY run_date DESC, created_at DESC
        LIMIT 5
    """
    try:
        result = DatabaseConnection.read_sql(query)
        metrics['segmentation'] = dict(zip(result['metric_name'], result['metric_value']))
    except Exception:
        metrics['segmentation'] = {}

    return metrics


def get_hypothesis_summary() -> List[Dict]:
    """Get hypothesis test summary."""
    query = """
        SELECT test_name, conclusion, p_value, interpretation
        FROM results.hypothesis_tests
        ORDER BY test_date DESC, id DESC
        LIMIT 5
    """
    try:
        result = DatabaseConnection.read_sql(query)
        return result.to_dict('records')
    except Exception:
        return []


def generate_weekly_report() -> str:
    """
    Generate a comprehensive weekly PDF report.

    Returns:
        Path to the generated PDF file.
    """
    logger.info("Generating weekly PDF report...")

    # Setup
    reports_dir = get_reports_dir()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    pdf_path = reports_dir / f'weekly_report_{timestamp}.pdf'

    # Create document
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=72
    )

    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        textColor=colors.HexColor('#2c3e50')
    )
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        spaceAfter=12,
        textColor=colors.HexColor('#34495e')
    )
    body_style = styles['Normal']

    # Build content
    content = []

    # Title
    content.append(Paragraph("E-Commerce Analytics Report", title_style))
    content.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
    content.append(Spacer(1, 30))

    # Executive Summary
    content.append(Paragraph("Executive Summary", heading_style))
    summary = get_executive_summary()

    summary_data = [
        ["Metric", "Value"],
        ["Total Customers", f"{summary.get('total_customers', 0):,}"],
        ["Total Revenue", f"${summary.get('total_revenue', 0):,.2f}"],
    ]

    # Add churn breakdown
    churn = summary.get('churn_breakdown', {})
    if churn:
        summary_data.append(["High Risk Customers", str(churn.get('High', 0))])
        summary_data.append(["Medium Risk Customers", str(churn.get('Medium', 0))])
        summary_data.append(["Low Risk Customers", str(churn.get('Low', 0))])

    summary_table = Table(summary_data, colWidths=[3*inch, 3*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ecf0f1')),
        ('GRID', (0, 0), (-1, -1), 1, colors.white),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
    ]))
    content.append(summary_table)
    content.append(Spacer(1, 20))

    # Top Customer Segments
    content.append(Paragraph("Top Customer Segments", heading_style))
    top_segments = summary.get('top_segments', {})
    if top_segments:
        segment_data = [["Segment", "Customer Count"]]
        for segment, count in top_segments.items():
            segment_data.append([segment, f"{count:,}"])

        segment_table = Table(segment_data, colWidths=[4*inch, 2*inch])
        segment_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#27ae60')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#e8f8f5')),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
        ]))
        content.append(segment_table)
    content.append(Spacer(1, 20))

    # Model Performance
    content.append(Paragraph("Model Performance", heading_style))
    metrics = get_model_metrics()

    churn_metrics = metrics.get('churn_model', {})
    if churn_metrics:
        metric_data = [["Churn Model Metric", "Value"]]
        key_metrics = ['roc_auc', 'precision', 'recall', 'f1_score', 'accuracy']
        for key in key_metrics:
            if key in churn_metrics:
                metric_data.append([key.replace('_', ' ').title(), f"{churn_metrics[key]:.4f}"])

        if len(metric_data) > 1:
            metric_table = Table(metric_data, colWidths=[3*inch, 3*inch])
            metric_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#9b59b6')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f5eef8')),
                ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ]))
            content.append(metric_table)
    content.append(Spacer(1, 20))

    # Hypothesis Tests
    content.append(Paragraph("Statistical Tests Summary", heading_style))
    hypothesis_results = get_hypothesis_summary()

    if hypothesis_results:
        hyp_data = [["Test", "Result", "P-Value"]]
        for test in hypothesis_results:
            hyp_data.append([
                test['test_name'][:30],
                test['conclusion'],
                f"{test['p_value']:.4f}"
            ])

        hyp_table = Table(hyp_data, colWidths=[3*inch, 1.5*inch, 1.5*inch])
        hyp_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e74c3c')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#fadbd8')),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
        ]))
        content.append(hyp_table)

    content.append(PageBreak())

    # Visualizations
    content.append(Paragraph("Visualizations", heading_style))

    viz_files = [
        ('RFM Distribution', 'rfm_distribution.png'),
        ('Segment Distribution', 'segment_distribution.png'),
        ('Churn Risk Distribution', 'churn_risk_distribution.png'),
        ('Revenue by Segment', 'revenue_by_segment.png'),
        ('Feature Importance', 'feature_importance_churn_random_forest.png'),
        ('Hypothesis Results', 'hypothesis_results.png'),
    ]

    for title, filename in viz_files:
        viz_path = reports_dir / filename
        if viz_path.exists():
            content.append(Paragraph(title, styles['Heading3']))
            img = Image(str(viz_path), width=6*inch, height=3.5*inch)
            content.append(img)
            content.append(Spacer(1, 20))

    # Build PDF
    doc.build(content)

    logger.info(f"Generated weekly report: {pdf_path}")
    return str(pdf_path)


def generate_quick_summary() -> Dict:
    """
    Generate a quick text-based summary (no PDF).

    Returns:
        Dictionary with summary information.
    """
    summary = get_executive_summary()
    metrics = get_model_metrics()
    hypothesis = get_hypothesis_summary()

    return {
        'generated_at': datetime.now().isoformat(),
        'executive_summary': summary,
        'model_metrics': metrics,
        'hypothesis_tests': hypothesis
    }
