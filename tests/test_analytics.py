"""
Tests for analytics module (RFM, Segmentation, Churn, Hypothesis).
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats

# Add src to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from analytics.segmentation import CustomerSegmentation
from analytics.churn_model import ChurnPredictor


class TestRFMCalculations:
    """Tests for RFM score calculations."""

    def test_recency_calculation(self):
        """Test recency (days since last order) calculation."""
        reference_date = pd.Timestamp('2024-03-01')

        df = pd.DataFrame({
            'last_order_date': pd.to_datetime([
                '2024-02-28',  # 2 days ago
                '2024-02-01',  # 28 days ago
                '2024-01-01'   # 59 days ago
            ])
        })

        df['recency_days'] = (reference_date - df['last_order_date']).dt.days

        assert df['recency_days'].iloc[0] == 2
        assert df['recency_days'].iloc[1] == 29
        assert df['recency_days'].iloc[2] == 60

    def test_rfm_score_assignment(self):
        """Test RFM score assignment using quintiles."""
        # Create sample data with clear quintile breaks
        df = pd.DataFrame({
            'recency_days': list(range(1, 101)),  # 1 to 100 days
            'frequency': list(range(1, 101)),
            'monetary': list(range(100, 10100, 100))
        })

        # For recency, lower is better (more recent)
        df['r_score'] = pd.qcut(
            df['recency_days'],
            q=5,
            labels=[5, 4, 3, 2, 1]
        ).astype(int)

        # For frequency and monetary, higher is better
        df['f_score'] = pd.qcut(
            df['frequency'].rank(method='first'),
            q=5,
            labels=[1, 2, 3, 4, 5]
        ).astype(int)

        # Check score distribution
        assert df['r_score'].min() == 1
        assert df['r_score'].max() == 5
        assert df['f_score'].min() == 1
        assert df['f_score'].max() == 5

    def test_rfm_segment_logic(self):
        """Test RFM segment assignment logic."""

        def get_segment(r, f, m):
            """Simple segment assignment logic."""
            if r >= 4 and f >= 4 and m >= 4:
                return "Champions"
            if f >= 4 and m >= 4:
                return "Loyal Customers"
            if r >= 4 and f == 1:
                return "New Customers"
            if r <= 2 and f >= 3:
                return "At Risk"
            if r <= 2 and f <= 2:
                return "Hibernating"
            return "Other"

        assert get_segment(5, 5, 5) == "Champions"
        assert get_segment(3, 5, 5) == "Loyal Customers"
        assert get_segment(5, 1, 1) == "New Customers"
        assert get_segment(1, 4, 4) == "At Risk"
        assert get_segment(1, 1, 1) == "Hibernating"


class TestCustomerSegmentation:
    """Tests for K-Means customer segmentation."""

    def test_segmentation_initialization(self):
        """Test CustomerSegmentation initialization."""
        seg = CustomerSegmentation(n_clusters=5, random_state=42)

        assert seg.n_clusters == 5
        assert seg.random_state == 42
        assert seg.model is None

    def test_feature_preparation(self):
        """Test feature preparation for clustering."""
        seg = CustomerSegmentation(n_clusters=3)

        df = pd.DataFrame({
            'customer_id': ['c1', 'c2', 'c3'],
            'order_count': [5, 10, 3],
            'total_spent': [500.0, 1000.0, 200.0],
            'avg_order_value': [100.0, 100.0, 66.67],
            'avg_review_given': [4.5, 3.5, 5.0],
            'avg_delivery_days': [5.0, 7.0, 4.0]
        })

        features = seg.prepare_features(df)

        assert len(features) == 3
        assert 'order_count' in features.columns
        assert 'total_spent' in features.columns

    def test_clustering_fit(self):
        """Test K-Means clustering fit."""
        seg = CustomerSegmentation(n_clusters=3, random_state=42)

        # Create sample data
        np.random.seed(42)
        df = pd.DataFrame({
            'customer_id': [f'c{i}' for i in range(100)],
            'order_count': np.random.randint(1, 20, 100),
            'total_spent': np.random.uniform(100, 5000, 100),
            'avg_order_value': np.random.uniform(50, 500, 100),
            'avg_review_given': np.random.uniform(1, 5, 100),
            'avg_delivery_days': np.random.uniform(3, 15, 100)
        })

        seg.fit(df)

        assert seg.model is not None
        assert seg.scaler is not None
        assert 'silhouette_score' in seg.metrics
        assert seg.metrics['silhouette_score'] > -1  # Valid silhouette score

    def test_clustering_predict(self):
        """Test cluster prediction."""
        seg = CustomerSegmentation(n_clusters=3, random_state=42)

        # Create sample data
        np.random.seed(42)
        df = pd.DataFrame({
            'customer_id': [f'c{i}' for i in range(100)],
            'order_count': np.random.randint(1, 20, 100),
            'total_spent': np.random.uniform(100, 5000, 100),
            'avg_order_value': np.random.uniform(50, 500, 100),
            'avg_review_given': np.random.uniform(1, 5, 100),
            'avg_delivery_days': np.random.uniform(3, 15, 100)
        })

        seg.fit(df)
        labels = seg.predict(df)

        assert len(labels) == 100
        assert set(labels).issubset({0, 1, 2})


class TestChurnPredictor:
    """Tests for churn prediction model."""

    def test_churn_predictor_initialization(self):
        """Test ChurnPredictor initialization."""
        predictor = ChurnPredictor(
            churn_threshold_days=90,
            model_type='random_forest'
        )

        assert predictor.churn_threshold_days == 90
        assert predictor.model_type == 'random_forest'
        assert predictor.model is None

    def test_churn_label_creation(self):
        """Test churn label creation based on days since last order."""
        reference_date = pd.Timestamp('2024-03-01')
        threshold = 90

        df = pd.DataFrame({
            'last_order_date': pd.to_datetime([
                '2024-02-01',   # 29 days - not churned
                '2024-01-01',   # 60 days - not churned
                '2023-11-01',   # 121 days - churned
                '2023-06-01'    # 274 days - churned
            ])
        })

        df['days_since_last_order'] = (reference_date - df['last_order_date']).dt.days
        df['churned'] = (df['days_since_last_order'] > threshold).astype(int)

        assert df['churned'].iloc[0] == 0
        assert df['churned'].iloc[1] == 0
        assert df['churned'].iloc[2] == 1
        assert df['churned'].iloc[3] == 1

    def test_churn_risk_categorization(self):
        """Test churn risk categorization."""
        probabilities = pd.Series([0.1, 0.4, 0.7, 0.9])

        risk = pd.cut(
            probabilities,
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Low', 'Medium', 'High']
        )

        assert risk.iloc[0] == 'Low'
        assert risk.iloc[1] == 'Medium'
        assert risk.iloc[2] == 'High'
        assert risk.iloc[3] == 'High'


class TestHypothesisTesting:
    """Tests for statistical hypothesis testing."""

    def test_mann_whitney_u_test(self):
        """Test Mann-Whitney U test calculation."""
        # Create two clearly different groups
        group1 = np.array([1, 2, 3, 4, 5])
        group2 = np.array([6, 7, 8, 9, 10])

        statistic, p_value = stats.mannwhitneyu(
            group1, group2, alternative='less'
        )

        # Groups are clearly different, so p-value should be low
        assert p_value < 0.05

    def test_chi_square_test(self):
        """Test Chi-Square test calculation."""
        # Create contingency table with clear association
        contingency = np.array([
            [50, 10],
            [10, 50]
        ])

        chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

        # Clear association, so p-value should be low
        assert p_value < 0.05
        assert dof == 1

    def test_kruskal_wallis_test(self):
        """Test Kruskal-Wallis test calculation."""
        group1 = np.array([1, 2, 3, 4, 5])
        group2 = np.array([6, 7, 8, 9, 10])
        group3 = np.array([11, 12, 13, 14, 15])

        statistic, p_value = stats.kruskal(group1, group2, group3)

        # Groups are clearly different
        assert p_value < 0.05

    def test_spearman_correlation(self):
        """Test Spearman correlation calculation."""
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

        correlation, p_value = stats.spearmanr(x, y)

        # Perfect positive correlation
        assert correlation == pytest.approx(1.0)
        assert p_value < 0.05

    def test_effect_size_interpretation(self):
        """Test effect size interpretation logic."""

        def interpret_correlation(r):
            abs_r = abs(r)
            if abs_r < 0.1:
                return "negligible"
            elif abs_r < 0.3:
                return "weak"
            elif abs_r < 0.5:
                return "moderate"
            elif abs_r < 0.7:
                return "strong"
            else:
                return "very strong"

        assert interpret_correlation(0.05) == "negligible"
        assert interpret_correlation(0.2) == "weak"
        assert interpret_correlation(0.4) == "moderate"
        assert interpret_correlation(0.6) == "strong"
        assert interpret_correlation(0.8) == "very strong"
        assert interpret_correlation(-0.6) == "strong"  # Absolute value


class TestModelMetrics:
    """Tests for model evaluation metrics."""

    def test_classification_metrics_range(self):
        """Test that classification metrics are in valid range."""
        # Simulated predictions
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1])

        from sklearn.metrics import accuracy_score, precision_score, recall_score

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)

        # All metrics should be between 0 and 1
        assert 0 <= accuracy <= 1
        assert 0 <= precision <= 1
        assert 0 <= recall <= 1

    def test_silhouette_score_range(self):
        """Test that silhouette score is in valid range."""
        from sklearn.metrics import silhouette_score
        from sklearn.cluster import KMeans

        # Create clusterable data
        np.random.seed(42)
        X = np.vstack([
            np.random.randn(50, 2) + [0, 0],
            np.random.randn(50, 2) + [5, 5]
        ])

        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)

        score = silhouette_score(X, labels)

        # Silhouette score should be between -1 and 1
        assert -1 <= score <= 1
        # For this clear clustering, should be positive
        assert score > 0
