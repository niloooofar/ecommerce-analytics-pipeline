"""
Customer Segmentation Module using K-Means Clustering.

This module performs unsupervised clustering on customer behavior data
to identify distinct customer segments.
"""
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import pickle

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score

from utils.config import Config
from utils.db import DatabaseConnection, get_analytics_data

logger = logging.getLogger(__name__)


class CustomerSegmentation:
    """Customer segmentation using K-Means clustering."""

    def __init__(self, n_clusters: int = 5, random_state: int = 42):
        """
        Initialize the segmentation model.

        Args:
            n_clusters: Number of clusters to create.
            random_state: Random state for reproducibility.
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model: Optional[KMeans] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_columns: List[str] = []
        self.cluster_names: Dict[int, str] = {}
        self.metrics: Dict[str, float] = {}

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for clustering.

        Args:
            df: Customer data DataFrame.

        Returns:
            DataFrame with prepared features.
        """
        # Select features for clustering
        self.feature_columns = [
            'order_count',
            'total_spent',
            'avg_order_value',
            'avg_review_given',
            'avg_delivery_days'
        ]

        # Create feature matrix
        features = df[self.feature_columns].copy()

        # Fill missing values with median
        for col in self.feature_columns:
            features[col] = features[col].fillna(features[col].median())

        return features

    def find_optimal_clusters(
        self,
        features: pd.DataFrame,
        k_range: range = range(2, 11)
    ) -> Dict[int, Dict[str, float]]:
        """
        Find optimal number of clusters using elbow method and silhouette score.

        Args:
            features: Feature DataFrame.
            k_range: Range of k values to try.

        Returns:
            Dictionary with metrics for each k value.
        """
        logger.info("Finding optimal number of clusters...")

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(features)

        results = {}

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(X_scaled)

            inertia = kmeans.inertia_
            silhouette = silhouette_score(X_scaled, labels)
            calinski = calinski_harabasz_score(X_scaled, labels)

            results[k] = {
                'inertia': inertia,
                'silhouette_score': silhouette,
                'calinski_harabasz_score': calinski
            }

            logger.info(f"k={k}: silhouette={silhouette:.3f}, inertia={inertia:.0f}")

        return results

    def fit(self, df: pd.DataFrame) -> 'CustomerSegmentation':
        """
        Fit the clustering model.

        Args:
            df: Customer data DataFrame.

        Returns:
            Self for chaining.
        """
        logger.info(f"Fitting K-Means with {self.n_clusters} clusters...")

        # Prepare features
        features = self.prepare_features(df)

        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(features)

        # Fit K-Means
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )
        labels = self.model.fit_predict(X_scaled)

        # Calculate metrics
        self.metrics = {
            'silhouette_score': silhouette_score(X_scaled, labels),
            'calinski_harabasz_score': calinski_harabasz_score(X_scaled, labels),
            'inertia': self.model.inertia_
        }

        logger.info(f"Clustering metrics: {self.metrics}")

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict cluster labels for customers.

        Args:
            df: Customer data DataFrame.

        Returns:
            Array of cluster labels.
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        features = self.prepare_features(df)
        X_scaled = self.scaler.transform(features)

        return self.model.predict(X_scaled)

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the model and add cluster labels to the DataFrame.

        Args:
            df: Customer data DataFrame.

        Returns:
            DataFrame with cluster_id column added.
        """
        self.fit(df)
        df = df.copy()
        df['cluster_id'] = self.predict(df)

        # Assign cluster names based on characteristics
        self.assign_cluster_names(df)
        df['cluster_name'] = df['cluster_id'].map(self.cluster_names)

        return df

    def assign_cluster_names(self, df: pd.DataFrame) -> None:
        """
        Assign descriptive names to clusters based on their characteristics.

        Args:
            df: DataFrame with cluster assignments.
        """
        # Calculate cluster statistics
        cluster_stats = df.groupby('cluster_id').agg({
            'total_spent': 'mean',
            'order_count': 'mean',
            'avg_review_given': 'mean'
        }).round(2)

        # Sort by total spent to assign names
        cluster_stats = cluster_stats.sort_values('total_spent', ascending=False)

        # Assign names based on ranking
        name_templates = [
            "High Value",
            "Regular",
            "Moderate",
            "Occasional",
            "Low Activity"
        ]

        for rank, (cluster_id, _) in enumerate(cluster_stats.iterrows()):
            if rank < len(name_templates):
                self.cluster_names[cluster_id] = name_templates[rank]
            else:
                self.cluster_names[cluster_id] = f"Cluster {cluster_id}"

        logger.info(f"Cluster names: {self.cluster_names}")

    def get_cluster_profiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Get detailed profiles for each cluster.

        Args:
            df: DataFrame with cluster assignments.

        Returns:
            DataFrame with cluster profiles.
        """
        if 'cluster_id' not in df.columns:
            raise ValueError("DataFrame must have cluster_id column")

        profiles = df.groupby('cluster_id').agg({
            'customer_unique_id': 'count',
            'order_count': ['mean', 'std'],
            'total_spent': ['mean', 'std', 'sum'],
            'avg_order_value': 'mean',
            'avg_review_given': 'mean',
            'avg_delivery_days': 'mean'
        }).round(2)

        profiles.columns = [
            'customer_count',
            'avg_orders', 'std_orders',
            'avg_spent', 'std_spent', 'total_revenue',
            'avg_order_value',
            'avg_review',
            'avg_delivery_days'
        ]

        # Add percentages
        total_customers = profiles['customer_count'].sum()
        total_revenue = profiles['total_revenue'].sum()

        profiles['customer_pct'] = (profiles['customer_count'] / total_customers * 100).round(2)
        profiles['revenue_pct'] = (profiles['total_revenue'] / total_revenue * 100).round(2)

        # Add cluster names
        profiles['cluster_name'] = profiles.index.map(self.cluster_names)

        return profiles.sort_values('total_revenue', ascending=False)


def run_customer_segmentation(n_clusters: int = 5) -> Tuple[pd.DataFrame, Dict]:
    """
    Run the complete customer segmentation pipeline.

    Args:
        n_clusters: Number of clusters to create.

    Returns:
        Tuple of (clustered customer data, metrics dict)
    """
    logger.info("Starting customer segmentation pipeline...")
    config = Config.get_instance()

    # Load customer data
    customers = get_analytics_data("dim_customers")
    logger.info(f"Loaded {len(customers)} customers")

    # Initialize and run segmentation
    segmentation = CustomerSegmentation(n_clusters=n_clusters)
    customers = segmentation.fit_predict(customers)

    # Get cluster profiles
    profiles = segmentation.get_cluster_profiles(customers)
    logger.info(f"Cluster profiles:\n{profiles}")

    # Update customer_segments table with cluster info
    update_cluster_results(customers)

    # Save model metrics
    save_model_metrics("customer_segmentation", segmentation.metrics)

    return customers, {
        'metrics': segmentation.metrics,
        'cluster_names': segmentation.cluster_names,
        'profiles': profiles.to_dict()
    }


def update_cluster_results(customers: pd.DataFrame) -> None:
    """
    Update the customer_segments table with cluster information.

    Args:
        customers: DataFrame with cluster assignments.
    """
    config = Config.get_instance()

    # Prepare update data
    update_data = customers[['customer_unique_id', 'cluster_id', 'cluster_name']].copy()

    # Read existing results
    try:
        existing = DatabaseConnection.read_sql(
            "SELECT * FROM results.customer_segments"
        )

        # Merge new cluster info
        existing = existing.drop(columns=['cluster_id', 'cluster_name'], errors='ignore')
        merged = existing.merge(update_data, on='customer_unique_id', how='left')
        merged['updated_at'] = datetime.now()

        # Write back
        DatabaseConnection.write_dataframe(
            df=merged,
            table_name="customer_segments",
            schema=config.RESULTS_SCHEMA,
            if_exists="replace"
        )
        logger.info(f"Updated cluster results for {len(merged)} customers")

    except Exception as e:
        logger.warning(f"Could not update existing results: {e}")
        # Write new results
        update_data['updated_at'] = datetime.now()
        DatabaseConnection.write_dataframe(
            df=update_data,
            table_name="customer_segments",
            schema=config.RESULTS_SCHEMA,
            if_exists="replace"
        )


def save_model_metrics(model_name: str, metrics: Dict[str, float]) -> None:
    """
    Save model metrics to the database.

    Args:
        model_name: Name of the model.
        metrics: Dictionary of metric name -> value.
    """
    config = Config.get_instance()
    run_date = datetime.now().date()

    # Delete existing records for this model and date to allow retries
    DatabaseConnection.execute_query(
        "DELETE FROM results.model_metrics WHERE model_name = :model_name AND run_date = :run_date",
        {"model_name": model_name, "run_date": run_date}
    )

    records = []
    for metric_name, metric_value in metrics.items():
        records.append({
            'model_name': model_name,
            'run_date': run_date,
            'metric_name': metric_name,
            'metric_value': float(metric_value),
            'created_at': datetime.now()
        })

    df = pd.DataFrame(records)

    DatabaseConnection.write_dataframe(
        df=df,
        table_name="model_metrics",
        schema=config.RESULTS_SCHEMA,
        if_exists="append"
    )

    logger.info(f"Saved {len(records)} metrics for {model_name}")
