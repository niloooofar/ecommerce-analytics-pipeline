"""
Customer Churn Prediction Module.

This module builds a classification model to predict which customers
are likely to churn (stop purchasing).
"""
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import pickle

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from utils.config import Config
from utils.db import DatabaseConnection, get_analytics_data

logger = logging.getLogger(__name__)


class ChurnPredictor:
    """Customer churn prediction model."""

    def __init__(
        self,
        churn_threshold_days: int = 90,
        model_type: str = "random_forest",
        random_state: int = 42
    ):
        """
        Initialize the churn predictor.

        Args:
            churn_threshold_days: Days since last order to consider as churned.
            model_type: Type of model ('random_forest' or 'gradient_boosting').
            random_state: Random state for reproducibility.
        """
        self.churn_threshold_days = churn_threshold_days
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns: List[str] = []
        self.metrics: Dict[str, float] = {}
        self.feature_importance: Dict[str, float] = {}

    def prepare_features(
        self,
        df: pd.DataFrame,
        reference_date: datetime = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target for churn prediction.

        Args:
            df: Customer data DataFrame.
            reference_date: Reference date for calculating days since last order.

        Returns:
            Tuple of (features DataFrame, target Series).
        """
        if reference_date is None:
            reference_date = pd.to_datetime(df['last_order_date']).max()

        df = df.copy()

        # Calculate days since last order
        df['last_order_date'] = pd.to_datetime(df['last_order_date'])
        df['days_since_last_order'] = (reference_date - df['last_order_date']).dt.days

        # Define churn target
        df['churned'] = (df['days_since_last_order'] > self.churn_threshold_days).astype(int)

        # Define feature columns
        self.feature_columns = [
            'order_count',
            'total_spent',
            'avg_order_value',
            'avg_review_given',
            'avg_delivery_days',
            'total_late_deliveries'
        ]

        # Prepare features
        features = df[self.feature_columns].copy()

        # Fill missing values
        for col in self.feature_columns:
            features[col] = features[col].fillna(features[col].median())

        target = df['churned']

        return features, target

    def train(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2
    ) -> Dict[str, float]:
        """
        Train the churn prediction model.

        Args:
            df: Customer data DataFrame.
            test_size: Proportion of data to use for testing.

        Returns:
            Dictionary of evaluation metrics.
        """
        logger.info(f"Training churn prediction model ({self.model_type})...")

        # Prepare features
        X, y = self.prepare_features(df)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y
        )

        logger.info(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")
        logger.info(f"Churn rate in training: {y_train.mean():.2%}")

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Initialize model
        if self.model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=self.random_state,
                n_jobs=-1
            )
        else:
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=self.random_state
            )

        # Train model
        self.model.fit(X_train_scaled, y_train)

        # Predict
        y_pred = self.model.predict(X_test_scaled)
        y_prob = self.model.predict_proba(X_test_scaled)[:, 1]

        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'test_size': len(X_test),
            'train_size': len(X_train),
            'churn_rate': y.mean()
        }

        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train_scaled, y_train,
            cv=5, scoring='roc_auc'
        )
        self.metrics['cv_auc_mean'] = cv_scores.mean()
        self.metrics['cv_auc_std'] = cv_scores.std()

        # Feature importance
        self.feature_importance = dict(zip(
            self.feature_columns,
            self.model.feature_importances_
        ))

        logger.info(f"Model metrics: {self.metrics}")
        logger.info(f"Feature importance: {self.feature_importance}")

        # Print classification report
        logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

        return self.metrics

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict churn probability for customers.

        Args:
            df: Customer data DataFrame.

        Returns:
            DataFrame with churn predictions.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        df = df.copy()

        # Prepare features
        X, _ = self.prepare_features(df)
        X_scaled = self.scaler.transform(X)

        # Predict
        df['churn_probability'] = self.model.predict_proba(X_scaled)[:, 1]

        # Assign risk categories
        df['churn_risk'] = pd.cut(
            df['churn_probability'],
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Low', 'Medium', 'High']
        )

        return df

    def get_feature_importance_df(self) -> pd.DataFrame:
        """Get feature importance as a sorted DataFrame."""
        importance_df = pd.DataFrame({
            'feature': list(self.feature_importance.keys()),
            'importance': list(self.feature_importance.values())
        })
        return importance_df.sort_values('importance', ascending=False)


def train_churn_model(
    churn_threshold_days: int = 90,
    model_type: str = "random_forest"
) -> Tuple[ChurnPredictor, Dict]:
    """
    Train a churn prediction model.

    Args:
        churn_threshold_days: Days since last order to consider as churned.
        model_type: Type of model to use.

    Returns:
        Tuple of (trained model, metrics dict)
    """
    logger.info("Starting churn model training pipeline...")
    config = Config.get_instance()

    # Load customer data
    customers = get_analytics_data("dim_customers")
    logger.info(f"Loaded {len(customers)} customers")

    # Initialize and train model
    predictor = ChurnPredictor(
        churn_threshold_days=churn_threshold_days,
        model_type=model_type
    )
    metrics = predictor.train(customers)

    # Save metrics
    save_churn_metrics(predictor)

    return predictor, metrics


def predict_churn(predictor: ChurnPredictor = None) -> pd.DataFrame:
    """
    Predict churn for all customers and save results.

    Args:
        predictor: Trained ChurnPredictor. If None, trains a new one.

    Returns:
        DataFrame with churn predictions.
    """
    logger.info("Predicting churn for all customers...")
    config = Config.get_instance()

    # Train model if not provided
    if predictor is None:
        predictor, _ = train_churn_model()

    # Load customer data
    customers = get_analytics_data("dim_customers")

    # Predict
    customers = predictor.predict(customers)

    # Update results table
    update_churn_results(customers)

    # Log summary
    risk_distribution = customers['churn_risk'].value_counts()
    logger.info(f"Churn risk distribution:\n{risk_distribution}")

    return customers


def update_churn_results(customers: pd.DataFrame) -> None:
    """
    Update the customer_segments table with churn predictions.

    Args:
        customers: DataFrame with churn predictions.
    """
    config = Config.get_instance()

    # Prepare update data
    update_data = customers[[
        'customer_unique_id',
        'churn_probability',
        'churn_risk'
    ]].copy()

    # Read existing results
    try:
        existing = DatabaseConnection.read_sql(
            "SELECT * FROM results.customer_segments"
        )

        # Merge new churn info
        existing = existing.drop(
            columns=['churn_probability', 'churn_risk'],
            errors='ignore'
        )
        merged = existing.merge(update_data, on='customer_unique_id', how='left')
        merged['updated_at'] = datetime.now()

        # Write back
        DatabaseConnection.write_dataframe(
            df=merged,
            table_name="customer_segments",
            schema=config.RESULTS_SCHEMA,
            if_exists="replace"
        )
        logger.info(f"Updated churn predictions for {len(merged)} customers")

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


def save_churn_metrics(predictor: ChurnPredictor) -> None:
    """
    Save churn model metrics and feature importance to the database.

    Args:
        predictor: Trained ChurnPredictor.
    """
    config = Config.get_instance()
    run_date = datetime.now().date()
    model_name = f'churn_{predictor.model_type}'

    # Delete existing records for this model and date to allow retries
    DatabaseConnection.execute_query(
        "DELETE FROM results.model_metrics WHERE model_name = :model_name AND run_date = :run_date",
        {"model_name": model_name, "run_date": run_date}
    )
    DatabaseConnection.execute_query(
        "DELETE FROM results.feature_importance WHERE model_name = :model_name AND run_date = :run_date",
        {"model_name": model_name, "run_date": run_date}
    )

    # Save metrics
    metrics_records = []
    for metric_name, metric_value in predictor.metrics.items():
        metrics_records.append({
            'model_name': model_name,
            'run_date': run_date,
            'metric_name': metric_name,
            'metric_value': float(metric_value),
            'created_at': datetime.now()
        })

    metrics_df = pd.DataFrame(metrics_records)
    DatabaseConnection.write_dataframe(
        df=metrics_df,
        table_name="model_metrics",
        schema=config.RESULTS_SCHEMA,
        if_exists="append"
    )

    # Save feature importance
    importance_records = []
    for rank, (feature, importance) in enumerate(
        sorted(predictor.feature_importance.items(), key=lambda x: x[1], reverse=True),
        start=1
    ):
        importance_records.append({
            'model_name': model_name,
            'run_date': run_date,
            'feature_name': feature,
            'importance_score': float(importance),
            'importance_rank': rank,
            'created_at': datetime.now()
        })

    importance_df = pd.DataFrame(importance_records)
    DatabaseConnection.write_dataframe(
        df=importance_df,
        table_name="feature_importance",
        schema=config.RESULTS_SCHEMA,
        if_exists="append"
    )

    logger.info(f"Saved churn model metrics and feature importance")
