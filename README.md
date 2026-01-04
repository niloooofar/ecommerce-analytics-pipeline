# E-Commerce Analytics Pipeline

A comprehensive data analytics pipeline built with Apache Airflow that processes e-commerce data to generate customer insights, predictions, and business intelligence reports.

## Project Overview

This project demonstrates a complete end-to-end data pipeline for e-commerce analytics, including:

- **Data Ingestion**: Loading CSV data into PostgreSQL staging tables
- **Data Quality Validation**: Automated data quality checks
- **Data Transformation**: Building fact and dimension tables
- **Machine Learning Analytics**:
  - RFM (Recency, Frequency, Monetary) Analysis
  - Customer Segmentation using K-Means Clustering
  - Churn Prediction using Random Forest
- **Statistical Analysis**: Hypothesis testing for business insights
- **Automated Reporting**: Visualizations and PDF report generation

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          AIRFLOW                                     │
└─────────────────────────────────────────────────────────────────────┘
                                │
    ┌───────────────┬───────────┴───────────┬───────────────┐
    ▼               ▼                       ▼               ▼
┌────────┐    ┌──────────┐    ┌─────────────────┐    ┌───────────┐
│INGEST  │    │VALIDATE  │    │  TRANSFORM      │    │ ANALYTICS │
│        │───►│          │───►│                 │───►│           │
│CSV→SQL │    │Data      │    │ Clean + Enrich  │    │ ML + Stats│
│staging │    │Quality   │    │ → analytics     │    │ → results │
└────────┘    └──────────┘    └─────────────────┘    └───────────┘
                                                           │
                                                           ▼
                                                    ┌───────────┐
                                                    │ REPORTING │
                                                    │ Viz + PDF │
                                                    └───────────┘
```

## Dataset

This project uses the **Brazilian E-Commerce Public Dataset by Olist** from Kaggle:
- ~100K orders with customer, product, seller, and review data
- Multiple related tables demonstrating SQL joins
- Real-world business scenarios

Dataset: [https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

## Project Structure

```
ecommerce-analytics-pipeline/
│
├── dags/                          # Airflow DAG definitions
│   ├── ingestion_dag.py           # Data ingestion pipeline
│   ├── transformation_dag.py      # Data transformation pipeline
│   ├── analytics_dag.py           # ML and statistical analysis
│   └── reporting_dag.py           # Visualization and reporting
│
├── src/                           # Source code modules
│   ├── ingestion/                 # Data loading functions
│   ├── validation/                # Data quality checks
│   ├── transformation/            # Data cleaning and building
│   ├── analytics/                 # ML models and hypothesis tests
│   ├── reporting/                 # Visualization and PDF generation
│   └── utils/                     # Configuration and database utilities
│
├── tests/                         # Unit tests
│   ├── test_validation.py
│   ├── test_transformations.py
│   └── test_analytics.py
│
├── data/raw/                      # Raw CSV files (gitignored)
├── reports/                       # Generated reports (gitignored)
│
├── docker-compose.yml             # Docker services configuration
├── Dockerfile                     # Airflow image configuration
├── init-db.sql                    # Database schema initialization
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Database Schema

### Staging Schema (Raw Data)
- `staging.orders`
- `staging.customers`
- `staging.products`
- `staging.order_items`
- `staging.reviews`
- `staging.sellers`
- `staging.category_translation`

### Analytics Schema (Transformed Data)
- `analytics.fact_orders` - Order-level facts
- `analytics.dim_customers` - Customer dimension with metrics
- `analytics.dim_products` - Product dimension with metrics
- `analytics.dim_sellers` - Seller dimension with metrics

### Results Schema (ML Outputs)
- `results.customer_segments` - RFM scores, clusters, churn predictions
- `results.model_metrics` - Model performance metrics
- `results.hypothesis_tests` - Statistical test results
- `results.feature_importance` - ML feature importance scores

## Airflow DAGs

### 1. Ingestion DAG (`ingestion_dag`)
- Downloads Kaggle dataset (if needed)
- Loads all CSV files to staging schema
- Validates data was loaded correctly

### 2. Transformation DAG (`transformation_dag`)
- Runs data quality checks
- Cleans and transforms data
- Builds fact and dimension tables

### 3. Analytics DAG (`analytics_dag`)
- **RFM Analysis**: Segments customers by purchase behavior
- **K-Means Clustering**: Groups customers into behavioral segments
- **Churn Prediction**: Predicts customer churn probability
- **Hypothesis Testing**: Statistical tests for business insights

### 4. Reporting DAG (`reporting_dag`)
- Generates visualizations (PNG files)
- Creates PDF executive report
- Summarizes all analytics results

## Getting Started

### Prerequisites

- Docker and Docker Compose
- Kaggle API credentials (for dataset download)

### Setup

1. **Clone the repository**
   ```bash
   cd ecommerce-analytics-pipeline
   ```

2. **Create environment file**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your Kaggle credentials:
   ```
   KAGGLE_USERNAME=your_username
   KAGGLE_KEY=your_api_key
   ```

3. **Create required directories**
   ```bash
   mkdir -p logs plugins data/raw reports
   ```

4. **Set Airflow UID (Linux/Mac)**
   ```bash
   echo "AIRFLOW_UID=$(id -u)" >> .env
   ```

5. **Start the services**
   ```bash
   docker-compose up -d
   ```

6. **Access Airflow UI**
   - URL: http://localhost:8080
   - Username: `admin`
   - Password: `admin`

### Running the Pipeline

1. **Enable DAGs** in the Airflow UI

2. **Run in order**:
   1. Trigger `ingestion_dag` (manual trigger)
   2. Trigger `transformation_dag` after ingestion completes
   3. Trigger `analytics_dag` after transformation completes
   4. Trigger `reporting_dag` to generate reports

3. **View results**:
   - Check `reports/` directory for visualizations and PDF
   - Query the database to explore results:
     ```sql
     SELECT * FROM results.customer_segments LIMIT 10;
     SELECT * FROM results.hypothesis_tests;
     ```

### Alternative: Manual Dataset Download

If Kaggle API is not configured:

1. Download the dataset manually from Kaggle
2. Extract CSV files to `data/raw/` directory
3. Run the ingestion DAG (it will skip download if files exist)

## Skills Demonstrated

| Skill | How It's Used |
|-------|---------------|
| **SQL** | Schema design, staging → analytics transforms |
| **Python** | All pipeline code |
| **Pandas** | Data cleaning, feature engineering |
| **NumPy** | Numerical operations |
| **Scikit-learn** | K-Means clustering, Random Forest classification |
| **Scipy/Statsmodels** | Hypothesis testing |
| **Matplotlib/Seaborn** | All visualizations |
| **Apache Airflow** | Pipeline orchestration, 4 DAGs |
| **PostgreSQL** | Database layer |
| **Docker** | Containerization |

## Analytics Highlights

### RFM Analysis
Segments customers into groups like:
- Champions (best customers)
- Loyal Customers
- At Risk
- Lost

### Customer Segmentation
K-Means clustering with:
- Silhouette score evaluation
- Optimal cluster selection
- Behavioral profiling

### Churn Prediction
Random Forest model with:
- Cross-validation
- Feature importance analysis
- Risk categorization (Low/Medium/High)

### Hypothesis Tests
- Do late deliveries impact review scores?
- Are product category and price tier associated?
- Does spending differ across states?
- Is there correlation between reviews and order frequency?

## Testing

Run unit tests:
```bash
# Inside Docker container
docker exec -it airflow-scheduler pytest /opt/airflow/tests -v

# Or locally with proper Python path
cd ecommerce-analytics-pipeline
PYTHONPATH=src pytest tests/ -v
```

## Configuration

Key configuration options in `src/utils/config.py`:
- `CHURN_THRESHOLD_DAYS`: Days to consider customer churned (default: 90)
- `DEFAULT_N_CLUSTERS`: Number of customer segments (default: 5)
- `ALPHA`: Significance level for hypothesis tests (default: 0.05)

## Troubleshooting

### Common Issues

1. **Database connection errors**
   - Ensure PostgreSQL containers are running
   - Check connection settings in `.env`

2. **Kaggle download fails**
   - Verify Kaggle credentials in `.env`
   - Download dataset manually as fallback

3. **Memory issues**
   - Increase Docker memory allocation
   - Process data in smaller chunks

### Logs

- Airflow logs: `logs/` directory
- Container logs: `docker-compose logs -f [service_name]`

## Future Enhancements

- Add real-time data streaming
- Implement A/B testing framework
- Add dashboard with Streamlit or Dash
- Integrate with cloud services (AWS/GCP)
- Add more ML models (XGBoost, time series forecasting)

## License

This project is for educational and portfolio purposes.

## Author

Data Analytics Portfolio Project
