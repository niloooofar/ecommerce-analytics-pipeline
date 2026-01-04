-- Initialize database schemas for E-Commerce Analytics Pipeline

-- ============================================
-- STAGING SCHEMA (Raw data from CSV files)
-- ============================================
CREATE SCHEMA IF NOT EXISTS staging;

-- Orders table
CREATE TABLE IF NOT EXISTS staging.orders (
    order_id VARCHAR(50) PRIMARY KEY,
    customer_id VARCHAR(50),
    order_status VARCHAR(20),
    order_purchase_timestamp TIMESTAMP,
    order_approved_at TIMESTAMP,
    order_delivered_carrier_date TIMESTAMP,
    order_delivered_customer_date TIMESTAMP,
    order_estimated_delivery_date TIMESTAMP
);

-- Customers table
CREATE TABLE IF NOT EXISTS staging.customers (
    customer_id VARCHAR(50) PRIMARY KEY,
    customer_unique_id VARCHAR(50),
    customer_zip_code_prefix VARCHAR(10),
    customer_city VARCHAR(100),
    customer_state VARCHAR(10)
);

-- Products table
CREATE TABLE IF NOT EXISTS staging.products (
    product_id VARCHAR(50) PRIMARY KEY,
    product_category_name VARCHAR(100),
    product_name_length INT,
    product_description_length INT,
    product_photos_qty INT,
    product_weight_g INT,
    product_length_cm INT,
    product_height_cm INT,
    product_width_cm INT
);

-- Order items table
CREATE TABLE IF NOT EXISTS staging.order_items (
    order_id VARCHAR(50),
    order_item_id INT,
    product_id VARCHAR(50),
    seller_id VARCHAR(50),
    shipping_limit_date TIMESTAMP,
    price DECIMAL(10, 2),
    freight_value DECIMAL(10, 2),
    PRIMARY KEY (order_id, order_item_id)
);

-- Reviews table
CREATE TABLE IF NOT EXISTS staging.reviews (
    review_id VARCHAR(50) PRIMARY KEY,
    order_id VARCHAR(50),
    review_score INT,
    review_comment_title TEXT,
    review_comment_message TEXT,
    review_creation_date TIMESTAMP,
    review_answer_timestamp TIMESTAMP
);

-- Sellers table
CREATE TABLE IF NOT EXISTS staging.sellers (
    seller_id VARCHAR(50) PRIMARY KEY,
    seller_zip_code_prefix VARCHAR(10),
    seller_city VARCHAR(100),
    seller_state VARCHAR(10)
);

-- Category name translation
CREATE TABLE IF NOT EXISTS staging.category_translation (
    product_category_name VARCHAR(100) PRIMARY KEY,
    product_category_name_english VARCHAR(100)
);

-- ============================================
-- ANALYTICS SCHEMA (Cleaned and transformed)
-- ============================================
CREATE SCHEMA IF NOT EXISTS analytics;

-- Fact orders table
CREATE TABLE IF NOT EXISTS analytics.fact_orders (
    order_id VARCHAR(50) PRIMARY KEY,
    customer_id VARCHAR(50),
    customer_unique_id VARCHAR(50),
    order_status VARCHAR(20),
    order_date DATE,
    order_timestamp TIMESTAMP,
    delivery_date DATE,
    estimated_delivery_date DATE,
    delivery_days INT,
    estimated_delivery_days INT,
    is_late_delivery BOOLEAN,
    total_items INT,
    total_amount DECIMAL(10, 2),
    total_freight DECIMAL(10, 2),
    review_score INT,
    review_comment_length INT,
    seller_id VARCHAR(50),
    product_category VARCHAR(100),
    customer_city VARCHAR(100),
    customer_state VARCHAR(10)
);

-- Dimension customers table
CREATE TABLE IF NOT EXISTS analytics.dim_customers (
    customer_unique_id VARCHAR(50) PRIMARY KEY,
    customer_city VARCHAR(100),
    customer_state VARCHAR(10),
    first_order_date DATE,
    last_order_date DATE,
    order_count INT,
    total_spent DECIMAL(10, 2),
    avg_order_value DECIMAL(10, 2),
    avg_review_given FLOAT,
    avg_delivery_days FLOAT,
    total_late_deliveries INT
);

-- Dimension products table
CREATE TABLE IF NOT EXISTS analytics.dim_products (
    product_id VARCHAR(50) PRIMARY KEY,
    category_name VARCHAR(100),
    category_name_english VARCHAR(100),
    avg_price DECIMAL(10, 2),
    total_quantity_sold INT,
    total_revenue DECIMAL(10, 2),
    avg_review_score FLOAT,
    avg_freight_value DECIMAL(10, 2)
);

-- Dimension sellers table
CREATE TABLE IF NOT EXISTS analytics.dim_sellers (
    seller_id VARCHAR(50) PRIMARY KEY,
    seller_city VARCHAR(100),
    seller_state VARCHAR(10),
    total_orders INT,
    total_revenue DECIMAL(10, 2),
    avg_review_score FLOAT,
    avg_delivery_days FLOAT
);

-- ============================================
-- RESULTS SCHEMA (ML outputs and metrics)
-- ============================================
CREATE SCHEMA IF NOT EXISTS results;

-- Customer segments table
CREATE TABLE IF NOT EXISTS results.customer_segments (
    customer_unique_id VARCHAR(50) PRIMARY KEY,
    -- RFM scores
    recency_days INT,
    frequency INT,
    monetary DECIMAL(10, 2),
    rfm_recency_score INT,
    rfm_frequency_score INT,
    rfm_monetary_score INT,
    rfm_score VARCHAR(10),
    rfm_segment VARCHAR(50),
    -- Clustering
    cluster_id INT,
    cluster_name VARCHAR(50),
    -- Churn prediction
    churn_probability FLOAT,
    churn_risk VARCHAR(20),
    -- Metadata
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Model metrics table
CREATE TABLE IF NOT EXISTS results.model_metrics (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100),
    run_date DATE,
    metric_name VARCHAR(50),
    metric_value FLOAT,
    parameters JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model_name, run_date, metric_name)
);

-- Hypothesis tests results
CREATE TABLE IF NOT EXISTS results.hypothesis_tests (
    id SERIAL PRIMARY KEY,
    test_name VARCHAR(100),
    test_date DATE,
    null_hypothesis TEXT,
    alternative_hypothesis TEXT,
    test_type VARCHAR(50),
    test_statistic FLOAT,
    p_value FLOAT,
    alpha FLOAT DEFAULT 0.05,
    conclusion VARCHAR(50),
    interpretation TEXT,
    sample_size_1 INT,
    sample_size_2 INT,
    effect_size FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Feature importance table
CREATE TABLE IF NOT EXISTS results.feature_importance (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100),
    run_date DATE,
    feature_name VARCHAR(100),
    importance_score FLOAT,
    importance_rank INT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for better query performance
CREATE INDEX IF NOT EXISTS idx_fact_orders_customer ON analytics.fact_orders(customer_unique_id);
CREATE INDEX IF NOT EXISTS idx_fact_orders_date ON analytics.fact_orders(order_date);
CREATE INDEX IF NOT EXISTS idx_fact_orders_status ON analytics.fact_orders(order_status);
CREATE INDEX IF NOT EXISTS idx_customer_segments_cluster ON results.customer_segments(cluster_id);
CREATE INDEX IF NOT EXISTS idx_customer_segments_rfm ON results.customer_segments(rfm_segment);
CREATE INDEX IF NOT EXISTS idx_customer_segments_churn ON results.customer_segments(churn_risk);
