#!/usr/bin/env python
"""
Integration test for ETL pipeline functionality.

This test verifies the complete ETL pipeline:
1. Database connection to PostgreSQL
2. Feature extraction from database
3. Feature transformation (engineering)
4. Feature loading to Feast offline store
5. Feature retrieval from Feast

Run with pytest (recommended):
    pytest tests/integration/test_etl_pipeline.py -v
    pytest tests/integration/test_etl_pipeline.py -v -s  # with output
    pytest tests/integration/test_etl_pipeline.py::test_database_connection  # single test
    
Or run as standalone script:
    python tests/integration/test_etl_pipeline.py
"""

import pytest
from pathlib import Path
from sqlalchemy import create_engine, text
import pandas as pd


@pytest.fixture(scope="module")
def db_engine():
    """Fixture for database engine."""
    engine = create_engine("postgresql://frauduser:fraudpass@localhost:5434/frauddb")
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def extracted_data(db_engine):
    """Fixture for extracted raw data."""
    from src.etl.extract import extract_raw_data
    df = extract_raw_data(limit=10)
    return df


@pytest.fixture(scope="module")
def transformed_data(extracted_data):
    """Fixture for transformed features."""
    from src.etl.transform import FeatureEngineer
    engineer = FeatureEngineer()
    df_transformed = engineer.transform(extracted_data, fit=True)
    return df_transformed


def test_database_connection(db_engine):
    """Test connection to Postgres database."""
    with db_engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM fraud_data"))
        count = result.fetchone()[0]
        
        assert count > 0, "Database should contain fraud_data records"
        print(f"✓ Connected to database with {count:,} rows")


def test_extraction(extracted_data):
    """Test data extraction from PostgreSQL."""
    assert extracted_data is not None, "Extracted data should not be None"
    assert len(extracted_data) > 0, "Should extract at least one row"
    assert len(extracted_data.columns) > 0, "Should have columns"
    
    # Check for required columns
    required_columns = ['transaction_id', 'trans_date_trans_time', 'is_fraud']
    for col in required_columns:
        assert col in extracted_data.columns, f"Missing required column: {col}"
    
    print(f"✓ Extracted {len(extracted_data)} rows with {len(extracted_data.columns)} columns")


def test_transformation(transformed_data):
    """Test feature transformation and engineering."""
    assert transformed_data is not None, "Transformed data should not be None"
    assert len(transformed_data) > 0, "Should have transformed rows"
    
    # Check for key engineered features
    expected_features = ['amt_log', 'hour', 'distance', 'merchant_enc', 'age']
    for feature in expected_features:
        assert feature in transformed_data.columns, f"Missing expected feature: {feature}"
    
    # Check for nulls
    nulls = transformed_data.isnull().sum().sum()
    assert nulls == 0, f"Should not have null values, found {nulls}"
    
    print(f"✓ Transformed {len(transformed_data)} rows, created {len(transformed_data.columns)} features")


def test_loading(transformed_data):
    """Test feature loading to Feast offline store."""
    from src.etl.load import load_to_feast
    
    # Load to offline store
    load_to_feast(transformed_data, offline=True, online=False)
    
    # Verify parquet file was created
    parquet_path = Path("feast_repo/data/offline_store/transaction_features.parquet")
    assert parquet_path.exists(), "Parquet file should be created"
    
    # Verify content
    saved_df = pd.read_parquet(parquet_path)
    assert len(saved_df) >= len(transformed_data), "All transformed data should be saved"
    
    print(f"✓ Features saved to offline store ({len(saved_df)} rows in parquet)")


def test_feast_retrieval():
    """Test feature retrieval from Feast feature store."""
    from feast import FeatureStore
    
    store = FeatureStore(repo_path="feast_repo")
    
    # Get sample transactions
    parquet_path = Path("feast_repo/data/offline_store/transaction_features.parquet")
    entity_df = pd.read_parquet(parquet_path)[
        ['transaction_id', 'trans_date_trans_time']
    ].head(5)
    entity_df = entity_df.rename(columns={'trans_date_trans_time': 'event_timestamp'})
    
    # Retrieve features
    features = store.get_historical_features(
        entity_df=entity_df,
        features=[
            "transaction_base_features:amt_log",
            "temporal_features:hour",
            "categorical_encoded_features:merchant_enc",
        ]
    ).to_df()
    
    # Assertions
    assert len(features) > 0, "Should retrieve feature rows"
    assert 'amt_log' in features.columns, "Should have amt_log feature"
    assert 'hour' in features.columns, "Should have hour feature"
    assert 'merchant_enc' in features.columns, "Should have merchant_enc feature"
    
    print(f"✓ Retrieved {len(features)} feature rows from Feast")


# Standalone execution support
def main():
    """
    Run tests as standalone script (without pytest).
    For pytest execution, use: pytest tests/integration/test_etl_pipeline.py -v
    """
    print("\n" + "="*70)
    print("ETL PIPELINE INTEGRATION TEST (Standalone Mode)")
    print("="*70)
    print("\nNOTE: For better test reporting, use pytest:")
    print("  pytest tests/integration/test_etl_pipeline.py -v -s\n")
    
    # Setup fixtures manually
    print("Setting up test fixtures...")
    engine = create_engine("postgresql://frauduser:fraudpass@localhost:5434/frauddb")
    
    try:
        from src.etl.extract import extract_raw_data
        from src.etl.transform import FeatureEngineer
        
        # Run tests
        print("\n" + "="*70)
        print("Test 1/5: Database Connection")
        print("="*70)
        test_database_connection(engine)
        
        print("\n" + "="*70)
        print("Test 2/5: Data Extraction")
        print("="*70)
        extracted = extract_raw_data(limit=10)
        test_extraction(extracted)
        
        print("\n" + "="*70)
        print("Test 3/5: Feature Transformation")
        print("="*70)
        engineer = FeatureEngineer()
        transformed = engineer.transform(extracted, fit=True)
        test_transformation(transformed)
        
        print("\n" + "="*70)
        print("Test 4/5: Feature Loading to Feast")
        print("="*70)
        test_loading(transformed)
        
        print("\n" + "="*70)
        print("Test 5/5: Feast Feature Retrieval")
        print("="*70)
        test_feast_retrieval()
        
        print("\n" + "="*70)
        print("✅ ALL TESTS PASSED!")
        print("="*70)
        print("\nNext steps:")
        print("  1. Run training: python -m src.cli")
        print("  2. View MLflow UI: http://localhost:5000")
        print("  3. View Jupyter: http://localhost:8888")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        engine.dispose()
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

