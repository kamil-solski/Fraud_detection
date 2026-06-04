"""Feature engineering transformations for fraud detection."""

import pandas as pd
import numpy as np
from typing import Dict


class FeatureEngineer:
    """
    Feature engineering pipeline for fraud detection.
    
    INSTRUCTIONS FOR MLE:
    When DS provides new features in notebook:
    1. Copy feature engineering logic from notebook to corresponding method
    2. Add new feature to appropriate method (temporal/geo/categorical)
    3. Update feast_repo/features.py with new fields
    4. Run: cd feast_repo && feast apply
    """
    
    def __init__(self):
        # Store encoding mappings for consistency
        self.merchant_fraud_rates: Dict[str, float] = {}
        self.job_fraud_rates: Dict[str, float] = {}
    
    def fit_encodings(self, df: pd.DataFrame) -> None:
        """
        Fit target encodings on training data.
        
        Args:
            df: DataFrame containing merchant, job, and is_fraud columns
        """
        self.merchant_fraud_rates = df.groupby('merchant')['is_fraud'].mean().to_dict()
        self.job_fraud_rates = df.groupby('job')['is_fraud'].mean().to_dict()
        print(f"Fitted encodings: {len(self.merchant_fraud_rates)} merchants, {len(self.job_fraud_rates)} jobs")
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract temporal features from transaction datetime.
        
        Features created:
        - hour: Hour of day (0-23)
        - dayofweek: Day of week (0=Monday, 6=Sunday)
        - month: Month (1-12)
        - is_weekend: Binary indicator for weekend
        - age: Customer age at transaction time
        """
        df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time']).dt.tz_localize('UTC')
        df['hour'] = df['trans_date_trans_time'].dt.hour
        df['dayofweek'] = df['trans_date_trans_time'].dt.dayofweek
        df['month'] = df['trans_date_trans_time'].dt.month
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        
        # Age calculation
        df['dob'] = pd.to_datetime(df['dob']).dt.tz_localize('UTC')
        df['age'] = (df['trans_date_trans_time'] - df['dob']).dt.days // 365
        
        return df
    
    def create_geo_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate geospatial features.
        
        Features created:
        - distance: Euclidean distance between customer and merchant locations
        """
        df['distance'] = np.sqrt(
            (df['lat'] - df['merch_lat'])**2 + 
            (df['long'] - df['merch_long'])**2
        )
        return df
    
    def create_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical variables.
        
        Features created:
        - merchant_enc: Target-encoded merchant (fraud rate)
        - job_enc: Target-encoded job (fraud rate)
        - gender_enc: Binary encoded gender (M=0, F=1)
        """
        # Target encoding (use fitted rates or calculate on-the-fly)
        df['merchant_enc'] = df['merchant'].map(self.merchant_fraud_rates).fillna(0.005)
        df['job_enc'] = df['job'].map(self.job_fraud_rates).fillna(0.005)
        df['gender_enc'] = df['gender'].map({'M': 0, 'F': 1})
        return df
    
    def create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform amount features.
        
        Features created:
        - amt_log: Log-transformed transaction amount
        """
        df['amt_log'] = np.log1p(df['amt'])
        return df
    
    def transform(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Main transformation pipeline.
        
        TO ADD NEW FEATURES (MLE instructions):
        1. Add method above (e.g., create_X_features)
        2. Call it here in pipeline
        3. Update selected_features list
        
        Args:
            df: Raw DataFrame from Postgres
            fit: Whether to fit encodings (True for initial/training data)
            
        Returns:
            Transformed DataFrame with engineered features
        """
        df = df.copy()
        
        # Fit encodings on training data
        if fit:
            self.fit_encodings(df)
        
        # Apply transformations. When laoding features keep in mind to stick to that categories for example: 
        df = self.create_temporal_features(df)  # "temporal_features:hour"
        df = self.create_geo_features(df)  # "geo_features:merch_long"
        df = self.create_categorical_features(df)  # "categorical_encoded_features:age"
        df = self.create_amount_features(df)  # etc...
        
        # Select final features for Feast
        selected_features = [
            'transaction_id', 'trans_date_trans_time',
            # Transaction base
            'amt_log', 'unix_time', 'distance',
            # Temporal
            'hour', 'dayofweek', 'month', 'is_weekend',
            # Geo
            'lat', 'long', 'merch_lat', 'merch_long',
            # Categorical encoded
            'merchant_enc', 'job_enc', 'gender_enc', 'age',
            # Target (for training only)
            'is_fraud'
        ]
        
        df = df[selected_features]
        df['created_timestamp'] = pd.Timestamp.now(tz='UTC')
        
        print(f"Transformed {len(df)} rows with {len(selected_features)} features")
        return df

# Local testing
if __name__ == "__main__":
    """
    Standalone testing mode for transform module.
    
    This is for developer testing only. Production usage imports these functions
    via run_feature_pipeline.py.
    
    Usage: python -m src.etl.transform --fit true --limit 100
    """
    import argparse
    from src.utils import str_to_bool
    
    parser = argparse.ArgumentParser(description="Test feature transformation")
    parser.add_argument("--limit", type=int, default=100, help="Number of rows to process")
    parser.add_argument("--fit", type=str_to_bool, default=True, 
                        help="Fit encoders: true/false (default: true)")
    args = parser.parse_args()
    
    try:
        from src.etl.extract import extract_raw_data
        
        print(f"Testing transformation with {args.limit} rows...")
        df = extract_raw_data(limit=args.limit)
        print(f"Extracted {len(df)} rows")
        
        engineer = FeatureEngineer()
        df_transformed = engineer.transform(df, fit=args.fit)
        
        print("\nTransformed data (first 5 rows):")
        print(df_transformed.head())
        print(f"\nOutput columns: {df_transformed.columns.tolist()}")
        print(f"\nShape: {df_transformed.shape}")
    except Exception as e:
        print(f"[ERROR] Transformation failed: {e}")
        import traceback
        traceback.print_exc()

