"""Create train/val/test splits from Feast offline store."""

import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, Optional
from sklearn.model_selection import train_test_split


class DatasetSplitter:
    """Create versioned dataset splits from Feast data."""
    
    def __init__(
        self,
        feast_parquet_path: Path,
        start_date: str,
        end_date: str,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        random_seed: int = 42,
        stratify_column: str = 'is_fraud'
    ):
        """
        Initialize splitter with configuration.
        
        Args:
            feast_parquet_path: Path to Feast offline store parquet file
            start_date: Start date for data filtering (YYYY-MM-DD)
            end_date: End date for data filtering (YYYY-MM-DD)
            train_ratio: Proportion of data for training (0-1)
            val_ratio: Proportion of data for validation (0-1)
            test_ratio: Proportion of data for testing (0-1)
            random_seed: Random seed for reproducibility
            stratify_column: Column to stratify by (maintain class balance)
        """
        self.feast_parquet_path = feast_parquet_path
        # Convert dates to UTC timezone-aware to match Feast data
        self.start_date = pd.to_datetime(start_date).tz_localize('UTC')
        self.end_date = pd.to_datetime(end_date).tz_localize('UTC')
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed
        self.stratify_column = stratify_column
        
        # Validate ratios sum to 1.0
        total_ratio = train_ratio + val_ratio + test_ratio
        assert abs(total_ratio - 1.0) < 0.01, f"Split ratios must sum to 1.0, got {total_ratio}"
    
    def load_time_range(self) -> pd.DataFrame:
        """
        Load data from Feast within specified time range.
        
        Returns:
            DataFrame filtered by time range
        """
        print(f"Loading data from {self.feast_parquet_path}...")
        df = pd.read_parquet(self.feast_parquet_path)
        
        # Convert timestamp column to datetime (UTC timezone-aware)
        df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'], utc=True)
        
        # Filter by time range
        mask = (df['trans_date_trans_time'] >= self.start_date) & \
               (df['trans_date_trans_time'] <= self.end_date)
        
        filtered_df = df[mask].copy()
        
        if len(filtered_df) == 0:
            raise ValueError(
                f"No data found in time range {self.start_date.date()} to {self.end_date.date()}. "
                f"Total rows in Feast: {len(df)}, "
                f"Date range in Feast: {df['trans_date_trans_time'].min().date()} to {df['trans_date_trans_time'].max().date()}"
            )
        
        print(f"Loaded {len(filtered_df):,} rows from {self.start_date.date()} to {self.end_date.date()}")
        print(f"Date range in filtered data: {filtered_df['trans_date_trans_time'].min()} to {filtered_df['trans_date_trans_time'].max()}")
        
        return filtered_df
    
    def create_splits(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create random stratified train/val/test splits.
        
        Args:
            df: DataFrame to split
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        print(f"Creating splits with ratios: train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio}")
        
        # Check if stratify column exists
        stratify_by = None
        if self.stratify_column in df.columns:
            stratify_by = df[self.stratify_column]
            print(f"Stratifying by '{self.stratify_column}' (fraud rate: {stratify_by.mean():.4f})")
        else:
            print(f"Warning: Stratify column '{self.stratify_column}' not found. Using random split.")
        
        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            df,
            test_size=(self.val_ratio + self.test_ratio),
            random_state=self.random_seed,
            stratify=stratify_by
        )
        
        # Second split: val vs test
        # Adjust val ratio relative to the temp dataset
        val_ratio_adjusted = self.val_ratio / (self.val_ratio + self.test_ratio)
        
        # Stratify on temp_df
        stratify_temp = None
        if self.stratify_column in temp_df.columns:
            stratify_temp = temp_df[self.stratify_column]
        
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_ratio_adjusted),
            random_state=self.random_seed,
            stratify=stratify_temp
        )
        
        print(f"Split sizes - Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,}")
        
        # Verify fraud rates are balanced
        if self.stratify_column in df.columns:
            print(f"Fraud rates - Train: {train_df[self.stratify_column].mean():.4f}, "
                  f"Val: {val_df[self.stratify_column].mean():.4f}, "
                  f"Test: {test_df[self.stratify_column].mean():.4f}")
        
        return train_df, val_df, test_df
    
    def get_statistics(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> Dict:
        """
        Calculate dataset statistics.
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            
        Returns:
            Dictionary with dataset statistics
        """
        stats = {
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
            'total_size': len(train_df) + len(val_df) + len(test_df),
            'total_features': len(train_df.columns),
            'feature_list': train_df.columns.tolist()
        }
        
        # Add fraud rate statistics if column exists
        if self.stratify_column in train_df.columns:
            stats.update({
                'train_fraud_rate': float(train_df[self.stratify_column].mean()),
                'val_fraud_rate': float(val_df[self.stratify_column].mean()),
                'test_fraud_rate': float(test_df[self.stratify_column].mean()),
                'overall_fraud_rate': float(
                    pd.concat([train_df, val_df, test_df])[self.stratify_column].mean()
                )
            })
        
        return stats

