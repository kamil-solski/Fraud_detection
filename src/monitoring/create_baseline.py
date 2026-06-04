#!/usr/bin/env python
"""
Create baseline reference profile for drift detection.

This script creates a WhyLogs reference profile from historical "known-good" data.
Run this ONCE when you have stable, representative data.

Usage:
    python -m src.monitoring.create_baseline
    python -m src.monitoring.create_baseline --n-samples 50000
"""

import argparse
import pandas as pd
from pathlib import Path
from src.utils.paths import FEAST_FEATURE_FILE, PROJECT_ROOT
from src.monitoring.drift_detector import DriftDetector


def main():
    """Create baseline reference profile from historical data."""
    parser = argparse.ArgumentParser(description='Create baseline reference profile')
    parser.add_argument(
        '--n-samples',
        type=int,
        default=50000,
        help='Number of samples to use for baseline (default: 50000)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for reference profile'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CREATE BASELINE REFERENCE PROFILE")
    print("=" * 60)
    
    # Check if feature data exists
    if not FEAST_FEATURE_FILE.exists():
        print(f"\n[ERROR] Feature file not found: {FEAST_FEATURE_FILE}")
        print("\nRun feature pipeline first:")
        print("  python -m src.data.run_feature_pipeline")
        return 1
    
    # Load historical data
    print(f"\n[1/3] Loading historical data from Feast...")
    df_full = pd.read_parquet(FEAST_FEATURE_FILE)
    print(f"[DONE] Loaded {len(df_full):,} total transactions")
    
    # Take first N samples as baseline (historical known-good data)
    baseline_df = df_full.head(args.n_samples)
    print(f"\n[2/3] Using {len(baseline_df):,} samples for baseline")
    print(f"  Date range: {baseline_df['trans_date_trans_time'].min()} to {baseline_df['trans_date_trans_time'].max()}")
    
    # Select feature columns (exclude metadata and labels)
    feature_columns = [
        col for col in baseline_df.columns 
        if col not in ['transaction_id', 'trans_date_trans_time', 'is_fraud', 'event_timestamp']
    ]
    
    baseline_features = baseline_df[feature_columns].copy()
    print(f"  Features: {len(feature_columns)}")
    print(f"  Columns: {', '.join(feature_columns[:5])}...")
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = PROJECT_ROOT / "feast_repo/data/reference_profiles/baseline_features.bin"
    
    # Create reference profile
    print(f"\n[3/3] Creating reference profile...")
    DriftDetector.create_reference_profile(
        data=baseline_features,
        output_path=output_path,
        description=f"Baseline reference profile from first {args.n_samples} transactions"
    )
    
    print("\n" + "=" * 60)
    print(" BASELINE REFERENCE PROFILE CREATED!")
    print("=" * 60)
    print(f"\nReference profile saved to:")
    print(f"  {output_path}")
    print(f"\nYou can now run drift monitoring:")
    print(f"  python -m src.data.run_monitoring")
    print(f"  docker exec fraud-airflow-scheduler airflow dags trigger feature_monitoring_pipeline")
    print()
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

