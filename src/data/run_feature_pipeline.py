#!/usr/bin/env python
"""
Standalone script to run the feature engineering pipeline.

This script orchestrates the complete ETL pipeline:
1. Extract raw transaction data from Postgres database
2. Apply feature engineering transformations
3. Load processed features to Feast feature stores

The pipeline supports both offline (training) and online (inference) stores.

Usage:
    python -m src.data.run_feature_pipeline [options]
    # Or if package is installed:
    python src/data/run_feature_pipeline.py [options]

Examples:
    # Default: extract all data, fit encodings, save to offline store only
    python -m src.data.run_feature_pipeline
    
    # Don't fit encodings (use existing fitted encodings)
    python -m src.data.run_feature_pipeline --no-fit
    
    # Load to both offline and online stores
    python -m src.data.run_feature_pipeline --online --offline
    
    # Load to online store only (for inference)
    python -m src.data.run_feature_pipeline --online --no-offline

Prerequisites:
    - Postgres container running (docker compose up -d postgres)
    - Raw data loaded into fraud_data table
    - Feast feature store initialized (feast apply)

Output:
    - Offline store: feast_repo/data/offline_store/transaction_features.parquet
    - Online store: Features materialized to Redis
"""

import argparse
import json
import os
from pathlib import Path

from src.utils.paths import PROJECT_ROOT, FEAST_FEATURE_FILE
from src.utils import str_to_bool
from src.etl.extract import extract_raw_data, get_offline_store_latest_timestamp
from src.etl.transform import FeatureEngineer
from src.etl.load import load_to_feast

def parse_args():
    """Parse command line arguments with detailed help."""
    parser = argparse.ArgumentParser(
        description="Run the feature engineering pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ARGUMENT DETAILS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

--fit [true|false]
    Whether to fit target encodings for categorical features.
    
    true (default):
        • Computes merchant/job fraud rates from current data
        • Use for initial load or when retraining models
        • Creates new encoding mappings
    
    false:
        • Uses previously fitted encodings
        • Use for inference/production pipeline
        • Falls back to default rate (0.005) for unseen categories
    
    Examples: --fit true, --fit false

--offline [true|false]
    Whether to save features to offline store (Parquet file).
    
    true (default):
        • Saves to feast_repo/data/offline_store/
        • Used for model training
        • Supports point-in-time correct lookups
        • Includes target variable (is_fraud)
    
    false:
        • Skips offline store
        • Use when only updating online store
    
    Examples: --offline true, --offline false

--online [true|false]
    Whether to materialize features to online store (Redis).
    
    Default: false (offline only)
    
    true:
        • Pushes features to Redis
        • Used for real-time inference
        • Does NOT include target variable
        • Supports low-latency lookups (<10ms)
    
    Examples: --online true, --online false

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COMMON WORKFLOWS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Initial Setup (first time):
  %(prog)s --fit true --offline true

Training Pipeline (daily/weekly):
  %(prog)s --fit true --offline true

Inference Pipeline (after training):
  %(prog)s --fit false --online true

Update Both Stores:
  %(prog)s --online true --offline true

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        """
    )
    
    # Transform arguments
    parser.add_argument(
        '--fit',
        type=str_to_bool,
        default=True,
        help='Fit encodings on the data: true/false (default: true)'
    )
    
    # Load arguments
    parser.add_argument(
        '--offline',
        type=str_to_bool,
        default=True,
        help='Save features to offline store (Parquet): true/false (default: true)'
    )
    parser.add_argument(
        '--online',
        type=str_to_bool,
        default=False,
        help='Materialize features to online store (Redis): true/false (default: false)'
    )
    parser.add_argument(
        '--incremental',
        type=str_to_bool,
        default=False,
        help='Only extract rows newer than the latest timestamp already in the offline store: true/false (default: false)'
    )
    parser.add_argument(
        '--create-dataset',
        type=str_to_bool,
        default=False,
        help='Automatically create LakeFS dataset after preprocessing (uses src/config.yaml): true/false (default: false)'
    )

    return parser.parse_args()

def main():
    """Main pipeline function with command line arguments."""
    # Check if running in production mode (Airflow) via PREPROCESS_CONFIG env var
    preprocess_config_json = os.getenv('PREPROCESS_CONFIG')
    
    if preprocess_config_json:
        # Production mode: Config passed from Airflow DAG (dag_config.yaml -> feature_engineering section)
        print("=" * 60)
        print("FEATURE ENGINEERING PIPELINE (PRODUCTION MODE)")
        print("=" * 60)
        print("[INFO] Using PRODUCTION configuration from Airflow (dag_config.yaml)")
        
        # Parse config from JSON
        config = json.loads(preprocess_config_json)
        
        # Extract settings from config
        sample_size = config.get('sample_size', 0)
        limit = None if sample_size == 0 else sample_size  # 0 means all data
        fit = config.get('fit_encoders', True)
        offline = config.get('save_offline', True)
        online = config.get('save_online', False)
        incremental = False  # Production always does a full extraction for safety
        create_dataset_flag = False  # Production doesn't auto-create datasets
        
    else:
        # Experimentation mode: Parse command line arguments
        print("=" * 60)
        print("FEATURE ENGINEERING PIPELINE (EXPERIMENTATION MODE)")
        print("=" * 60)
        print("[INFO] Using EXPERIMENTATION configuration from CLI arguments")
        
        args = parse_args()
        limit = None  # No limit in experimentation mode - process all data
        fit = args.fit
        offline = args.offline
        online = args.online
        incremental = args.incremental
        create_dataset_flag = args.create_dataset
    
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"\nConfiguration:")
    if limit:
        print(f"  • Sample size: {limit:,} most recent transactions")
    else:
        print(f"  • Sample size: ALL transactions")
    print(f"  • Fit encodings: {fit}")
    print(f"  • Incremental extraction: {incremental}")
    print(f"  • Save to offline store: {offline}")
    print(f"  • Save to online store: {online}")
    
    # Validation
    if not offline and not online:
        print("\n[ERROR]: At least one of --offline or --online must be enabled")
        print("   Use --offline (default) or --online or both")
        return None
    
    # Step 1: Extract
    since_timestamp = None
    if incremental:
        since_timestamp = get_offline_store_latest_timestamp(FEAST_FEATURE_FILE)
        if since_timestamp:
            print(f"\n[1/4] Incremental extraction: fetching rows after {since_timestamp}...")
        else:
            print(f"\n[1/4] No existing offline store found — falling back to full extraction...")
    elif limit:
        print(f"\n[1/4] Extracting {limit:,} most recent transactions from Postgres...")
    else:
        print(f"\n[1/4] Extracting all transactions from Postgres...")

    df = extract_raw_data(limit=limit, since_timestamp=since_timestamp)
    print(f"[DONE] Extracted {len(df):,} transactions")
    
    # Step 2: Transform
    print(f"\n[2/4] Applying feature engineering transformations (fit={fit})...")
    engineer = FeatureEngineer()
    df_features = engineer.transform(df, fit=fit)
    print(f"[DONE] Created {len(df_features.columns)} features for {len(df_features):,} transactions")
    
    # Step 3: Load
    stores = []
    if offline:
        stores.append("offline")
    if online:
        stores.append("online")
    
    print(f"\n[3/4] Loading features to Feast {' + '.join(stores)} store(s)...")
    load_to_feast(df_features, offline=offline, online=online)
    
    if offline:
        print(f"[DONE] Features saved to feast_repo/data/offline_store/")
    if online:
        print(f"[DONE] Features materialized to Redis online store")
    
    print("\n" + "=" * 60)
    print("[DONE] PIPELINE COMPLETE!")
    print("=" * 60)
    if limit:
        print(f"\nProcessed {len(df_features):,} most recent transactions (sample_size: {limit:,})")
    else:
        print(f"\nProcessed {len(df_features):,} transactions (all data)")
    print(f"Created {len(df_features.columns)} features")
    print(f"Features available in Feast {' + '.join(stores)} store(s)")
    
    # Step 4 (Optional): Create dataset if requested (Experimentation mode only)
    if create_dataset_flag:
        print("\n" + "=" * 60)
        print("[4/4] Creating LakeFS dataset from config...")
        print("=" * 60)
        
        try:
            import yaml
            from src.data.dataset_creator import DatasetCreator
            
            # Load config
            config_path = PROJECT_ROOT / "src" / "config.yaml"
            with open(config_path, 'r') as f:
                experiment_config = yaml.safe_load(f)
            
            dataset_config = experiment_config.get('dataset_creation', {})
            time_range = dataset_config.get('time_range', {})
            split_ratios = dataset_config.get('split_ratios', {})
            feast_raw = dataset_config.get('feast_parquet_path')
            feast_parquet_path = None
            if feast_raw:
                feast_parquet_path = Path(feast_raw)
                if not feast_parquet_path.is_absolute():
                    feast_parquet_path = PROJECT_ROOT / feast_parquet_path

            creator = DatasetCreator()
            result = creator.create_dataset(
                start_date=time_range.get('start_date'),
                end_date=time_range.get('end_date'),
                train_ratio=split_ratios.get('train', 0.6),
                val_ratio=split_ratios.get('val', 0.2),
                test_ratio=split_ratios.get('test', 0.2),
                random_seed=dataset_config.get('random_seed', 42),
                comment=dataset_config.get('comment', ''),
                feast_parquet_path=feast_parquet_path,
                stratify_column=dataset_config.get('stratify_column', 'is_fraud'),
            )
            
            print(f"\n[DONE] Dataset created: {result['dataset_id']}")
            print(f"   Set this in src/config.yaml: dataset_path: '{result['dataset_id']}'")
        except Exception as e:
            print(f"\n[WARNING] Dataset creation failed: {e}")
            print("   Continuing anyway...")
    
    print("")  # Add blank line
    
    return None  # Don't return dataframe to avoid printing issues


if __name__ == "__main__":
    import sys
    try:
        _ = main()  # Discard the dataframe to avoid printing issues
        print("")  # Add blank line for clean output
        sys.exit(0)  # Explicitly exit with success code
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

