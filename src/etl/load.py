"""Load engineered features to Feast feature store."""

import pandas as pd
from feast import FeatureStore
from src.utils.paths import FEAST_REPO, FEAST_FEATURE_FILE


def load_to_feast(
    df: pd.DataFrame,
    offline: bool = True,
    online: bool = False,
    feast_repo_path: str = None,
    test_mode: bool = False
) -> None:
    """
    Load features to Feast offline and/or online stores.
    
    Args:
        df: DataFrame with engineered features
        offline: Whether to save to offline store (Parquet)
        online: Whether to materialize to online store (Redis)
        feast_repo_path: Path to Feast repository (defaults to project's feast_repo)
        test_mode: If True, save to test file without appending to production data
    """
    
    # Use default if not provided
    if feast_repo_path is None:
        feast_repo_path = str(FEAST_REPO)
    
    # Save to Parquet (Feast offline store)
    if offline:
        # Use different file for testing to avoid polluting production data
        if test_mode:
            parquet_path = FEAST_FEATURE_FILE.parent / "test_transaction_features.parquet"
            print(f"[TEST MODE] Using test file (will not affect production data)")
        else:
            parquet_path = FEAST_FEATURE_FILE  # Production file
        
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Only append to existing data in production mode
        if not test_mode and parquet_path.exists():
            existing_df = pd.read_parquet(parquet_path)
            df = pd.concat([existing_df, df], ignore_index=True)
            # Remove duplicates, keeping the latest version
            df = df.drop_duplicates(subset=['transaction_id'], keep='last')
            print(f"Appended to existing data. Total rows: {len(df)}")
        
        df.to_parquet(parquet_path, index=False)
        mode_str = "test" if test_mode else "offline"
        print(f"Saved {len(df)} rows to {mode_str} store: {parquet_path}")
    
    # Materialize to online store (Redis)
    if online:
        store = FeatureStore(repo_path=feast_repo_path)
        
        # Materialize features to online store
        store.materialize(
            start_date=df['trans_date_trans_time'].min().to_pydatetime(),
            end_date=df['trans_date_trans_time'].max().to_pydatetime()
        )
        print("Materialized features to online store (Redis)")


if __name__ == "__main__":
    """
    Standalone testing of load module.
    
    Usage: python -m src.etl.load [options]
    """
    import argparse
    from src.utils import str_to_bool
    
    parser = argparse.ArgumentParser(
        description="Test loading features to Feast stores",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.etl.load                        # Test with 10 rows, offline only
  python -m src.etl.load --limit 100 --online true  # Test 100 rows to both stores
  python -m src.etl.load --online true --offline false # Test online store only
  
Note: Test mode automatically saves to test_transaction_features.parquet
      to avoid modifying production data.
        """
    )
    parser.add_argument('--limit', type=int, default=10, help='Number of rows to test with')
    parser.add_argument('--offline', type=str_to_bool, default=True, 
                        help='Load to offline store: true/false (default: true)')
    parser.add_argument('--online', type=str_to_bool, default=False, 
                        help='Load to online store: true/false (default: false)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("TESTING: ETL Load Module")
    print("=" * 60)
    
    try:
        from src.etl.extract import extract_raw_data
        from src.etl.transform import FeatureEngineer
        
        print(f"\n[1/3] Extracting {args.limit} rows for testing...")
        df = extract_raw_data(limit=args.limit)
        print(f"[INFO] Extracted {len(df)} rows")
        
        print(f"\n[2/3] Transforming data...")
        engineer = FeatureEngineer()
        df_transformed = engineer.transform(df, fit=True)
        print(f"[INFO] Transformed to {len(df_transformed.columns)} features")
        
        print(f"\n[3/3] Loading to Feast (offline={args.offline}, online={args.online})...")
        load_to_feast(df_transformed, offline=args.offline, online=args.online, test_mode=True)
        
        print(f"\n[DONE] Successfully loaded features to test store")
        
        # Verify test file
        if args.offline:
            test_file = FEAST_FEATURE_FILE.parent / "test_transaction_features.parquet"  # test file is for testing and prototyping in prototype.ipynb
            if test_file.exists():
                saved_df = pd.read_parquet(test_file)
                print(f"[DONE] Verified test file: {len(saved_df)} rows saved")
                print(f"[DONE] Test file location: {test_file}")
            else:
                print(f"[WARNING] Test file not found: {test_file}")
            
    except Exception as e:
        print(f"\n[ERROR] Loading failed: {e}")
        import traceback
        traceback.print_exc()

