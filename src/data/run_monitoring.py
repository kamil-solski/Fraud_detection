#!/usr/bin/env python
"""
Standalone script to monitor features for data drift using WhyLogs.

This script:
1. Loads recent feature data from Feast offline store
2. Detects P(X) drift using statistical comparison with baseline
3. Saves drift report for Airflow to analyze
4. Optionally uploads profiles to WhyLabs (if credentials provided)

Prerequisites:
    pip install 'whylogs[whylabs]'
    
    Create baseline reference profile first:
    python -m src.monitoring.create_baseline
    
    Optional - WhyLabs upload:
    export WHYLABS_DEFAULT_ORG_ID="your-org-id"
    export WHYLABS_API_KEY="your-api-key"
    export WHYLABS_DEFAULT_DATASET_ID="your-dataset-id"

Usage:
    python -m src.data.run_monitoring
    # Or if package is installed:
    python src/data/run_monitoring.py
"""

import json
import os
import pandas as pd
from datetime import datetime
from pathlib import Path
from src.utils.paths import PROJECT_ROOT, FEAST_FEATURE_FILE
from src.monitoring.input_drift import InputDriftMonitor


def main():
    """Run feature monitoring with drift detection."""
    # Check if running in production mode (Airflow) via MONITORING_CONFIG env var
    monitoring_config_json = os.getenv('MONITORING_CONFIG')
    
    if monitoring_config_json:
        # Production mode: Config passed from Airflow DAG (dag_config.yaml -> monitoring section)
        print("=" * 60)
        print("FEATURE MONITORING & DRIFT DETECTION (PRODUCTION MODE)")
        print("=" * 60)
        print("[INFO] Using PRODUCTION configuration from Airflow (dag_config.yaml)")
        
        # Parse config from JSON
        config = json.loads(monitoring_config_json)
        
        # Extract settings from config
        sample_size = config.get('sample_size', 10000)
        drift_threshold = config.get('drift_threshold', 0.1)
        enable_whylabs = config.get('enable_whylabs', False)
        
    else:
        # Experimentation mode: Use defaults
        print("=" * 60)
        print("FEATURE MONITORING & DRIFT DETECTION (EXPERIMENTATION MODE)")
        print("=" * 60)
        print("[INFO] Using EXPERIMENTATION configuration (defaults)")
        
        sample_size = 10000
        drift_threshold = 0.1
        enable_whylabs = False
    
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"\nConfiguration:")
    print(f"  • Sample size: {sample_size:,} transactions")
    print(f"  • Drift threshold: {drift_threshold}")
    print(f"  • WhyLabs upload: {enable_whylabs}")
    
    # Check if data exists
    if not FEAST_FEATURE_FILE.exists():
        print("\n[ERROR] No feature data found!")
        print(f"  Expected: {FEAST_FEATURE_FILE}")
        print("\n  Run feature pipeline first:")
        print("    python -m src.data.run_feature_pipeline")
        return 1
    
    # Check if baseline profile exists
    baseline_path = PROJECT_ROOT / "feast_repo/data/reference_profiles/baseline_features.bin"
    if not baseline_path.exists():
        print("\n[ERROR] Baseline reference profile not found!")
        print(f"  Expected: {baseline_path}")
        print("\n  Create baseline profile first:")
        print("    python -m src.monitoring.create_baseline")
        return 1
    
    # Initialize drift monitor with configured threshold
    print(f"\n[1/3] Initializing drift monitor...")
    drift_monitor = InputDriftMonitor(
        reference_profile_path=baseline_path,
        drift_threshold=drift_threshold
    )
    
    # Run P(X) drift detection with configured sample size
    print(f"[2/3] Running drift detection on {sample_size:,} recent transactions...")
    drift_detected, drift_report = drift_monitor.monitor(n_recent=sample_size)
    
    # Save drift report for Airflow
    drift_reports_dir = PROJECT_ROOT / "experiments/drift_reports"
    drift_reports_dir.mkdir(parents=True, exist_ok=True)
    
    report_filename = f"drift_{datetime.now():%Y%m%d_%H%M%S}.json"
    report_path = drift_reports_dir / report_filename
    
    with open(report_path, 'w') as f:
        json.dump(drift_report, f, indent=2)
    
    print(f"[3/3] Drift report saved to: {report_path}")
    
    # Optional: Upload to WhyLabs if enabled and credentials are set
    if enable_whylabs:
        try:
            if all([
                os.getenv('WHYLABS_DEFAULT_ORG_ID'),
                os.getenv('WHYLABS_API_KEY'),
                os.getenv('WHYLABS_DEFAULT_DATASET_ID')
            ]):
                print(f"\n[WHYLABS] Uploading profile to WhyLabs...")
                import whylogs as why
                
                # Load recent data
                df_full = pd.read_parquet(FEAST_FEATURE_FILE)
                recent_df = df_full.tail(sample_size)
                
                # Select feature columns
                feature_columns = [
                    col for col in recent_df.columns 
                    if col not in ['transaction_id', 'trans_date_trans_time', 'is_fraud', 'event_timestamp']
                ]
                
                # Create and upload profile
                results = why.log(recent_df[feature_columns])
                results.writer("whylabs").write()
                print(f"[WHYLABS] Successfully uploaded to WhyLabs!")
            else:
                print(f"\n[WARNING] WhyLabs enabled but credentials not set - skipping upload")
                
        except Exception as e:
            print(f"\n[WARNING] WhyLabs upload failed: {e}")
            print(f"  Continuing without WhyLabs upload...")
    else:
        print(f"\n[INFO] WhyLabs upload disabled in configuration")
    
    print("\n" + "=" * 60)
    print("[DONE] MONITORING COMPLETE!")
    print("=" * 60)
    print(f"\nMonitored {sample_size:,} most recent transactions")
    if drift_detected:
        print("[WARNING]  DRIFT DETECTED - Review drift report for details")
    else:
        print("[DONE] No significant drift detected")
    
    # Return 0 for success, 1 for failure (for Docker exit codes)
    return 0 if not drift_detected else 0  # Always return 0, drift is not an error


if __name__ == "__main__":
    import sys
    sys.exit(main())

