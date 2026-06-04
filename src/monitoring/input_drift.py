"""
P(X) - Input Feature Distribution Drift Monitoring.

This module monitors the distribution of input features (without labels).
It's the most important drift type because it provides early warning
without needing ground truth labels.
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Tuple
from src.utils.paths import FEAST_FEATURE_FILE, PROJECT_ROOT
from .drift_detector import DriftDetector


class InputDriftMonitor:
    """Monitor input feature distribution P(X) for drift."""
    
    def __init__(self, reference_profile_path: Path = None, drift_threshold: float = 0.1):
        """
        Initialize input drift monitor.
        
        Args:
            reference_profile_path: Path to reference profile (default: auto-detect)
            drift_threshold: Threshold for drift detection
        """
        if reference_profile_path is None:
            reference_profile_path = PROJECT_ROOT / "feast_repo/data/reference_profiles/baseline_features.bin"
        
        self.detector = DriftDetector(
            reference_profile_path=reference_profile_path,
            drift_threshold=drift_threshold
        )
    
    def monitor(
        self, 
        feature_data: pd.DataFrame = None,
        n_recent: int = 10000
    ) -> Tuple[bool, Dict]:
        """
        Monitor input features for drift.
        
        Args:
            feature_data: Feature data to monitor (if None, loads from Feast)
            n_recent: Number of recent samples to monitor
        
        Returns:
            Tuple of (drift_detected: bool, drift_report: dict)
        """
        print("\n" + "=" * 60)
        print("P(X) - INPUT FEATURE DRIFT MONITORING")
        print("=" * 60)
        
        # Load feature data if not provided
        if feature_data is None:
            if not FEAST_FEATURE_FILE.exists():
                return False, {
                    'error': f'Feature file not found: {FEAST_FEATURE_FILE}',
                    'drift_detected': False,
                }
            
            print(f"[1/3] Loading features from Feast offline store...")
            df_full = pd.read_parquet(FEAST_FEATURE_FILE)
            feature_data = df_full.tail(n_recent)
            print(f"[DONE] Loaded {len(feature_data):,} recent transactions")
        
        # Select feature columns (exclude metadata)
        feature_columns = [
            col for col in feature_data.columns 
            if col not in ['transaction_id', 'trans_date_trans_time', 'is_fraud', 'event_timestamp']
        ]
        
        feature_data_clean = feature_data[feature_columns].copy()
        
        print(f"\n[2/3] Detecting drift in {len(feature_columns)} features...")
        print(f"  Drift threshold: {self.detector.drift_threshold}")
        
        # Detect drift
        drift_detected, drift_report = self.detector.detect_drift(
            current_data=feature_data_clean,
            feature_columns=feature_columns
        )
        
        print(f"\n[3/3] Drift Detection Results:")
        if drift_detected:
            print(f"  [WARNING]  DRIFT DETECTED!")
            print(f"  Drifted features: {drift_report['drifted_features_count']}/{drift_report['total_features_monitored']}")
            print(f"  Max drift score: {drift_report['summary']['max_drift_score']:.3f}")
            
            print(f"\n  Top drifted features:")
            for drifted in drift_report['drifted_features'][:5]:
                print(f"    - {drifted['feature']}: {drifted['drift_score']:.3f}")
        else:
            print(f"  [INFO] No significant drift detected")
            print(f"  Max drift score: {drift_report['summary']['max_drift_score']:.3f}")
        
        print("=" * 60)
        
        return drift_detected, drift_report

