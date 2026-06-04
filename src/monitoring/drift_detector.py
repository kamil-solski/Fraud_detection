"""
Core drift detection logic using WhyLogs.

This module provides statistical drift detection by comparing
current data distributions against baseline reference profiles.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import pandas as pd
import whylogs as why
from whylogs.core.constraints import ConstraintsBuilder
from whylogs.core.constraints.factories import distribution_metrics


class DriftDetector:
    """Detect data drift using WhyLogs statistical tests."""
    
    def __init__(self, reference_profile_path: Path, drift_threshold: float = 0.1):
        """
        Initialize drift detector.
        
        Args:
            reference_profile_path: Path to baseline WhyLogs profile
            drift_threshold: Threshold for drift detection (0.0 to 1.0)
                           Lower = more sensitive to drift
        """
        self.reference_profile_path = reference_profile_path
        self.drift_threshold = drift_threshold
        self.reference_profile = None
        
        if reference_profile_path.exists():
            self.reference_profile = why.read(str(reference_profile_path)).view()
            print(f"[INFO] Loaded reference profile from {reference_profile_path}")
        else:
            print(f"[WARNING] Reference profile not found at {reference_profile_path}")
    
    def detect_drift(
        self, 
        current_data: pd.DataFrame,
        feature_columns: Optional[List[str]] = None
    ) -> Tuple[bool, Dict]:
        """
        Detect drift between reference and current data.
        
        Args:
            current_data: Current data to check for drift
            feature_columns: Specific columns to monitor (default: all numeric)
        
        Returns:
            Tuple of (drift_detected: bool, drift_report: dict)
        """
        if self.reference_profile is None:
            return False, {
                'error': 'No reference profile available',
                'drift_detected': False,
                'timestamp': datetime.now().isoformat()
            }
        
        # Profile current data
        current_profile = why.log(current_data).profile()
        current_view = current_profile.view()
        
        # Select features to monitor
        if feature_columns is None:
            feature_columns = current_data.select_dtypes(include=['number']).columns.tolist()
        
        # Compute drift metrics for each feature
        drift_detected = False
        drifted_features = []
        feature_drift_scores = {}
        
        for feature in feature_columns:
            if feature not in current_view.get_columns():
                continue
                
            # Get distribution metrics from both profiles
            ref_col = self.reference_profile.get_column(feature)
            curr_col = current_view.get_column(feature)
            
            if ref_col is None or curr_col is None:
                continue
            
            # Extract summary statistics for comparison
            ref_stats = ref_col.to_summary_dict()
            curr_stats = curr_col.to_summary_dict()
            
            # Simple drift detection using mean and stddev
            drift_score = self._calculate_drift_score(ref_stats, curr_stats)
            feature_drift_scores[feature] = drift_score
            
            if drift_score > self.drift_threshold:
                drift_detected = True
                drifted_features.append({
                    'feature': feature,
                    'drift_score': drift_score,
                    'reference_mean': ref_stats.get('mean', 'N/A'),
                    'current_mean': curr_stats.get('mean', 'N/A'),
                })
        
        # Build comprehensive drift report
        drift_report = {
            'drift_detected': drift_detected,
            'drift_threshold': self.drift_threshold,
            'timestamp': datetime.now().isoformat(),
            'total_features_monitored': len(feature_columns),
            'drifted_features_count': len(drifted_features),
            'drifted_features': drifted_features,
            'all_drift_scores': feature_drift_scores,
            'summary': {
                'max_drift_score': max(feature_drift_scores.values()) if feature_drift_scores else 0.0,
                'avg_drift_score': sum(feature_drift_scores.values()) / len(feature_drift_scores) if feature_drift_scores else 0.0,
            }
        }
        
        return drift_detected, drift_report
    
    def _calculate_drift_score(self, ref_stats: Dict, curr_stats: Dict) -> float:
        """
        Calculate drift score between reference and current statistics.
        
        Uses normalized difference in means relative to standard deviation.
        This is similar to Cohen's d effect size.
        """
        try:
            ref_mean = ref_stats.get('mean', 0)
            curr_mean = curr_stats.get('mean', 0)
            ref_stddev = ref_stats.get('stddev', 1)
            
            if ref_stddev == 0:
                return 0.0
            
            # Normalized difference (similar to Cohen's d)
            drift_score = abs(curr_mean - ref_mean) / ref_stddev
            
            return min(drift_score, 1.0)  # Cap at 1.0
            
        except (KeyError, TypeError, ZeroDivisionError):
            return 0.0
    
    @staticmethod
    def create_reference_profile(
        data: pd.DataFrame,
        output_path: Path,
        description: str = "Baseline reference profile"
    ) -> None:
        """
        Create and save a reference profile from baseline data.
        
        Args:
            data: Baseline data (known-good data)
            output_path: Where to save the reference profile
            description: Description of the baseline
        """
        print(f"\n[INFO] Creating reference profile...")
        print(f"  Data shape: {data.shape}")
        print(f"  Output: {output_path}")
        
        # Create profile
        profile = why.log(data).profile()
        
        # Save to disk
        output_path.parent.mkdir(parents=True, exist_ok=True)
        profile.view().write(str(output_path))
        
        # Save metadata
        metadata = {
            'description': description,
            'created_at': datetime.now().isoformat(),
            'n_rows': len(data),
            'n_columns': len(data.columns),
            'columns': data.columns.tolist(),
        }
        
        metadata_path = output_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"[DONE] Reference profile saved to {output_path}")
        print(f"[DONE] Metadata saved to {metadata_path}")

