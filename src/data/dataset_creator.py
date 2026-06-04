"""High-level dataset creation with LakeFS versioning."""

import json
import uuid
import shutil
import yaml
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any
from src.data.dataset_splitter import DatasetSplitter
from src.lakefs.client import LakeFSClient
from src.utils.paths import PROJECT_ROOT


class DatasetCreator:
    """Create and version datasets in LakeFS."""
    
    def __init__(self, lakefs_client: LakeFSClient = None):
        """
        Initialize DatasetCreator.
        
        Args:
            lakefs_client: Optional LakeFSClient instance
        """
        self.lakefs = lakefs_client or LakeFSClient()
        self.metadata_dir = PROJECT_ROOT / "experiments" / "datasets" / "metadata"
        self.cache_dir = PROJECT_ROOT / "experiments" / "datasets" / "cache"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _compute_dataset_hash(
        self,
        start_date: str,
        end_date: str,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        random_seed: int,
        stratify_column: str = "is_fraud",
    ) -> str:
        """
        Compute a hash of dataset parameters for duplicate detection.
        
        Args:
            start_date: Start date string
            end_date: End date string
            train_ratio: Training split ratio
            val_ratio: Validation split ratio
            test_ratio: Test split ratio
            random_seed: Random seed for reproducibility
            stratify_column: Column used for stratified splits
            
        Returns:
            MD5 hash of parameters (first 12 chars)
        """
        import hashlib

        params_str = (
            f"{start_date}|{end_date}|{train_ratio}|{val_ratio}|"
            f"{test_ratio}|{random_seed}|{stratify_column}"
        )
        return hashlib.md5(params_str.encode()).hexdigest()[:12]

    def find_existing_dataset(
        self,
        start_date: str,
        end_date: str,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        random_seed: int,
        stratify_column: str = "is_fraud",
    ) -> Optional[Dict]:
        """
        Check if a dataset with the same parameters already exists.
        
        Args:
            start_date: Start date string
            end_date: End date string
            train_ratio: Training split ratio
            val_ratio: Validation split ratio
            test_ratio: Test split ratio
            random_seed: Random seed
            stratify_column: Stratification column (must match saved metadata)
            
        Returns:
            Dataset metadata dict if found, None otherwise
        """
        param_hash = self._compute_dataset_hash(
            start_date,
            end_date,
            train_ratio,
            val_ratio,
            test_ratio,
            random_seed,
            stratify_column,
        )

        # Search through existing metadata files
        if not self.metadata_dir.exists():
            return None

        for metadata_file in self.metadata_dir.glob("*.json"):
            try:
                with open(metadata_file, "r") as f:
                    metadata = json.load(f)

                tr = metadata.get("time_range", {})
                sc = metadata.get("split_config", {})
                # Older metadata may have used different key names; be defensive
                st = sc.get("stratify_column", "is_fraud")
                existing_hash = self._compute_dataset_hash(
                    tr["start_date"],
                    tr["end_date"],
                    sc.get("train_ratio", 0.6),
                    sc.get("val_ratio", 0.2),
                    sc.get("test_ratio", 0.2),
                    sc.get("random_seed", metadata.get("random_seed", 42)),
                    st,
                )

                if existing_hash == param_hash:
                    return metadata
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

        return None
    
    def create_dataset(
        self,
        start_date: str,
        end_date: str,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        random_seed: int = 42,
        comment: str = "",
        feast_parquet_path: Path = None,
        stratify_column: str = "is_fraud",
    ) -> Dict:
        """
        Create versioned dataset splits and upload to LakeFS.
        
        Args:
            start_date: Start date for data filtering (YYYY-MM-DD)
            end_date: End date for data filtering (YYYY-MM-DD)
            train_ratio: Proportion for training (0-1)
            val_ratio: Proportion for validation (0-1)
            test_ratio: Proportion for testing (0-1)
            random_seed: Random seed for reproducibility
            comment: Optional description/comment for the dataset
            feast_parquet_path: Optional path to Feast parquet file
            stratify_column: Column for stratified train/val/test splits
            
        Returns:
            Dictionary with dataset_id, commit_hash, and metadata
        """
        print("\n" + "="*70)
        print("CREATING DATASET")
        print("="*70)
        
        # Check for existing dataset with same parameters
        existing = self.find_existing_dataset(
            start_date,
            end_date,
            train_ratio,
            val_ratio,
            test_ratio,
            random_seed,
            stratify_column,
        )
        if existing:
            print(f"\n[INFO] Dataset with these parameters already exists!")
            print(f"   Dataset ID: {existing['dataset_id']}")
            print(f"   Created at: {existing['created_at']}")
            print(f"   LakeFS Commit: {existing['lakefs_commit']}")
            print(f"   Total samples: {existing['statistics']['total_size']:,}")
            if existing.get('comment'):
                print(f"   Comment: {existing['comment']}")
            print(f"\n   Reusing existing dataset instead of creating duplicate.")
            print("="*70)
            return existing
        
        # Generate unique dataset ID
        dataset_id = f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        print(f"Dataset ID: {dataset_id}")
        
        # Default Feast path
        if feast_parquet_path is None:
            feast_parquet_path = PROJECT_ROOT / "feast_repo" / "data" / "offline_store" / "transaction_features.parquet"
        
        if not feast_parquet_path.exists():
            raise FileNotFoundError(
                f"Feast parquet file not found: {feast_parquet_path}\n"
                f"Please run feature engineering pipeline first."
            )
        
        # Create splits
        print(f"\nStep 1: Creating splits from Feast data...")
        splitter = DatasetSplitter(
            feast_parquet_path=feast_parquet_path,
            start_date=start_date,
            end_date=end_date,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            stratify_column=stratify_column,
        )
        
        df = splitter.load_time_range()
        train_df, val_df, test_df = splitter.create_splits(df)
        statistics = splitter.get_statistics(train_df, val_df, test_df)
        
        # Save splits to temporary location
        print(f"\nStep 2: Saving splits to temporary location...")
        temp_dir = PROJECT_ROOT / "experiments" / "datasets" / "temp" / dataset_id
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        train_path = temp_dir / "train.parquet"
        val_path = temp_dir / "val.parquet"
        test_path = temp_dir / "test.parquet"
        
        train_df.to_parquet(train_path, index=False)
        val_df.to_parquet(val_path, index=False)
        test_df.to_parquet(test_path, index=False)
        print(f"  Saved: {train_path}")
        print(f"  Saved: {val_path}")
        print(f"  Saved: {test_path}")
        
        # Ensure LakeFS repository exists
        print(f"\nStep 3: Connecting to LakeFS...")
        self.lakefs.ensure_repository()
        
        # Upload to LakeFS
        print(f"\nStep 4: Uploading to LakeFS...")
        lakefs_base = f"datasets/{dataset_id}"
        
        upload_success = all([
            self.lakefs.upload_file(train_path, f"{lakefs_base}/train.parquet"),
            self.lakefs.upload_file(val_path, f"{lakefs_base}/val.parquet"),
            self.lakefs.upload_file(test_path, f"{lakefs_base}/test.parquet")
        ])
        
        if not upload_success:
            raise Exception("Failed to upload one or more files to LakeFS")
        
        # Commit to LakeFS
        print(f"\nStep 5: Committing to LakeFS...")
        commit_message = f"Create dataset {dataset_id}: {start_date} to {end_date}"
        if comment:
            commit_message += f"\n\nComment: {comment}"
        
        commit_hash = self.lakefs.commit(
            branch='main',
            message=commit_message,
            metadata={
                'dataset_id': dataset_id,
                'start_date': start_date,
                'end_date': end_date,
                'split_ratios': f"{train_ratio}/{val_ratio}/{test_ratio}",
                'random_seed': str(random_seed),
                'total_rows': str(statistics['total_size']),
                'comment': comment or ''
            }
        )
        
        if not commit_hash:
            raise Exception("Failed to commit to LakeFS")
        
        # Save metadata locally
        print(f"\nStep 6: Saving metadata...")
        metadata = {
            'dataset_id': dataset_id,
            'created_at': datetime.now().isoformat(),
            'lakefs_commit': commit_hash,
            'lakefs_path': lakefs_base,
            'time_range': {
                'start_date': start_date,
                'end_date': end_date
            },
            'split_config': {
                'train_ratio': train_ratio,
                'val_ratio': val_ratio,
                'test_ratio': test_ratio,
                'random_seed': random_seed,
                'stratify_column': stratify_column,
            },
            'statistics': statistics,
            'comment': comment,
            'feast_source': str(feast_parquet_path)
        }
        
        metadata_path = self.metadata_dir / f"{dataset_id}.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"  Metadata saved: {metadata_path}")
        
        # Cleanup temp files
        shutil.rmtree(temp_dir)
        print(f"\n  Cleaned up temporary files")
        
        print("\n" + "="*70)
        print("DATASET CREATED SUCCESSFULLY!")
        print("="*70)
        print(f"Dataset ID:     {dataset_id}")
        print(f"LakeFS Commit:  {commit_hash}")
        print(f"Metadata:       {metadata_path}")
        print(f"Total Samples:  {statistics['total_size']:,}")
        print(f"Train:          {statistics['train_size']:,}")
        print(f"Val:            {statistics['val_size']:,}")
        print(f"Test:           {statistics['test_size']:,}")
        print("="*70 + "\n")
        
        return {
            'dataset_id': dataset_id,
            'commit_hash': commit_hash,
            'metadata_path': str(metadata_path),
            'metadata': metadata
        }
    
    def load_dataset(
        self,
        dataset_id: str = None,
        commit_hash: str = None
    ) -> Dict[str, Path]:
        """
        Load dataset from LakeFS by ID or commit hash.
        
        Downloads dataset files to local cache if not already present.
        
        Args:
            dataset_id: Dataset ID to load
            commit_hash: Specific commit to load (optional, uses ID's commit if not provided)
            
        Returns:
            Dictionary with paths to train/val/test parquet files
        """
        if not dataset_id and not commit_hash:
            raise ValueError("Must provide either dataset_id or commit_hash")
        
        # Load metadata to get commit hash if not provided
        if dataset_id and not commit_hash:
            metadata_path = self.metadata_dir / f"{dataset_id}.json"
            if not metadata_path.exists():
                raise FileNotFoundError(f"Metadata not found for dataset: {dataset_id}")
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            commit_hash = metadata['lakefs_commit']
            lakefs_base = metadata['lakefs_path']
        elif commit_hash:
            # If only commit hash provided, we need to find the dataset_id
            # For now, use commit hash as cache key
            lakefs_base = f"datasets/{commit_hash}"
        
        # Check cache
        cache_dir = self.cache_dir / (dataset_id or commit_hash)
        train_path = cache_dir / "train.parquet"
        val_path = cache_dir / "val.parquet"
        test_path = cache_dir / "test.parquet"
        
        # Download if not in cache
        if not all([train_path.exists(), val_path.exists(), test_path.exists()]):
            print(f"Downloading dataset from LakeFS (commit: {commit_hash})...")
            cache_dir.mkdir(parents=True, exist_ok=True)
            
            self.lakefs.download_file(
                f"{lakefs_base}/train.parquet",
                train_path,
                commit=commit_hash
            )
            self.lakefs.download_file(
                f"{lakefs_base}/val.parquet",
                val_path,
                commit=commit_hash
            )
            self.lakefs.download_file(
                f"{lakefs_base}/test.parquet",
                test_path,
                commit=commit_hash
            )
            print("Download complete!")
        else:
            print(f"Using cached dataset: {cache_dir}")
        
        return {
            'train': train_path,
            'val': val_path,
            'test': test_path
        }
    
    def list_datasets(self) -> List[Dict]:
        """
        List all created datasets with metadata.
        
        Returns:
            List of dataset metadata dictionaries, sorted by creation time (newest first)
        """
        datasets = []
        for metadata_file in self.metadata_dir.glob("*.json"):
            try:
                with open(metadata_file, 'r') as f:
                    datasets.append(json.load(f))
            except Exception as e:
                print(f"Warning: Could not load metadata from {metadata_file}: {e}")
        
        return sorted(datasets, key=lambda x: x.get('created_at', ''), reverse=True)


# ============================================================================
# CLI — config-first (edit src/config.yaml → dataset_creation)
# ============================================================================

def _default_config_path() -> Path:
    return PROJECT_ROOT / "src" / "config.yaml"


def _load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path}\n"
            f"Create it or pass --config /path/to/config.yaml"
        )
    with open(config_path, "r") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _resolve_feast_parquet(dataset_config: Dict[str, Any]) -> Optional[Path]:
    """Optional override path from config; default is handled inside create_dataset."""
    raw = dataset_config.get("feast_parquet_path")
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def main() -> None:
    """CLI: subcommands read defaults from src/config.yaml (dataset_creation)."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description=(
            "Create and list versioned train/val/test datasets (Feast offline store → LakeFS).\n"
            "Edit dataset_creation in src/config.yaml — avoid long CLI commands."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create dataset (uses dataset_creation in src/config.yaml)
  python -m src.data.dataset_creator create

  # Same, custom config path
  python -m src.data.dataset_creator create --config /app/src/config.yaml

  # List datasets
  python -m src.data.dataset_creator list

  # Print dataset_creation-related settings
  python -m src.data.dataset_creator show-config

Docker (preprocess service):
  docker compose --profile ml-pipeline run --rm preprocess create-dataset create
  docker compose --profile ml-pipeline run --rm preprocess create-dataset list
        """,
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    create_p = subparsers.add_parser(
        "create",
        help="Create a new dataset using dataset_creation from config",
    )
    create_p.add_argument(
        "--config",
        type=str,
        default=None,
        help=f"Path to YAML config (default: {_default_config_path()})",
    )

    list_p = subparsers.add_parser("list", help="List datasets (local metadata)")

    show_p = subparsers.add_parser(
        "show-config",
        help="Print dataset_creation section from config",
    )
    show_p.add_argument(
        "--config",
        type=str,
        default=None,
        help=f"Path to YAML config (default: {_default_config_path()})",
    )

    args = parser.parse_args()

    if args.command == "create":
        config_path = Path(args.config) if args.config else _default_config_path()
        try:
            config = _load_config(config_path)
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            sys.exit(1)

        dataset_config = config.get("dataset_creation", {})
        time_range = dataset_config.get("time_range", {})
        split_ratios = dataset_config.get("split_ratios", {})

        start_date = time_range.get("start_date")
        end_date = time_range.get("end_date")
        train_ratio = split_ratios.get("train", 0.6)
        val_ratio = split_ratios.get("val", 0.2)
        test_ratio = split_ratios.get("test", 0.2)
        random_seed = dataset_config.get("random_seed", 42)
        comment = dataset_config.get("comment", "") or ""
        stratify_column = dataset_config.get("stratify_column", "is_fraud")
        feast_parquet_path = _resolve_feast_parquet(dataset_config)

        if not start_date or not end_date:
            create_p.error(
                "dataset_creation.time_range.start_date and end_date must be set in "
                f"{config_path}"
            )

        print("\n" + "=" * 70)
        print("CONFIGURATION (dataset_creation)")
        print("=" * 70)
        print(f"Config file:    {config_path}")
        print(f"Time range:     {start_date} → {end_date}")
        print(
            f"Splits:         train={train_ratio}, val={val_ratio}, test={test_ratio}"
        )
        print(f"Random seed:    {random_seed}")
        print(f"Stratify:       {stratify_column}")
        if feast_parquet_path is not None:
            print(f"Feast parquet:  {feast_parquet_path}")
        if comment:
            print(f"Comment:        {comment}")
        print("=" * 70 + "\n")

        creator = DatasetCreator()
        try:
            result = creator.create_dataset(
                start_date=start_date,
                end_date=end_date,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                random_seed=random_seed,
                comment=comment,
                feast_parquet_path=feast_parquet_path,
                stratify_column=stratify_column,
            )
            print("Next steps:")
            print(f"  1. Set dataset_path in config: '{result['dataset_id']}'")
            print(f"  2. Or: DATASET_ID={result['dataset_id']} train")
            print("  3. LakeFS UI: http://localhost:8000")
        except Exception as e:
            print(f"\n[ERROR] {e}", file=sys.stderr)
            import traceback

            traceback.print_exc()
            sys.exit(1)

    elif args.command == "list":
        creator = DatasetCreator()
        datasets = creator.list_datasets()

        if not datasets:
            print("\nNo datasets found.")
            print(
                "Create one with: python -m src.data.dataset_creator create\n"
                f"(edit dataset_creation in {_default_config_path()})"
            )
        else:
            print("\n" + "=" * 70)
            print(f"AVAILABLE DATASETS ({len(datasets)} total)")
            print("=" * 70)

            for i, ds in enumerate(datasets, 1):
                print(f"\n[{i}] {ds['dataset_id']}")
                print(f"    Created:     {ds['created_at']}")
                print(
                    f"    Time Range:  {ds['time_range']['start_date']} to {ds['time_range']['end_date']}"
                )
                print(f"    Total Size:  {ds['statistics']['total_size']:,} rows")
                print(
                    f"    Train/Val/Test: {ds['statistics']['train_size']:,} / "
                    f"{ds['statistics']['val_size']:,} / {ds['statistics']['test_size']:,}"
                )

                if "train_fraud_rate" in ds["statistics"]:
                    print(f"    Fraud Rate:  {ds['statistics']['train_fraud_rate']:.4f}")

                print(f"    LakeFS:      {ds['lakefs_commit']}")

                if ds.get("comment"):
                    print(f"    Comment:     {ds['comment']}")

            print("\n" + "=" * 70 + "\n")
            print("For training, set dataset_path or DATASET_ID (see src/config.yaml).")

    elif args.command == "show-config":
        config_path = Path(args.config) if args.config else _default_config_path()
        try:
            config = _load_config(config_path)
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            sys.exit(1)
        dc = config.get("dataset_creation", {})
        print(f"\n[dataset_creation] from {config_path}\n")
        print(yaml.safe_dump(dc, default_flow_style=False, sort_keys=False))


if __name__ == "__main__":
    main()

