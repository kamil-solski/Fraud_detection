"""Centralized path management for containers and local development.

This module provides consistent path resolution for:
- Local development (run from project root)
- Docker containers (WORKDIR=/app)
- Testing environments

All paths are resolved relative to the project root for maximum portability.
"""
from pathlib import Path
import os

# TODO: put here other standarization paths functions and scripts

def get_project_root() -> Path:
    """
    Get project root directory.
    
    Returns:
        Path: Absolute path to project root
            - In containers: /app (set via DOCKER_CONTAINER env var)
            - Locally: Calculated from file location (../../..)
    """
    # Check if we're in a Docker container
    if os.getenv('DOCKER_CONTAINER'):
        return Path('/app')
    
    # Otherwise, calculate from file location
    # This file is at: project_root/src/utils/paths.py
    return Path(__file__).resolve().parent.parent.parent


# Pre-compute common paths for efficiency
PROJECT_ROOT = get_project_root()

# Feature store paths
FEAST_REPO = PROJECT_ROOT / "feast_repo"
FEAST_OFFLINE_STORE = FEAST_REPO / "data" / "offline_store"
FEAST_FEATURE_FILE = FEAST_OFFLINE_STORE / "transaction_features.parquet"

# Data paths
DATA_DIR = PROJECT_ROOT / "Data"

# Experiment tracking paths
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MLRUNS_DIR = EXPERIMENTS_DIR / "mlruns"

# Airflow paths
AIRFLOW_DIR = PROJECT_ROOT / "airflow"
AIRFLOW_DAGS_DIR = AIRFLOW_DIR / "dags"


def ensure_dirs():
    """Create necessary directories if they don't exist."""
    dirs = [
        FEAST_OFFLINE_STORE,
        FEAST_REPO / "data" / "feature_repo_data",
        DATA_DIR,
        EXPERIMENTS_DIR,
        MLRUNS_DIR,
        AIRFLOW_DAGS_DIR,
    ]
    
    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    """Test path resolution."""
    print("=" * 60)
    print("PATH CONFIGURATION")
    print("=" * 60)
    print(f"Project Root:        {PROJECT_ROOT}")
    print(f"Feast Repo:          {FEAST_REPO}")
    print(f"Offline Store:       {FEAST_OFFLINE_STORE}")
    print(f"Feature File:        {FEAST_FEATURE_FILE}")
    print(f"Data Directory:      {DATA_DIR}")
    print(f"MLflow Runs:         {MLRUNS_DIR}")
    print(f"In Container:        {bool(os.getenv('DOCKER_CONTAINER'))}")
    print("=" * 60)
    
    # Check if paths exist
    print("\nPath Existence Check:")
    print(f"  PROJECT_ROOT:      {'[DONE]' if PROJECT_ROOT.exists() else '[ERROR]'}")
    print(f"  FEAST_REPO:        {'[DONE]' if FEAST_REPO.exists() else '[ERROR]'}")
    print(f"  DATA_DIR:          {'[DONE]' if DATA_DIR.exists() else '[ERROR]'}")

