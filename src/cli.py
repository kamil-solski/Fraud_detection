"""Production training script that loads features from Feast feature store."""

import os
import sys
import json
from feast import FeatureStore
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, classification_report, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
import xgboost as xgb
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import matplotlib.pyplot as plt
from pathlib import Path
import yaml


def load_features_from_feast(sample_size=None):
    """
    Load features from Feast for training.
    This replaces the undefined 'df' in train.ipynb.
    
    Args:
        sample_size: Number of most recent transactions to load (None = all data)
    
    Returns:
        DataFrame with features and target variable
    """
    print("Loading features from Feast feature store...")
    store = FeatureStore(repo_path="feast_repo")
    
    # Load historical features
    # First, get entity dataframe (transaction IDs + timestamps)
    parquet_path = Path("feast_repo/data/offline_store/transaction_features.parquet")
    entity_df = pd.read_parquet(parquet_path)[
        ['transaction_id', 'trans_date_trans_time', 'is_fraud']
    ]
    entity_df = entity_df.rename(columns={'trans_date_trans_time': 'event_timestamp'})
    
    # Apply sampling if requested (take most recent transactions)
    if sample_size and sample_size > 0:
        # Sort by timestamp and take the most recent N transactions
        entity_df = entity_df.sort_values('event_timestamp', ascending=False).head(sample_size)
        print(f"Loading features for {len(entity_df):,} most recent transactions (sampled)...")
    else:
        print(f"Loading features for {len(entity_df):,} transactions (all data)...")
    
    # Retrieve features from all feature views
    training_df = store.get_historical_features(
        entity_df=entity_df[['transaction_id', 'event_timestamp']],  # Don't include is_fraud here
        features=[
            # Transaction base features
            "transaction_base_features:unix_time",
            "transaction_base_features:distance", 
            "transaction_base_features:amt_log",
            
            # Temporal features
            "temporal_features:hour",
            "temporal_features:dayofweek",
            "temporal_features:month",
            "temporal_features:is_weekend",
            
            # Geo features
            "geo_features:merch_lat",
            "geo_features:merch_long", 
            "geo_features:lat",
            "geo_features:long",
            
            # Categorical features
            "categorical_encoded_features:age",
            "categorical_encoded_features:merchant_enc",
            "categorical_encoded_features:job_enc",
            "categorical_encoded_features:gender_enc",
        ]
    ).to_df()
    
    # Merge with target (now only one is_fraud column)
    training_df = training_df.merge(
        entity_df[['transaction_id', 'is_fraud']], 
        on='transaction_id',
        how='left'  # Explicit join type
    )
    
    print(f"Loaded {len(training_df)} rows with {len(training_df.columns)} columns: \n{training_df.columns.tolist()}")
    return training_df


def create_splits_from_feast(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_seed: int = 42,
    stratify_column: str = 'is_fraud'
):
    """
    Create stratified train/val/test splits from Feast data.
    
    Args:
        df: DataFrame with features and target
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        random_seed: Random seed for reproducibility
        stratify_column: Column to stratify by (maintain class balance)
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    from sklearn.model_selection import train_test_split
    
    print(f"\nCreating stratified splits with ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    print(f"  Total samples: {len(df):,}")
    print(f"  Stratifying by: {stratify_column}")
    
    # Verify ratios sum to 1.0
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
        raise ValueError(f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}")
    
    # Extract features and target
    X = df.drop(columns=[stratify_column])
    y = df[stratify_column]
    
    # Initial split for test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, 
        test_size=test_ratio, 
        random_state=random_seed, 
        stratify=y
    )
    
    # Calculate validation split size relative to remaining data
    val_size_relative = val_ratio / (train_ratio + val_ratio)
    
    # Split remaining data into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, 
        test_size=val_size_relative, 
        random_state=random_seed, 
        stratify=y_temp
    )
    
    # Reconstruct DataFrames
    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    print(f"\nSplit Statistics:")
    print(f"  Train: {len(train_df):,} samples (fraud rate: {y_train.mean():.2%})")
    print(f"  Val:   {len(val_df):,} samples (fraud rate: {y_val.mean():.2%})")
    print(f"  Test:  {len(test_df):,} samples (fraud rate: {y_test.mean():.2%})")
    
    return train_df, val_df, test_df


def load_features_from_lakefs(dataset_id: str = None, commit_hash: str = None):
    """
    Load features from LakeFS versioned dataset.
    
    Args:
        dataset_id: Dataset ID to load
        commit_hash: Specific commit to load (optional)
    
    Returns:
        Tuple of (train_df, val_df, test_df, metadata)
    """
    from src.data.dataset_creator import DatasetCreator
    
    print(f"Loading dataset from LakeFS...")
    print(f"  Dataset ID: {dataset_id}")
    if commit_hash:
        print(f"  Commit: {commit_hash}")
    
    creator = DatasetCreator()
    dataset_paths = creator.load_dataset(dataset_id=dataset_id, commit_hash=commit_hash)
    
    train_df = pd.read_parquet(dataset_paths['train'])
    val_df = pd.read_parquet(dataset_paths['val'])
    test_df = pd.read_parquet(dataset_paths['test'])
    
    print(f"Loaded from LakeFS:")
    print(f"  Train: {len(train_df):,} rows")
    print(f"  Val:   {len(val_df):,} rows")
    print(f"  Test:  {len(test_df):,} rows")
    
    # Load metadata
    metadata = None
    if dataset_id:
        metadata_path = creator.metadata_dir / f"{dataset_id}.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            print(f"  Time Range: {metadata['time_range']['start_date']} to {metadata['time_range']['end_date']}")
            print(f"  LakeFS Commit: {metadata['lakefs_commit']}")
    
    return train_df, val_df, test_df, metadata


def train_and_log(model, model_name, X_train, y_train, X_val, y_val, params={}, param_grid=None, cv=3, experiment_name="Fraud_detection", dataset_metadata=None):
    """
    Train model with optional hyperparameter tuning and log to MLflow.
    
    Args:
        model: Sklearn-compatible model
        model_name: Name for MLflow run
        X_train, y_train: Training data
        X_val, y_val: Validation data
        params: Model parameters (if not using grid search)
        param_grid: Parameter grid for GridSearchCV
        cv: Number of cross-validation folds
        experiment_name: MLflow experiment name
        dataset_metadata: Optional LakeFS dataset metadata for lineage tracking
        
    Returns:
        Tuple of (trained_model, auc_score)
    """
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run(run_name=model_name):
        
        # Log dataset metadata for lineage tracking
        if dataset_metadata:
            # Log common metadata
            mlflow.log_param("dataset_source", dataset_metadata.get('source', 'unknown'))
            
            # Log LakeFS-specific metadata (if available)
            if 'dataset_id' in dataset_metadata:
                mlflow.log_param("dataset_id", dataset_metadata['dataset_id'])
                mlflow.log_param("lakefs_commit", dataset_metadata['lakefs_commit'])
                mlflow.log_param("dataset_time_range", f"{dataset_metadata['time_range']['start_date']} to {dataset_metadata['time_range']['end_date']}")
                mlflow.log_param("dataset_created_at", dataset_metadata['created_at'])
                mlflow.log_param("train_size", dataset_metadata['statistics']['train_size'])
                mlflow.log_param("val_size", dataset_metadata['statistics']['val_size'])
                mlflow.log_param("test_size", dataset_metadata['statistics']['test_size'])
                if dataset_metadata.get('comment'):
                    mlflow.set_tag("dataset_comment", dataset_metadata['comment'])
            
            # Log Feast-specific metadata (if available)
            if 'sample_size' in dataset_metadata:
                mlflow.log_param("sample_size", dataset_metadata['sample_size'])
                mlflow.log_param("total_samples", dataset_metadata.get('total_samples', 0))
                mlflow.log_param("split_ratios", str(dataset_metadata.get('split_ratios', {})))
                mlflow.log_param("random_seed", dataset_metadata.get('random_seed', 42))
        
        # Optional hyperparameter tuning
        if param_grid:
            search = GridSearchCV(model, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
            search.fit(X_train, y_train)
            model = search.best_estimator_
            mlflow.log_params(search.best_params_)
        else:
            model.fit(X_train, y_train)
            mlflow.log_params(params)
        
        # Evaluate
        preds = model.predict_proba(X_val)[:, 1]
        auc_score = roc_auc_score(y_val, preds)
        
        # Log metrics
        mlflow.log_metric("roc_auc", auc_score)
        
        # Infer signature and log model
        example_input = X_train.sample(min(100, len(X_train)))
        example_output = model.predict(example_input)
        
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.sample(1),
            signature=infer_signature(example_input, example_output)
        )
        
        print(f"{model_name} AUC: {auc_score:.4f}")
        print(classification_report(y_val, model.predict(X_val)))
        
        return model, auc_score


def plot_all_rocs(model_dict, X_test, y_test):
    """
    Plot ROC curves for all models and log to MLflow.
    
    Args:
        model_dict: Dictionary of model_name -> trained_model
        X_test, y_test: Test data
        
    Returns:
        Dictionary of model_name -> auc_score
    """
    plt.figure(figsize=(8, 6))
    
    aucs = {}
    
    for name, model in model_dict.items():
        # Get probability predictions
        probs = model.predict_proba(X_test)[:, 1]
        
        # Compute ROC curve
        fpr, tpr, _ = roc_curve(y_test, probs)
        
        # Compute AUC value
        auc_value = auc(fpr, tpr)
        
        # Plot the ROC curve for the model
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_value:.3f})')
        
        # Store AUC values
        aucs[name] = auc_value
    
    # Plot random guess line
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    
    # Label the axes and the plot
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves for All Models")
    
    # Add legend and grid
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.tight_layout()
    plt.savefig("combined_roc.png")
    
    # Log to MLflow
    with mlflow.start_run(run_name="evaluation_roc") as run:
        mlflow.log_figure(plt.gcf(), "roc_curve/combined_roc.png")
    
    plt.show()
    
    return aucs


def train_models():
    """
    Main training function - loads features from Feast or LakeFS and trains multiple models.
    
    This function:
    1. Loads features from LakeFS (if dataset_id provided) or Feast offline store
    2. Splits data into train/val/test (or uses pre-split LakeFS datasets)
    3. Trains multiple models with hyperparameter tuning
    4. Evaluates and logs all models to MLflow
    5. Registers the best model
    """
    print("=" * 70)
    print("STARTING MODEL TRAINING PIPELINE")
    print("=" * 70)
    
    # Load config: Try TRAINING_CONFIG env var first (production), then src/config.yaml (experimentation)
    training_config_json = os.getenv('TRAINING_CONFIG')
    
    if training_config_json:
        # Production mode: Config passed from Airflow DAG (dag_config.yaml -> training section)
        print("\n[INFO] Using PRODUCTION configuration from Airflow (dag_config.yaml)")
        config = json.loads(training_config_json)
        experiment_name = config['mlflow']['experiment_name'] 
    else:
        # Experimentation mode: Config from src/config.yaml
        print("\n[INFO] Using EXPERIMENTATION configuration from src/config.yaml")
        config_path = Path(__file__).resolve().parent / "config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        experiment_name = config['mlflow']['experiment_name']  
    
    # Configure MLflow tracking URI
    tracking_uri = os.getenv('MLFLOW_TRACKING_URI')
    if tracking_uri is None:
        # Local execution - use project root experiments directory
        project_root = Path(__file__).resolve().parent.parent
        mlruns_path = project_root / "experiments" / "mlruns"
        mlruns_path.mkdir(parents=True, exist_ok=True)
        
        tracking_uri = f"file://{mlruns_path.absolute()}"
    
    mlflow.set_tracking_uri(tracking_uri)
    
    # Set experiment name from config (already extracted above based on mode)
    mlflow.set_experiment(experiment_name)
    print(f"\nMLflow Configuration:")
    print(f"  Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"  Experiment: {experiment_name}")
    
    # Get registered model name from config
    registered_model_name = config['model_registry']['registered_model_name']
    print(f"  Registered Model: {registered_model_name}")
    
    # Determine data loading strategy: LakeFS dataset or Feast (all data)
    dataset_metadata = {}
    
    # Check if using LakeFS dataset
    if training_config_json:
        # Production mode: Check dataset config from dag_config.yaml
        use_lakefs = config.get('dataset', {}).get('use_lakefs', False)
        lakefs_commit = config.get('dataset', {}).get('lakefs_commit')
        
        if use_lakefs and lakefs_commit:
            # Load specific LakeFS commit (for reproducibility)
            print(f"\n[INFO] Loading dataset from LakeFS commit: {lakefs_commit}")
            train_df, val_df, test_df, dataset_metadata = load_features_from_lakefs(commit_hash=lakefs_commit)
        else:
            # Production mode: Load data from Feast and create splits
            # Get sample_size from config (0 or None means all data)
            sample_size = config.get('sample_size', None)
            sample_size = None if sample_size == 0 else sample_size
            
            if sample_size:
                print(f"\n[INFO] Loading {sample_size:,} most recent transactions from Feast (production mode)")
            else:
                print(f"\n[INFO] Loading ALL data from Feast feature store (production mode)")
            
            all_data = load_features_from_feast(sample_size=sample_size)
            
            # Get split ratios from config
            split_ratios = config.get('dataset', {}).get('split_ratios', {'train': 0.6, 'val': 0.2, 'test': 0.2})
            random_seed = config.get('dataset', {}).get('random_seed', 42)
            
            # Create splits
            train_df, val_df, test_df = create_splits_from_feast(
                all_data,
                train_ratio=split_ratios['train'],
                val_ratio=split_ratios['val'],
                test_ratio=split_ratios['test'],
                random_seed=random_seed
            )
            
            dataset_metadata = {
                'source': 'feast_sampled' if sample_size else 'feast_all_data',
                'sample_size': sample_size if sample_size else len(all_data),
                'split_ratios': split_ratios,
                'random_seed': random_seed,
                'total_samples': len(all_data),
                'mode': 'production'
            }
    else:
        # Experimentation mode: Require LakeFS dataset from src/config.yaml
        dataset_id = config.get('dataset_path') or os.getenv('DATASET_ID')
        
        if not dataset_id:
            print("\n[ERROR]: No dataset specified!")
            print("\nExperimentation mode requires a versioned dataset from LakeFS.")
            print("\nPlease create a dataset first:")
            print("  1. Configure dataset in src/config.yaml (dataset_creation section)")
            print("  2. Run: python -m src.data.dataset_creator create")
            print("  3. Set dataset_path in src/config.yaml with the returned dataset_id")
            print("  4. Run training again")
            print("\nAlternatively, set DATASET_ID environment variable:")
            print("  export DATASET_ID=dataset_xxx")
            print("  python -m src.cli")
            sys.exit(1)
        
        print(f"\n[INFO] Loading dataset from LakeFS: {dataset_id}")
        train_df, val_df, test_df, dataset_metadata = load_features_from_lakefs(dataset_id=dataset_id)
    
    # Feature selection from config
    selected_features = config.get('features', {}).get('selected', [
        'amt_log', 'merchant_enc', 'job_enc', 'distance',
        'hour', 'dayofweek', 'month', 'is_weekend', 'age', 'gender_enc'
    ])  # after second get is default
    
    # Extract X and y from each split
    X_train = train_df[selected_features]
    y_train = train_df['is_fraud']
    X_val = val_df[selected_features]
    y_val = val_df['is_fraud']
    X_test = test_df[selected_features]
    y_test = test_df['is_fraud']
    
    dataset_metadata = dataset_metadata or {}
    
    print(f"\nDataset Statistics:")
    print(f"  Source: {dataset_metadata.get('source', 'LakeFS versioned dataset')}")
    
    # Show sample size information
    if dataset_metadata.get('sample_size'):
        total_samples = dataset_metadata.get('total_samples', len(X_train) + len(X_val) + len(X_test))
        sample_size = dataset_metadata['sample_size']
        print(f"  Sample Size: {sample_size:,} most recent transactions (from {total_samples:,} total)")
    else:
        print(f"  Sample Size: All available data")
    
    print(f"  Features: {selected_features}")
    print(f"  Train: {len(X_train):,} samples (fraud rate: {y_train.mean():.2%})")
    print(f"  Val:   {len(X_val):,} samples (fraud rate: {y_val.mean():.2%})")
    print(f"  Test:  {len(X_test):,} samples (fraud rate: {y_test.mean():.2%})")
    
    # Load hyperparameter grids from config (if available)
    models_config = config.get('models', {})
    
    # XGBoost params
    xgb_config = models_config.get('xgboost', {})
    xgb_param_grid = xgb_config.get('param_grid', {
        'n_estimators': [50, 100],
        'max_depth': [3, 6]
    })
    xgb_base_params = xgb_config.get('base_params', {
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'scale_pos_weight': 5
    })
    
    # Random Forest params
    rf_config = models_config.get('random_forest', {})
    rf_param_grid = rf_config.get('param_grid', {
        'n_estimators': [50, 100],
        'max_depth': [3, 6]
    })
    rf_base_params = rf_config.get('base_params', {
        'class_weight': 'balanced',
        'random_state': 42
    })
    
    # Decision Tree params (fallback to defaults if not in config)
    dt_param_grid = {
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5]
    }
    
    # AdaBoost params (fallback to defaults if not in config)
    ada_param_grid = {
        'n_estimators': [50, 100],
        'learning_rate': [0.5, 1.0]
    }
    
    # Logistic Regression params
    lr_config = models_config.get('logistic_regression', {})
    lr_param_grid = lr_config.get('param_grid', {
        'C': [0.1, 1.0, 10.0],
        'solver': ['liblinear', 'lbfgs']
    })
    lr_base_params = lr_config.get('base_params', {
        'class_weight': 'balanced',
        'random_state': 42,
        'max_iter': 1000
    })
    
    # Train models
    models = {}
    
    print("\n" + "=" * 50)
    print("Training Models...")
    print("=" * 50)
    
    # XGBoost
    print("\n1. Training XGBoost...")
    xgb_model = xgb.XGBClassifier(**xgb_base_params)
    models["XGBoost"], _ = train_and_log(
        xgb_model, xgb_config.get('name', "XGBoost with GridSearch"), 
        X_train, y_train, X_val, y_val, 
        param_grid=xgb_param_grid,
        experiment_name=experiment_name,
        dataset_metadata=dataset_metadata
    )
    
    # Random Forest
    print("\n2. Training Random Forest...")
    rf_model = RandomForestClassifier(**rf_base_params)
    models["Random Forest"], _ = train_and_log(
        rf_model, rf_config.get('name', "Random Forest with GridSearch"), 
        X_train, y_train, X_val, y_val, 
        param_grid=rf_param_grid,
        experiment_name=experiment_name,
        dataset_metadata=dataset_metadata
    )
    
    # Decision Tree
    print("\n3. Training Decision Tree...")
    dt_model = DecisionTreeClassifier(class_weight='balanced', random_state=42)
    models["Decision Tree"], _ = train_and_log(
        dt_model, "Decision Tree with GridSearch", 
        X_train, y_train, X_val, y_val, 
        param_grid=dt_param_grid,
        experiment_name=experiment_name,
        dataset_metadata=dataset_metadata
    )
    
    # AdaBoost
    print("\n4. Training AdaBoost...")
    ada_model = AdaBoostClassifier(random_state=42)
    models["AdaBoost"], _ = train_and_log(
        ada_model, "AdaBoost with GridSearch", 
        X_train, y_train, X_val, y_val, 
        param_grid=ada_param_grid,
        experiment_name=experiment_name,
        dataset_metadata=dataset_metadata
    )
    
    # Logistic Regression
    print("\n5. Training Logistic Regression...")
    lr_model = LogisticRegression(**lr_base_params)
    models["Logistic Regression"], _ = train_and_log(
        lr_model, "Logistic Regression with GridSearch", 
        X_train, y_train, X_val, y_val, 
        param_grid=lr_param_grid,
        experiment_name=experiment_name,
        dataset_metadata=dataset_metadata
    )
    
    # Evaluate all models on test set
    print("\n" + "=" * 50)
    print("Evaluating All Models on Test Set")
    print("=" * 50)
    
    aucs = plot_all_rocs(models, X_test, y_test)
    
    # Find and register best model
    best_model_name = max(aucs, key=aucs.get)
    best_model = models[best_model_name]
    best_auc = aucs[best_model_name]
    
    print(f"\n" + "=" * 50)
    print(f"Best Model: {best_model_name} (AUC: {best_auc:.4f})")
    print("=" * 50)
        
    with mlflow.start_run(run_name="best_model_registration") as run:

        best_model_name = max(aucs, key=aucs.get)
        best_auc = max(aucs.values())
        
        mlflow.log_param("best_model_name", best_model_name)
        mlflow.log_metric("best_model_auc", best_auc)
        
        signature = infer_signature(X_train, best_model.predict(X_train))
    
        model_info = mlflow.sklearn.log_model(
            sk_model=best_model, 
            name="model",
            input_example=X_train.sample(1),
            signature=signature,
            registered_model_name=registered_model_name  # Use config value
        )

    print(f"\nBest model registered to MLflow Model Registry: {model_info.model_uri}")
    print(f"Model name: {registered_model_name}")
    print(f"If it is first ever run, add '@champion' alias in MLflow UI for this model before using it for inference")
    
    # Print final summary
    print("\n" + "=" * 70)
    print("[DONE] TRAINING COMPLETE!")
    print("=" * 70)
    if dataset_metadata.get('sample_size'):
        print(f"Trained on {dataset_metadata['sample_size']:,} most recent transactions")
    else:
        print(f"Trained on all available data")
    print(f"Best model: {best_model_name} (AUC: {best_auc:.4f})")
    print(f"View results in MLflow UI: http://localhost:5000")
    print("=" * 70)
    
    return models, aucs


def main():
    """Entry point for CLI script."""
    train_models()


if __name__ == "__main__":
    main()

