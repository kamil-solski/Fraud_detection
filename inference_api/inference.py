"""Production inference script that loads features from Feast feature online store."""

import os
import yaml
import mlflow
import mlflow.sklearn
from feast import FeatureStore
from pathlib import Path

def get_project_root() -> Path:
    """Return the absolute path to the project root (Fraud_detection folder)."""
    return Path(__file__).resolve().parent.parent

project_root = get_project_root()
repo_path = project_root / "feast_repo"

# Load model registry config
_config_path = project_root / "src" / "config.yaml"
with open(_config_path, "r") as _f:
    _config = yaml.safe_load(_f)
_registry = _config["model_registry"]
_model_name = _registry["registered_model_name"]
_model_alias = _registry.get("model_alias", "champion")
model_uri = f"models:/{_model_name}@{_model_alias}"

# Configure MLflow tracking URI
tracking_uri = os.getenv('MLFLOW_TRACKING_URI')
if tracking_uri is None:
    # Local execution - use project root experiments directory
    mlruns_path = project_root / "experiments" / "mlruns"
    tracking_uri = f"file://{mlruns_path}"

mlflow.set_tracking_uri(tracking_uri)
print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
print(f"Loading model: {model_uri}")

champion_model = mlflow.sklearn.load_model(model_uri)

print(champion_model)

# Initialize Feast store with dynamic Redis connection
if os.getenv('DOCKER_CONTAINER'):
    # Running in Docker - override Redis to use service name
    from feast import RepoConfig
    from feast.repo_config import RegistryConfig
    
    print("Running in Docker - using Redis service name: redis:6379")
    
    # Create custom config that overrides online store connection
    repo_config = RepoConfig(
        project="fraud_detection",
        registry=str(repo_path / "data/feature_repo_data/registry.db"),
        provider="local",
        online_store={
            "type": "redis",
            "connection_string": "redis:6379"  # Docker service name
        },
        offline_store={
            "type": "file"
        },
        entity_key_serialization_version=3
    )
    store = FeatureStore(config=repo_config, repo_path=repo_path)
else:
    # Local execution - use feature_store.yaml as-is (localhost:6379)
    print("Running locally - using localhost:6379")
    store = FeatureStore(repo_path=repo_path)

inference_df = store.get_online_features(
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
    ],
    entity_rows=[{"transaction_id": 1}]
).to_df()

print(inference_df)

# sometimes column order might be wrong, so we need to get order of columns from signature
model_info = mlflow.models.get_model_info(model_uri)
FEATURE_COLUMNS = [input.name for input in model_info.signature.inputs]
FEATURE_COLUMNS

inference_data = inference_df.drop(columns=['transaction_id'])
# After dropping trainsaction_id we need to reorder columns to match order of columns in model signature
inference_data = inference_data[FEATURE_COLUMNS]
#print(inference_data)

prediction = champion_model.predict(inference_data)
print(prediction)