# MLE Workflow: Implementing Data Scientist Features

This document describes the workflow for MLEs to productionize features discovered by Data Scientists in Jupyter notebooks.

## Overview

### Environment strategy

Definitions:
Experimentation - is part of Data Science job to play with models, hyperparameters and data
Prototyping - initial step, checking if some solutions might work. Very dynamic, flexible, ad-hoc solutions (because Docker is more consistent and stable, it has greater inertia in terms of changes)

This project uses two distinct environment approaches depending on the phase of work:

| Phase | Tooling | When to use |
|-------|---------|-------------|
| **Self-contained pipeline** (canonical) | Docker + uv | Running the full pipeline — preprocessing, training, inference, monitoring. All dependencies baked into images via `uv sync`. |
| **Early-stage prototyping** (legacy) | conda + poetry | Initial notebook prototyping before the pipeline exists, or local GPU prototyping with different CUDA versions. This path will become increasingly obsolete as the system matures. |

### Primary path — Docker + uv (recommended)

No local Python environment is required to run the pipeline. All services, dependencies, and CUDA configuration are handled inside Docker images. See [Section 3.1.3](#313-docker-manual-ml-pipeline) for usage.

Create a local uv venv:
```bash
cd Fraud_detection_v2
uv sync --all-groups  # creates .venv automatically
```

### Legacy path — conda + poetry (early local execution only) - you can skip

Use this only for initial notebook prototyping or when you need host-level CUDA version isolation before Docker images are set up:
```bash
conda create -n fraud_detection python=3.10
conda activate fraud_detection
poetry install --all-extras
```

Available dependency groups (uv, for reference / Docker builds):
| Group | Contents | Install flag |
|-------|----------|-------------|
| `feast` | feast, sqlalchemy, psycopg2 | `--group feast` |
| `ml` | scikit-learn, xgboost, mlflow | `--group ml` |
| `monitoring` | whylogs | `--group monitoring` |
| `viz` | matplotlib, seaborn | `--group viz` |
| `jupyter` | jupyter, ipykernel | `--group jupyter` |
| `test` | pytest, testcontainers | `--group test` |

**Data Scientists** experiment with features in notebooks (`notebooks/create_data.ipynb`). Once features are validated, **MLEs** implement them in production Python scripts and deploy to the feature store.

---

## Workflow Steps

### 1. Review DS Notebook

When a Data Scientist provides new features:

1. **Open the notebook** `notebooks/create_data.ipynb`
2. **Identify new feature engineering logic:**
   - Look for new transformation functions
   - Note feature names, data types, and transformations
   - Check dependencies (columns needed, external data)
3. **Document the features:**
   - Feature name
   - Feature type (temporal, geo, categorical, etc.)
   - Transformation logic
   - Expected data type

**Example:**
```python
# DS discovered this in notebook:
df['is_high_value'] = (df['amt'] > df['amt'].quantile(0.9)).astype(int)
```

---

### 2. Update `etl/transform.py`

Add the feature engineering logic to the `FeatureEngineer` class:

#### Option A: Add to Existing Method

If the feature fits an existing category (temporal/geo/categorical):

```python
def create_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical variables."""
    # Existing code...
    
    # NEW FEATURE: Add high-value transaction indicator
    df['is_high_value'] = (df['amt'] > df['amt'].quantile(0.9)).astype(int)
    
    return df
```

#### Option B: Create New Method

If the feature is a new category:

```python
def create_risk_features(self, df: pd.DataFrame) -> pd.DataFrame:
    """Calculate risk-based features."""
    df['is_high_value'] = (df['amt'] > df['amt'].quantile(0.9)).astype(int)
    df['velocity_1h'] = df.groupby('cc_num')['amt'].rolling('1H').count()
    return df
```

Then call it in the `transform()` method:

```python
def transform(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
    # ... existing transformations ...
    df = self.create_risk_features(df)
    
    # Update selected_features list
    selected_features = [
        # ... existing features ...
        'is_high_value',  # NEW
    ]
```

---

### 3. Update `feast_repo/features.py`

Add the new feature to the appropriate `FeatureView`:

#### Option A: Add to Existing FeatureView

```python
categorical_encoded_features = FeatureView(
    name="categorical_encoded_features",
    entities=[transaction],
    ttl=timedelta(days=365),
    schema=[
        Field(name="merchant_enc", dtype=Float64),
        Field(name="job_enc", dtype=Float64),
        Field(name="gender_enc", dtype=Int64),
        Field(name="age", dtype=Int64),
        Field(name="is_high_value", dtype=Int64),  # NEW
    ],
    online=True,
    source=transaction_source,
    tags={"team": "fraud_detection", "type": "categorical"},
)
```

#### Option B: Create New FeatureView

If creating a new feature category:

```python
risk_features = FeatureView(
    name="risk_features",
    entities=[transaction],
    ttl=timedelta(days=365),
    schema=[
        Field(name="is_high_value", dtype=Int64),
        Field(name="velocity_1h", dtype=Int64),
    ],
    online=True,
    source=transaction_source,
    tags={"team": "fraud_detection", "type": "risk"},
)
```

---

### 4. Apply Feast Changes

Register the new features with Feast:

```bash
cd feast_repo
feast apply
```

**Expected output:**
```
Registered entity transaction_id
Registered feature view categorical_encoded_features
Deploying infrastructure for categorical_encoded_features
```

---

### 5. Update Training Script

Add the new feature to `src/cli.py`:

#### In `load_features_from_feast()`:

```python
training_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        # ... existing features ...
        "categorical_encoded_features:is_high_value",  # NEW
    ]
).to_df()
```

#### In `train_models()`:

```python
selected_features = [
    'amt_log', 'merchant_enc', 'job_enc', 'distance',
    'hour', 'dayofweek', 'month', 'is_weekend', 'age', 'gender_enc',
    'is_high_value',  # NEW
]
```

---

### 6. Test Locally

Test the entire ETL pipeline with a small sample:

```bash
# From project root
python -c "
from etl.extract import extract_raw_data
from etl.transform import FeatureEngineer
from etl.load import load_to_feast

# Extract small sample
df = extract_raw_data(limit=1000)

# Transform
engineer = FeatureEngineer()
df_features = engineer.transform(df, fit=True)

# Verify new feature exists
print('New feature columns:', df_features.columns.tolist())
print('Sample values:', df_features[['transaction_id', 'is_high_value']].head())

# Load to feature store
load_to_feast(df_features, offline=True, online=False)
print('[INFO] Test complete!')
"
```

**Verify:**
- ✓ No errors during transformation
- ✓ New feature appears in output
- ✓ Parquet file created in `data/offline_store/`
- ✓ Feature values look reasonable

---

### 7. Test Feature Retrieval

Verify features can be retrieved from Feast:

```bash
python -c "
from feast import FeatureStore
import pandas as pd

store = FeatureStore(repo_path='feast_repo')

# Get sample transaction
entity_df = pd.read_parquet('data/offline_store/transaction_features.parquet')[['transaction_id', 'trans_date_trans_time']].head(10)
entity_df = entity_df.rename(columns={'trans_date_trans_time': 'event_timestamp'})

# Retrieve features
features = store.get_historical_features(
    entity_df=entity_df,
    features=['categorical_encoded_features:is_high_value']
).to_df()

print(features[['transaction_id', 'is_high_value']])
print('[INFO] Feature retrieval successful!')
"
```

---

### 8. Deploy

Once tested, the changes are automatically deployed:

1. **Commit changes:**
   ```bash
   git add src/etl/transform.py feast_repo/features.py src/cli.py
   git commit -m "feat: add is_high_value feature from DS analysis"
   git push
   ```

2. **Airflow picks up changes automatically:**
   - Feature pipeline DAG will use updated transformations
   - Training pipeline DAG will use new features
   - No restart needed (Airflow scans DAGs periodically)

3. **Monitor first run:**
   - Open Airflow UI: http://localhost:8080
   - Check `feature_engineering_pipeline` DAG execution
   - Verify logs show new feature processing

---

## Quick Reference

### Feature Type → FeatureView Mapping

| Feature Type | FeatureView | Examples |
|-------------|-------------|----------|
| Transaction amounts, IDs | `transaction_base_features` | amt_log, unix_time, distance |
| Time-based | `temporal_features` | hour, dayofweek, month, is_weekend |
| Location-based | `geo_features` | lat, long, distance |
| Encoded categories | `categorical_encoded_features` | merchant_enc, job_enc, gender_enc, age |
| Risk/fraud indicators | Create `risk_features` | velocity, high_value_flag |

### Feast Data Types

| Python/Pandas Type | Feast Type |
|-------------------|------------|
| int, int64 | `Int64` |
| float, float64 | `Float64` |
| str, object | `String` |
| bool | `Bool` |
| datetime | `UnixTimestamp` |

### Common Issues

**Issue:** `Feature not found in source`
- **Solution:** Ensure feature is in `selected_features` list in `transform.py`

**Issue:** `Column 'X' does not exist`
- **Solution:** Check spelling, ensure transformation creates the column before selection

**Issue:** `Type mismatch`
- **Solution:** Verify Feast Field dtype matches actual data type in Parquet

**Issue:** `Feast apply fails`
- **Solution:** Run from `feast_repo/` directory, check `feature_store.yaml` paths

---

## Best Practices

### 1. Feature Naming Convention
- Use snake_case: `is_weekend`, `merchant_enc`
- Be descriptive: `distance` not `dist`
- Suffix encoded features: `*_enc`, `*_encoded`
- Boolean features: prefix with `is_`, `has_`

### 2. Documentation
- Add docstrings to new methods in `FeatureEngineer`
- Document transformation logic (especially complex math)
- Add comments explaining business logic

### 3. Testing
- Always test with `limit=1000` first
- Verify feature distributions make sense
- Check for NULL values
- Validate data types

### 4. Performance
- Avoid loops in transformations (use vectorized pandas operations)
- For expensive calculations, consider caching
- Profile memory usage for large datasets

### 5. Version Control
- One feature per commit (easier to review/rollback)
- Descriptive commit messages: `feat: add velocity_1h risk feature`
- Tag releases: `v1.2.0` when deploying major feature sets

---

## Troubleshooting

### Transformation Fails

```bash
# Debug with smaller sample
python -c "
from etl.extract import extract_raw_data
from etl.transform import FeatureEngineer
df = extract_raw_data(limit=10)  # Small sample
print('Raw columns:', df.columns.tolist())
engineer = FeatureEngineer()
df_features = engineer.transform(df, fit=True)
print('Transformed columns:', df_features.columns.tolist())
"
```

### Feast Apply Fails

```bash
# Check Feast configuration
cd feast_repo
feast --help
feast registry-dump  # View current registry
feast validate  # Validate feature definitions
```

### Feature Values Look Wrong

```python
# Inspect transformation step-by-step
from etl.extract import extract_raw_data
from etl.transform import FeatureEngineer

df = extract_raw_data(limit=100)
engineer = FeatureEngineer()

# Test individual transformation
df_test = engineer.create_categorical_features(df.copy())
print(df_test[['merchant', 'merchant_enc']].head(20))
```

---

## Contact

For questions or issues:
- **Slack:** #ml-engineering
- **Email:** mle-team@company.com
- **Wiki:** [Feature Store Documentation](link)

---

## Appendix: Complete Example

**Scenario:** DS discovered that transaction hour clustering is predictive.

### Step 1: DS Notebook
```python
# In notebooks/create_data.ipynb
df['hour_cluster'] = pd.cut(df['hour'], bins=[0, 6, 12, 18, 24], labels=[0, 1, 2, 3])
```

### Step 2: etl/transform.py
```python
def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
    # ... existing code ...
    
    # Hour clustering
    df['hour_cluster'] = pd.cut(
        df['hour'], 
        bins=[0, 6, 12, 18, 24], 
        labels=[0, 1, 2, 3]
    ).astype(int)
    
    return df
```

### Step 3: feast_repo/features.py
```python
temporal_features = FeatureView(
    # ... existing fields ...
    schema=[
        Field(name="hour", dtype=Int64),
        Field(name="hour_cluster", dtype=Int64),  # NEW
        # ... other fields ...
    ],
)
```

### Step 4: Apply
```bash
cd feast_repo && feast apply
```

### Step 5: src/cli.py
```python
features=[
    "temporal_features:hour_cluster",  # NEW
    # ... other features ...
]

selected_features = [
    'hour_cluster',  # NEW
    # ... other features ...
]
```


## 3.1. Local development - !!! IF YOU ARE NOT DEVELOPER OF THIS SYSTEM JUST SKIP THAT PART !!!

> **Note:** Local script execution is a **legacy path** primarily useful for MLE debugging and troubleshooting individual components. It requires a local environment with all services (Postgres, Redis, Feast) running or mocked. The canonical way to run the pipeline is via Docker (see [Section 3.1.2](#312-docker-manual-ml-pipeline)). As the system matures, this section will become increasingly less relevant.

### 3.1.1. Python files for dev (**manual**)

Are for ML Engineer for troubleshooting or testing new functionalities (first test locally then deploy with docker containers). Data Scientist should not bother with those.

#### 3.1.1.1. ETL (Feature Store scripts):

There is clear separation for debugging purposes and maintenace (look: Test extraction only and Test transformation only in Troubleshooting section). DO NOT USE IT FOR OTHER THEN DEBUGGING REASONS!!!

```bash
python -m src.etl.extract
python -m src.etl.transform
python -m src.etl.load  # options: --offline true, --offline false, --online true, --online false
```

USE THIS SCRIPT INSTEAD FOR NORMAL USAGE:
offline, online stores explanation: When pushing to online store we do not store labels so there is no data leakage. The main purpose of online store is consistent feature definitions (like latest snapshot).
This script is for automation of features (both for training and inference) - it will be also used by Airflow but with production environment variable. 

#### 3.1.1.2. Feature store - full pipeline

This file will be used by docker (porduction and experimentation) because it includes all etl files to complete pipeline and adds a wrapper that allows the use of an environment variable, important for experimentation and production modes distinction.

```bash
python -m src.data.run_feature_pipeline
```

#### 3.1.1.3. Training

Normaly I use symbolic link for docker pipeline (experimnets folder) so to test localy I delete symbolic link and create experiments folder. This way docker (main) folders are in backup (can be retored when sym link will be created again). There is no compatibility of experiments directory between docker and local host execution, because of privileges restrictions (docker use root, local use user)
cli.py uses src/config.yaml because it is experimentation:

```bash
python -m src.cli 
```

You can access mlflow for local usage, after running mlflow ui:

```bash
mlflow ui --backend-store-uri experiments/mlruns
```

and then:
URL: [http://localhost:5000](http://localhost:5000)

#### Monitoring
Monitoring normaly is run with airflow dag. Here it is only for testing.
```bash
python -m src.data.run_monitoring
```

## 3.1. Local development

> **Note:** Local script execution is a **legacy path** primarily useful for MLE debugging and troubleshooting individual components. It requires a local environment with all services (Postgres, Redis, Feast) running or mocked. The canonical way to run the pipeline is via Docker (see [Section 3.1.3](#313-docker-manual-ml-pipeline)). As the system matures, this section will become increasingly less relevant.

This section should be used by ML Engineer to test new functionalities/troubleshooting.

### 3.1.1. Python files (**manual**)
Are for ML Engineer for troubleshooting or testing new functionalities (first test locally then deploy with docker containers)

#### 3.1.1.1 ETL (Feature Store scripts):
There is clear separation for debugging purposes and maintenace (look: Test extraction only and Test transformation only in Troubleshooting section). DO NOT USE IT FOR OTHER THEN DEBUGGING REASONS!!!
```bash
python -m src.etl.extract
python -m src.etl.transform  # options: --fit true (default), --fit false
python -m src.etl.load  # options: --offline true, --offline false, --online true, --online false
```
USE THIS SCRIPT INSTEAD FOR NORMAL USAGE:
offline, online stores explanation: When pushing to online store we do not store labels so there is no data leakage. The main purpose of online store is consistent feature definitions (like latest snapshot).
This script is for automation of features (both for training and inference) - it will be also used by Airflow. It is not recommended to use run_feature_pipeline.py for testing because it will write changes to production parquet:

#### 3.1.1.2. Dataset creation (full pipeline including etl and dataset creation)
```bash
python -m src.data.run_feature_pipeline.py  # options: --fit, --offline, --online. Default: extract all data, fit encodings, save to offline store only.
```

WARNING!!! ### --fit false should be used when you will store current encodings for example in pkl file. Don't use false (use existing fitted encodings) - currently (09.11.25) encodings are only for merch_enc and job_enc

What are encodings for categorical data? Target encodings capture the fraud risk of each category based on historical data. When new categories appear, they get a default risk value (0.005). You can recompute all encodings to learn the actual risk of new categories, but it's not always necessary - it depends on how frequently new categories appear and your retraining schedule. By default if --no-fit is not passed it will use --fit.


#### 3.1.1.3. Training
Normaly I use symbolic link for docker pipeline (experimnets folder) so to test localy I delete symbolic link and create experiments folder. This way docker (main) folders are in backup (can be retored when sym link will be created again).
cli.py uses src/config.yaml because it is experimentation:
```bash
python -m src.cli 
```
You can access mlflow for local usage, after running mlflow ui:
```bash
mlflow ui --backend-store-uri experiments/mlruns
```
and then:
URL: http://localhost:5000