# More advanced version of Fraud detection tutorial - MLOps Pipeline

End-to-end fraud detection system with automated feature engineering, Feast feature store, and Airflow orchestration.

Data flow (entire pipeline):

1. Raw data \
Originaly it was stored in csv files but in create_data.ipynb I save it to postgres database.

    ↓ feature engineering/selection: Extract -> Transform -> Load (to parquet file - offline store)

2. Feature store \
Feast is on top of layer that helps to organize feature store: 
* parquet file (offline store for training) 
* redis (online store for inference)

    ↓ dataset creation

3. LakeFS, MinIO \
LakeFS helps to log datasets with hash commits and save metadata and other files in object storage.

    ↓ dataset loading

4. Training \
Metadata is used to load features to training pipeline.

    ↓ model registration

5. Inference \
Once model is trained and alias champion is assign to it we can load it from MLflow and use it to make prediction.

## Project Structure

```
Fraud_detection/
├── Makefile                 # Project-level convenience targets (setup, clean, train, …)
├── feast_repo/              # Feast feature store definitions
│   ├── feature_store.yaml
│   ├── entities.py
│   ├── data_sources.py
│   ├── data/
│   │   ├── offline_store/       # Parquet files
│   │   └── feature_repo_data/   # Feast registry
│   └── features.py
│
├── airflow/dags/            # Airflow DAG definitions
│   ├── feature_pipeline.py
│   ├── training_pipeline.py
│   └── monitoring_pipeline.py
│
├── src/                          # ML source code
│   ├── __init__.py
│   ├── cli.py                    # Training CLI entrypoint (reads src/config.yaml)
│   ├── etl/                      # ETL pipeline
│   │   ├── extract.py            # Extract from Postgres (supports incremental loads)
│   │   ├── transform.py          # Feature engineering
│   │   └── load.py               # Load to Feast
│   ├── data/                     # Pipeline orchestration scripts
│   │   ├── run_feature_pipeline.py   # Full preprocess pipeline (used by Airflow)
│   │   ├── run_monitoring.py         # Drift detection pipeline
│   │   ├── dataset_creator.py        # Create versioned LakeFS datasets
│   │   └── dataset_splitter.py       # Train/val/test splitting
│   ├── monitoring/               # Drift detection modules
│   │   ├── drift_detector.py         # whylogs-based detector
│   │   ├── input_drift.py            # P(X) feature distribution
│   │   ├── label_drift.py            # P(Y) fraud rate
│   │   ├── prediction_drift.py       # P(Y|X) model output
│   │   ├── conditional_drift.py      # P(X|Y) per-class features
│   │   └── create_baseline.py        # Baseline profile creation
│   ├── lakefs/                   # LakeFS client wrapper
│   │   └── client.py
│   └── utils/                    # Helper functions
│       ├── paths.py
│       └── helpers.py
│
├── experiments/                   # MLFlow tracking runs & datasets
│   ├── mlruns/                    # MLFlow local run storage
│   │   ├── experiment_id         # Could be for specific dataset
│   │   │   ├── run_id            # combination of used fold, model architecture and its hyperparameters
│   │   │   │   ├── artifacts/
│   │   │   │   │   └── loss_accuracy_plot.png  # two plots overlay loss from train validation and accuracy from train and validation         
│   │   │   │   ├── metrics/
│   │   │   │   │   ├── train_accuracy
│   │   │   │   │   ├── train_loss
...
│   │   │   └── models             # logged models with mlflow for all runs in single experiment (with signature)
...
│   │   └── models                 # model registry (champion and challengers)
│   ├── tracking.db                # (optional) Local SQLite DB for MLFlow
│   └── datasets/                 # LakeFS dataset versioning
│       ├── metadata/              # Dataset metadata (JSON)
│       ├── cache/                 # Cached dataset downloads from LakeFS
│       └── temp/                  # Temporary files during dataset creation
│
├── tests/                          # All tests
│   ├── unit/                       # Unit tests for data, models, training
│   ├── integration/                # Integration tests
│   │   ├── test_exported_model.py  # Validate ONNX inference independently
│   │   ├── test_end_to_end.py      # Run website Docker + send HTTP request
│   │   ├── copy_model.py           # Copy ONNX to website project
│   │   └── test_request.py         # test data request to database
...
│   ├── pipeline/                   # full pipeline test
│   ├── regression/                 # compatibility between old and new code
│   ├── performance/
│   ├── smoke/
│   └── monitoring_alarming/
│
├── platform/                      # containers, orchestration, CI/CD infra, monitoring hooks
│   ├── infrastructure/              # Infra and pipeline configs
│   │   ├── github-actions/          # GitHub Actions YAML workflows
│   │   │   ├── ml_pipeline.yml      # ML training + model deployment
│   │   ├── gitlab-ci/               # (Optional) GitLab CI pipeline configs
│   │   ├── .env 
│   │   └── docker-compose.yml      # Compose for local orchestration
│   └── docker/
│       ├── Dockerfile.base       # Base image: Python + uv + core deps
│       ├── Dockerfile.preprocess # + feast, ml, monitoring groups
│       ├── Dockerfile.train      # + feast, ml, viz groups
│       ├── Dockerfile.inference  # + feast, ml groups
│       ├── Dockerfile.mlflow     # + ml, viz groups (tracking server)
│       └── Dockerfile.jupyter    # + all groups
│
├── inference_api/                # Inference API (served in Docker)
│   └── inference.py              # Loads MLflow champion model + Feast online features
│
├── notebooks/                    # DS experimentation
│   ├── create_data.ipynb         # Load raw CSV → Postgres (one-time setup)
│   └── prototype.ipynb           # Test feature loading and inference
│
├── scripts/
│   └── entrypoint.sh             # Container entrypoint (routes preprocess/train/inference/monitoring)
│
├── pyproject.toml                # Project config + dependency groups
└── uv.lock                       # Pinned lockfile (replaces poetry.lock)
```

# 1. Setup
This section contains information on configuring the system before first use and the first successful initialization.

## 1.1. Prerequisites

### 1.1.0. WSL2 + Docker Desktop (Windows users)

If Docker is installed via **Docker Desktop for Windows** (not inside Ubuntu), a few extra steps are needed:

**Enable WSL2 integration for your Ubuntu distro**
Docker Desktop → Settings → Resources → WSL Integration → toggle on your Ubuntu distro → Apply & Restart.
This makes `docker` and the socket available inside WSL2 at the standard path `/var/run/docker.sock`.

**Install `make`** (not bundled with Ubuntu by default)
```bash
sudo apt update && sudo apt install -y make
```

**Memory** — WSL2 defaults to 50 % of system RAM. Running 10+ containers may require more. Create or edit `%USERPROFILE%\.wslconfig` on Windows:
```ini
[wsl2]
memory=8GB     # adjust to your system
processors=4
```
Then restart WSL: `wsl --shutdown` in PowerShell, then re-open your terminal.

**Keep the project in the WSL2 filesystem** — the project is already at `/home/…` which is correct. Do **not** clone it under `/mnt/c/…`: Docker bind-mount performance there is very poor.

**`PROJECT_ROOT` for Airflow** — `make` exports `PROJECT_ROOT=$(pwd)` automatically, so Docker Compose always passes the correct host path to the Airflow scheduler's DockerOperator volume mounts. If you ever start services manually with `docker compose up -d` from inside `platform/infrastructure/`, you must export it yourself first:
```bash
export PROJECT_ROOT=$(git rev-parse --show-toplevel)
docker compose -f platform/infrastructure/docker-compose.yml up -d
```

### 1.1.1. Download data
Create `Data/` folder and download fraud detection data:
```bash
mkdir Data
```
Download from: https://www.kaggle.com/datasets/kartik2112/fraud-detection
Place fraudTrain.csv and fraudTest.csv in Data/

### 1.1.2. Install uv
Recommended installation (single static binary, no Python required):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Or via pip/pipx if preferred:
```bash
pipx install uv
```

uv automatically detects and respects any activated environment (conda, venv, virtualenv).
No additional configuration is needed — unlike Poetry, there is no `virtualenvs.create = false` to set.

### 1.1.3. Access to docker socket (for Airflow)

The Airflow scheduler uses DockerOperator, which needs access to `/var/run/docker.sock`.

**Native Linux**
```bash
sudo usermod -aG docker $USER
newgrp docker
```
Verify:
```bash
docker ps
id | grep docker
```

**WSL2 + Docker Desktop**
The socket is created automatically at `/var/run/docker.sock` inside WSL2 when integration is enabled (see §1.1.0). The Airflow containers in `docker-compose.yml` are already configured with `user: "50000:0"` (group root) so they can access the socket without extra steps.

If you hit `Permission denied` on the socket for any container, the non-permanent workaround is:
```bash
sudo chmod 666 /var/run/docker.sock
```

## 1.2. Config files and credentials
* credentials platform/infrastructure/.env file:

```bash
cd platform/infrastructure
cp .env.example .env  # and update with your cred
```

**Configuration management**
| Component | Configuration | Location |
|-----------|--------------|----------|
| Feast | YAML | `feast_repo/feature_store.yaml` |
| Airflow DAG schedules | YAML | `airflow/config/dag_config.yaml` |
| Airflow Docker mounts | Env var | `PROJECT_ROOT` (set automatically by `make`; or export manually) |
| Training (Experimentation) | YAML | `src/config.yaml` |
| Training (Production) | YAML | `airflow/config/dag_config.yaml` (passed via `TRAINING_CONFIG` env var) |
| Inference model | YAML | `src/config.yaml` → `model_registry` (`registered_model_name`, `model_alias`) |
| Database | Environment vars | `platform/infrastructure/.env` |
| WhyLabs | Environment vars | `airflow/config/dag_config.yaml` |
| LakeFS | Environment vars | `platform/infrastructure/.env` |
| MinIO | Environment vars | `platform/infrastructure/.env` |

**Modes table**
| Aspect | Preprocessing | Training |
|--------|--------------|----------|
| **Production Config** | `dag_config.yaml` → `PREPROCESS_CONFIG` | `dag_config.yaml` → `TRAINING_CONFIG` |
| **Experimentation Config** | CLI arguments | `src/config.yaml` |
| **Production Data** | All Postgres data | All Feast data |
| **Experimentation Data** | CLI-controlled | LakeFS versioned dataset |
| **Triggered By (Production)** | Airflow scheduler | Airflow scheduler |
| **Triggered By (Experimentation)** | Manual command | Manual command |

Set up configuration file to your liking


# 2. First run

All commands below run from the **project root**. `make` sets `PROJECT_ROOT` automatically, so you never need to `cd` into `platform/infrastructure/`.

Run `make help` at any time to see all available targets:

| Target | Description |
|--------|-------------|
| `make setup` | Full first-time setup (build → start → wait → feast apply) |
| `make lakefs` | Initialize LakeFS repo (after browser setup) |
| `make clean` | Stop services, prune containers and networks |
| `make up / down` | Start / stop services |
| `make logs / ps` | Tail logs / show service status |
| `make feast-apply` | Re-register feature views |
| `make preprocess` | Full feature engineering pipeline |
| `make preprocess-incremental` | Incremental pipeline (new rows only) |
| `make dataset` | Create versioned LakeFS dataset |
| `make train` | Train models and log to MLflow |
| `make monitoring` | Run drift monitoring |

## 2.1. Build images and start services

Do **not** run with `sudo` — the Feast container runs as UID 1001 and cannot write to root-owned directories.

```bash
make setup
```

This single command:
1. Creates required directories (`feast_repo/data/`, `experiments/`, …)
2. Fixes Feast data directory permissions (runs as UID 1001)
3. Builds all Docker images (`base`, `preprocess`, `training`, `inference`, `mlflow`, `jupyter`)
4. Starts all services in the background
5. Waits for Postgres, Redis, and MinIO to become healthy
6. Runs `feast apply` to register feature views

## 2.2. Load raw data from notebook to Postgres

Open Jupyter at **http://localhost:8888** and run `notebooks/create_data.ipynb` (execute all cells up to "Dump data to database"). This is a one-time step.

## 2.3. Run first feature engineering

```bash
make preprocess
```

Extracts all transactions from Postgres, engineers features, and saves them to the Feast offline store (parquet). For subsequent runs where only new rows need processing:

```bash
make preprocess-incremental
```

This queries Postgres only for rows newer than the latest timestamp already in the offline store.

## 2.4. Datasets

The model loads from a versioned LakeFS dataset, not directly from the feature store. The feature store acts as a data lake; LakeFS snapshots are the reproducible training inputs.

### 2.4.1. Initialize LakeFS

LakeFS requires a one-time browser setup before the repository can be created.

1. Open **http://localhost:8000**
2. Complete the "Welcome to LakeFS" form. Credentials are shown **only once** — download them or copy them to `platform/infrastructure/.env`:
   ```
   LAKEFS_ACCESS_KEY_ID=<your_access_key>
   LAKEFS_SECRET_ACCESS_KEY=<your_secret_key>
   ```
3. Click "Setup", then run:

```bash
make lakefs
```

`make lakefs` will fix LakeFS volume permissions, create the MinIO bucket, and create the `fraud-detection` repository.

### 2.4.2. Create first dataset

Edit **`src/config.yaml` → `dataset_creation`** (time range, split ratios, comment, optional `feast_parquet_path`). Production pipelines use a moving window; experimentation uses these date ranges.

```bash
# Create — all parameters come from src/config.yaml
make dataset

# Or use the raw commands for listing / inspecting config
docker compose -f platform/infrastructure/docker-compose.yml --profile ml-pipeline \
  run --rm preprocess create-dataset list
docker compose -f platform/infrastructure/docker-compose.yml --profile ml-pipeline \
  run --rm preprocess create-dataset show-config
```

### 2.4.3. Verify in LakeFS UI

- Open **http://localhost:8000**
- Navigate to repository `fraud-detection` → branch `main`
- Browse to `datasets/dataset_xxx/` to see your `train.parquet`, `val.parquet`, `test.parquet`


# 3. Usage

#### 3.1.1.4. Monitoring (python file) + Monitoring drift types
Right now it uses default 10000 hardcoded because PRODUCTION uses dag_config.yaml sample_size which overwirte it. Monitoring is running with Airflow.

**Monitoring drifts table**
| Drift Type | Description | Module | Notes |
|------------|--------|--------|-------|
| P(X) - Input | Feature distribution changes | `input_drift.py` | Fully functional |
| P(Y) - Label | Fraud rate changes | `label_drift.py` | Requires labeled data |
| P(Y\|X) - Prediction | Model output distribution changes | `prediction_drift.py` | Requires pred logging |
| P(X\|Y) - Conditional | Feature patterns within classes | `conditional_drift.py` | Requires features + labels |

### 3.1.3. Docker (**manual**) ml-pipeline
You HAVE to run all containers (wait until all services will be up and running - check with docker compose logs).
```bash
make up       # start services
make logs     # tail logs (Ctrl-C to stop)
make ps       # check status
```
It will start:
- PostgreSQL (database)
- Redis (feature cache)
- Feast server (feature serving)
- LakeFS → http://localhost:8000
- MinIO → http://localhost:9020
- Airflow (orchestration)
- Inference API (always ready for predictions)
- MLflow UI (experiment tracking) → http://localhost:5000
- Jupyter Lab (exploration) → http://localhost:8888

#### 3.1.3.1. Notebooks
Are for Data Scientist to experiment with model architectures and feature engineering/selection.
You can access jupyter notebook, when you run docker compose up jupyter (when inside platform/infrastructure) with:
URL: http://localhost:8888. Why notebooks run in docker container? For two main reasons:
- to ensure the same versions of packages (if something work in jupyter, it should work in entire system)
- servers on which end-to-end system are hosted are very minimal. To avoid complications with remote accessing notebook to vscode or other editors, system provide with self contained editor for notebooks.

#### 3.1.3.2. Preprocessing

```bash
make preprocess                # full extraction → feature engineering → offline store
make preprocess-incremental    # only rows newer than the latest timestamp in the offline store
```

To preprocess and create a dataset in one step:
```bash
docker compose -f platform/infrastructure/docker-compose.yml --profile ml-pipeline \
  run --rm preprocess preprocess --create-dataset true
```

This will extract → transform → load to Feast, then create a versioned LakeFS dataset (reuses an existing one if parameters match). Copy the returned `dataset_id` and set it in `src/config.yaml → dataset_path`.

To update only the online (Redis) store for inference:
```bash
docker compose -f platform/infrastructure/docker-compose.yml --profile ml-pipeline \
  run --rm preprocess preprocess --fit false --online true --offline false
```

#### 3.1.3.3. Training

Training requires `dataset_path` to be set in `src/config.yaml`. Get the dataset id from LakeFS:
http://localhost:8000 → log in → repository `fraud-detection` → `datasets/` → copy the `dataset_id` (e.g. `dataset_20251110_124319`) → paste into `src/config.yaml → dataset_path`.

```bash
make train
```

Monitor runs in MLflow UI: **http://localhost:5000**

#### 3.1.3.4. Inference
Inference is always running (currently). You can check predict with:
```bash
curl -X POST http://localhost:6000/predict -d '{"transaction_id": "123"}'
```

#### 3.1.3.5. Adding new features
See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed MLE workflow.

**Quick steps:**
1. DS experiments in `notebooks/create_data.ipynb`
2. MLE implements in `etl/transform.py` - preprocessing pipleline
3. Update `feast_repo/features.py` - FeatureViews
4. Run `feast apply`
5. Update `src/cli.py` - add new features when get_historical_features
6. Test and deploy

**Current features categories**
**1. transaction_base_features**
- amt_log: Log-transformed amount
- unix_time: Transaction timestamp
- distance: Euclidean distance customer-merchant

**2. temporal_features**
- hour: Hour of day (0-23)
- dayofweek: Day of week (0-6)
- month: Month (1-12)
- is_weekend: Weekend indicator (0/1)

**3. geo_features**
- lat, long: Customer location
- merch_lat, merch_long: Merchant location

**4. categorical_encoded_features**
- merchant_enc: Merchant fraud rate (target encoded)
- job_enc: Job fraud rate (target encoded)
- gender_enc: Gender (0=M, 1=F)
- age: Customer age


## 3.2. Production
Production is automated, but you can trigger airflow dag files execution for testing purposes.
You can edit dag_config.yaml to change schedule with corn references:
```
 ┌───────────── minute (0 - 59)
 │ ┌───────────── hour (0 - 23)
 │ │ ┌───────────── day of month (1 - 31)
 │ │ │ ┌───────────── month (1 - 12)
 │ │ │ │ ┌───────────── day of week (0 - 6) (Sunday=0)
 │ │ │ │ │
 * * * * *
"0 2 * * *"      # Daily at 2 AM
"0 6 * * 1"      # Every Monday at 6 AM
"0 */6 * * *"    # Every 6 hours
"30 8 * * 1-5"   # Weekdays at 8:30 AM
"0 0 1 * *"      # First day of month at midnight
```
To handle timezones we keep UTC schedules (dag files), but document it in CET
   ```python
   schedule_interval='0 2 * * *'  # 2 AM UTC = 3-4 AM Warsaw
   ```
**Always use `catchup=False`** unless you need backfilling

### 3.2.1. Manual triggering (testing dags)
You can check how automated pipeline works with
http://localhost:8080
Default log cred admin/admin

Trigger feature engineering pipeline
```bash
docker exec fraud-airflow-scheduler airflow dags trigger feature_engineering_pipeline
```
Trigger model training pipeline
```bash
docker exec fraud-airflow-scheduler airflow dags trigger model_training_pipeline
```
Trigger monitoring pipeline
```bash
docker exec fraud-airflow-scheduler airflow dags trigger feature_monitoring_pipeline
```
Other commands:
list all feature engineering pipeline runs
```bash
docker exec fraud-airflow-scheduler airflow dags list-runs -d feature_engineering_pipeline
```
list all model training pipeline runs
```bash
docker exec fraud-airflow-scheduler airflow dags list-runs -d model_training_pipeline
```
list all monitoring pipeline runs
```bash
docker exec fraud-airflow-scheduler airflow dags list-runs -d feature_monitoring_pipeline
```

# 4. Troubleshooting
* Starting from scratch
```bash
make clean
rm -f feast_repo/data/feature_repo_data/registry.db feast_repo/data/offline_store/*.parquet
```
* For datasets when LakeFS does not allow to add new dataset with the same name or you just want to delete existing
Delete and recreate the MinIO bucket
```bash
docker exec fraud-minio mc rm --recursive --force myminio/fraud-detection-datasets
docker exec fraud-minio mc rb myminio/fraud-detection-datasets
docker exec fraud-minio mc mb myminio/fraud-detection-datasets
```
* Verify after deletion
```bash
docker exec fraud-minio mc ls myminio/fraud-detection-datasets
```
Now you can strat from setup again (excluding environemt and packages install)

* Test extraction only
```bash
python -c "from src.etl.extract import extract_raw_data; df = extract_raw_data(); print(df.shape)"
```
* Test transformation only (with sample data)
```bash
python -c "from src.etl.extract import extract_raw_data; from src.etl.transform import FeatureEngineer; df = extract_raw_data(); fe = FeatureEngineer(); print(fe.transform(df, fit=True).shape)"
```
* Services won't start — remove volumes and restart
```bash
docker compose -f platform/infrastructure/docker-compose.yml down -v
make up
make ps
```
* Feast apply fails
```bash
cd feast_repo
feast validate
feast registry-dump
```
* Feature pipeline fails
Check Postgres connection
```bash
docker exec -it fraud-postgres psql -U frauduser -d frauddb -c "SELECT COUNT(*) FROM fraud_data;"
```
* Test ETL components individually
```bash
python -m etl.extract
python -m etl.transform
```
* Airflow DAG not appearing
Check Airflow logs
```bash
docker logs fraud-airflow-scheduler
docker logs fraud-airflow-webserver
```
* Verify DAG syntax
```bash
python airflow/dags/feature_pipeline.py
```
* Feast apply fails
```bash
cd feast_repo
feast validate
feast registry-dump
```
* Feature engineering fails. Test with small sample
```bash
python -c "from src.etl.extract import extract_raw_data; from src.etl.transform import FeatureEngineer; print(FeatureEngineer().transform(extract_raw_data(limit=10), fit=True))"
```
* Ensure PYTHONPATH
Make sure `PYTHONPATH=/app` is set and package is installed:
```bash
docker compose run --rm preprocess python -c "from src.utils.paths import PROJECT_ROOT; print(PROJECT_ROOT)"
```
* Volume mount issues
Check that volumes are correctly mounted:
```bash
docker compose run --rm preprocess ls -la /app/feast_repo
```

# 5. Contributing
### For Data Scientists:
- [ ] Read notebooks in `notebooks/` for experimentation workflow
- [ ] Understand feature engineering in `src/etl/transform.py`
- [ ] Know how to propose new features (document in notebook)

### For MLEs:
- [ ] Read `CONTRIBUTING.md` for feature implementation workflow
- [ ] Understand `FeatureEngineer` class structure
- [ ] Know how to update Feast feature views
- [ ] Familiar with Airflow DAG structure
- [ ] Can run `tests/integration/test_etl_pipeline.py` to verify changes

### For DevOps:
- [ ] Review `docker-compose.yml` for infrastructure
- [ ] Understand service dependencies
- [ ] Know how to scale (increase Airflow workers)
- [ ] Monitoring setup (WhyLabs credentials)

### For Everyone:
- [ ] Run `make setup` successfully
- [ ] Access Airflow UI at http://localhost:8080
- [ ] Run `test_etl.py` and see all tests pass
- [ ] Understand data flow diagram

# 6. Acknowledgments
- Dataset: [Kaggle Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
- Feast: [Feature Store Framework](https://feast.dev)
- Feast tutorial: [Feast tutorial](https://docs.feast.dev/tutorials/tutorials-overview)
- Airflow: [Workflow Orchestration](https://airflow.apache.org)
- Aifflow tutorial: [Airflow tutorial](https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html)
- WhyLogs: [Whylogs Documentation](https://whylogs.readthedocs.io/)
- Mlflow: [Mlflow Documentation](https://mlflow.org/docs/latest)
See also: [What is Parquet?](https://www.qlik.com/blog/what-is-the-parquet-file-format-use-cases-and-benefits)