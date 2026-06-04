"""
Airflow DAG for Feature Engineering Pipeline.

This DAG orchestrates the ETL pipeline for fraud detection features:
1. Extract raw data from PostgreSQL
2. Transform and engineer features
3. Load features to Feast offline store
4. Optionally materialize to online store (Redis)

Schedule: Daily at 2 AM UTC
Dependencies: PostgreSQL, Feast, Redis (optional)
"""

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.operators.python import PythonOperator
from airflow.operators.email import EmailOperator
from datetime import datetime, timedelta
import sys
from pathlib import Path
import os
import json

# Add parent of config directory to Python path to import config as a package
# Note: We use 'config' not 'airflow.config' to avoid shadowing Apache Airflow
# In Docker: /opt/airflow/fraud_detection/airflow (so we can import config)
# Locally: <project_root>/airflow (so we can import config)
config_parent = Path('/opt/airflow/fraud_detection/airflow')
if not config_parent.exists():
    # Running locally
    config_parent = Path(__file__).parent.parent
sys.path.insert(0, str(config_parent))

from config import (
    load_dag_config,
    get_schedule,
    get_default_args,
    get_docker_config,
    get_docker_mounts,
)

# Load centralized configuration
config = load_dag_config()
docker_config = get_docker_config()
fe_config = config['feature_engineering'].copy()
# Add common sample_size to feature engineering config
fe_config['sample_size'] = config['data_sampling']['sample_size']

with DAG(
    'feature_engineering_pipeline',
    default_args=get_default_args('feature_engineering'),  # From config
    description='ETL pipeline for fraud detection features',
    schedule_interval=get_schedule('feature_engineering'),  # From config
    start_date=datetime(2025, 11, 1),  # HARDCODED - historical marker, don't change!
    catchup=False,
    tags=['feature_engineering', 'etl', 'fraud_detection', 'production'],
) as dag:
    
    # Task 1: Run feature preprocessing (extract + transform + load)
    preprocess_features = DockerOperator(
        task_id='preprocess_features',
        image='fraud-detection-preprocess:latest',
        api_version='auto',
        auto_remove=docker_config['auto_remove'],  # From config
        force_pull=False,  # Use local image, don't try to pull from Docker Hub
        command=['preprocess'],  # No CLI args - config passed via env var
        docker_url='unix://var/run/docker.sock',
        network_mode=docker_config['network'],  # From config
        mounts=get_docker_mounts(),  # From config - centralized paths!
        environment={
            'DOCKER_CONTAINER': 'true',
            'PREPROCESS_CONFIG': json.dumps(fe_config),  # Pass production config from dag_config.yaml
        },
        mount_tmp_dir=docker_config['mount_tmp_dir'],  # From config
        tty=True,
    )
    
    # Task 2: Validate feature store (optional - can be added later)
    def validate_features(**context):
        """Validate that features were created successfully."""
        from pathlib import Path
        import pandas as pd
        
        # Use the mounted path inside Airflow container
        # Project is mounted at /opt/airflow/fraud_detection
        parquet_path = Path("/opt/airflow/fraud_detection/feast_repo/data/offline_store/transaction_features.parquet")
        
        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)
            print(f"[DONE] Feature store contains {len(df):,} rows")
            return True
        else:
            raise FileNotFoundError(f"Feature store not found at {parquet_path}")
    
    validate_task = PythonOperator(
        task_id='validate_features',
        python_callable=validate_features,
        provide_context=True,
    )
    
    # Task 3: Collect feature stats for notification
    def collect_feature_stats(**context):
        """Collect feature engineering statistics."""
        from pathlib import Path
        import pandas as pd
        
        # Get feature stats from the newly created parquet file
        parquet_path = Path("/opt/airflow/fraud_detection/feast_repo/data/offline_store/transaction_features.parquet")
        df = pd.read_parquet(parquet_path)
        
        # Get sample_size from config to show what was processed
        sample_size = fe_config.get('sample_size', 0)
        
        # The timestamp column is 'trans_date_trans_time', not 'event_timestamp'
        stats = {
            'row_count': len(df),
            'column_count': df.shape[1],
            'latest_timestamp': str(df['trans_date_trans_time'].max()) if 'trans_date_trans_time' in df.columns else 'N/A',
            'sample_size': sample_size,  # Add configured sample size
            'is_sampled': sample_size > 0,  # Flag to indicate if sampling was used
        }
        
        # Push to XCom for email
        context['task_instance'].xcom_push(key='feature_stats', value=stats)
        
        print(f"[INFO] Collected stats: {stats}")
        return stats
    
    collect_stats_task = PythonOperator(
        task_id='collect_stats',
        python_callable=collect_feature_stats,
        provide_context=True,
    )
    
    # Task 4: Log completion to Airflow logs (for troubleshooting)
    def log_pipeline_status(**context):
        """Log pipeline completion status to Airflow task logs."""
        ti = context['ti']
        stats = ti.xcom_pull(task_ids='collect_stats', key='feature_stats')
        
        print("[INFO] Feature Engineering Pipeline Completed!")
        print(f"[INFO] Processed {stats['row_count']:,} transactions")
        print(f"[INFO] Generated {stats['column_count']} features")
        print(f"[INFO] Latest timestamp: {stats['latest_timestamp']}")
        print("[INFO] Features available in Feast offline store")
        
        return True
    
    log_status_task = PythonOperator(
        task_id='log_status',
        python_callable=log_pipeline_status,
        provide_context=True,
    )
    
    # Task 5: Send email notification
    email_notification = EmailOperator(
        task_id='send_email_notification',
        to=os.getenv('AIRFLOW_ADMIN_EMAIL', 'kamil.solski@10cloudsfi.com'),
        subject='✅ Feature Engineering Pipeline Complete - {{ ds }}',
        html_content="""
        <h2>✅ Feature Engineering Pipeline Complete</h2>
        
        <h3>📊 Pipeline Summary</h3>
        <ul>
            <li><strong>Execution Date:</strong> {{ ds }}</li>
            <li><strong>Status:</strong> <span style="color: green;">SUCCESS</span></li>
            {% if dag_run.start_date %}
            <li><strong>Duration:</strong> {{ ((task_instance.start_date - dag_run.start_date).total_seconds() / 60) | round(1) }} minutes</li>
            {% endif %}
        </ul>
        
        <h3>📈 Feature Statistics</h3>
        <ul>
            <li><strong>Transactions Processed:</strong> {{ "{:,}".format(task_instance.xcom_pull(task_ids='collect_stats', key='feature_stats')['row_count'] | default(0) | int) }}
            {% if task_instance.xcom_pull(task_ids='collect_stats', key='feature_stats')['is_sampled'] %}
                <span style="color: #0066cc;">(most recent, sample_size: {{ "{:,}".format(task_instance.xcom_pull(task_ids='collect_stats', key='feature_stats')['sample_size'] | int) }})</span>
            {% else %}
                <span style="color: #666;">(all data)</span>
            {% endif %}
            </li>
            <li><strong>Features Created:</strong> {{ task_instance.xcom_pull(task_ids='collect_stats', key='feature_stats')['column_count'] | default('N/A') }} columns</li>
            <li><strong>Latest Timestamp:</strong> {{ task_instance.xcom_pull(task_ids='collect_stats', key='feature_stats')['latest_timestamp'] | default('N/A') }}</li>
        </ul>
        
        <h3>🔗 Quick Links</h3>
        <ul>
            <li><a href="http://localhost:8080/dags/feature_engineering_pipeline/grid">View DAG in Airflow</a></li>
            <li><a href="http://localhost:8080/dags/feature_engineering_pipeline/grid?dag_run_id={{ run_id }}">View This Run</a></li>
        </ul>
        
        <hr>
        <p style="color: #666; font-size: 12px;">
            This is an automated notification from Airflow Feature Engineering Pipeline.<br>
            Pipeline: feature_engineering_pipeline | Run ID: {{ run_id }}
        </p>
        """,
    )
    
    # Define task dependencies
    preprocess_features >> validate_task >> collect_stats_task >> log_status_task >> email_notification
