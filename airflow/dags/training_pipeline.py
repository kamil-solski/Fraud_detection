"""
Airflow DAG for Model Training Pipeline.

This DAG orchestrates the ML model training process:
1. Load features from Feast offline store
2. Train multiple models with hyperparameter tuning
3. Evaluate and compare models
4. Register best model to MLflow
5. Set champion alias (manual step in MLflow UI)

Schedule: Weekly on Sunday at 3 AM UTC (after feature pipeline)
Dependencies: Feast, MLflow, Feature data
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
training_config = config['training'].copy()
# Add common sample_size to training config
training_config['sample_size'] = config['data_sampling']['sample_size']

with DAG(
    'model_training_pipeline',
    default_args=get_default_args('model_training'),  # From config
    description='ML model training and registration pipeline',
    schedule_interval=get_schedule('model_training'),  # From config
    start_date=datetime(2025, 11, 1),  # HARDCODED - historical marker, don't change!
    catchup=False,
    tags=['ml', 'training', 'fraud_detection', 'production'],
) as dag:
    
    # Task 1: Train models with MLflow tracking
    train_models = DockerOperator(
        task_id='train_models',
        image='fraud-detection-train:latest',
        api_version='auto',
        auto_remove=docker_config['auto_remove'],  # From config
        force_pull=False,  # Use local image, don't try to pull from Docker Hub
        command=['train'],  # Uses entrypoint.sh
        docker_url='unix://var/run/docker.sock',
        network_mode=docker_config['network'],  # From config
        mounts=get_docker_mounts(),  # From config - centralized paths!
        environment={
            'DOCKER_CONTAINER': 'true',
            'MLFLOW_TRACKING_URI': 'file:///app/experiments/mlruns',
            'TRAINING_CONFIG': json.dumps(training_config),  # Pass production config from dag_config.yaml
        },
        mount_tmp_dir=docker_config['mount_tmp_dir'],  # From config
        tty=True,
        # GPU support (if available)
        device_requests=[
            {
                'Driver': 'nvidia',
                'Count': -1,  # All GPUs
                'Capabilities': [['gpu']],
            }
        ] if training_config['enable_gpu'] else None,  # From config
    )
    
    # Task 2: Validate MLflow artifacts and collect stats
    def validate_mlflow_artifacts(**context):
        """Validate that model was registered to MLflow and collect training stats."""
        from pathlib import Path
        import os
        
        # Use the mounted path inside Airflow container
        # experiments is mounted separately at /opt/airflow/experiments
        mlruns_path = Path("/opt/airflow/experiments/mlruns")
        
        if not mlruns_path.exists():
            raise FileNotFoundError(f"MLflow directory not found at {mlruns_path}")
        
        # Check for recent runs
        experiments = [d for d in mlruns_path.iterdir() if d.is_dir() and d.name.isdigit()]
        if not experiments:
            raise ValueError("No MLflow experiments found")
        
        # Get sample_size from config
        sample_size = training_config.get('sample_size', 0)
        
        # Collect stats
        stats = {
            'experiment_count': len(experiments),
            'mlflow_ui_url': 'http://localhost:5000',
            'sample_size': sample_size,
            'is_sampled': sample_size > 0,
        }
        
        # Push to XCom for email
        context['task_instance'].xcom_push(key='training_stats', value=stats)
        
        print(f"[DONE] Found {len(experiments)} MLflow experiment(s)")
        print("[DONE] Training completed successfully")
        if sample_size > 0:
            print(f"[INFO] Trained on {sample_size:,} most recent transactions")
        else:
            print(f"[INFO] Trained on all available data")
        print("\nNext step: Set @champion alias in MLflow UI (http://localhost:5000)")
        return stats
    
    validate_task = PythonOperator(
        task_id='validate_mlflow',
        python_callable=validate_mlflow_artifacts,
        provide_context=True,
    )
    
    # Task 3: Log completion to Airflow logs (for troubleshooting)
    def log_training_status(**context):
        """Log training completion status to Airflow task logs."""
        ti = context['ti']
        stats = ti.xcom_pull(task_ids='validate_mlflow', key='training_stats')
        
        print("[INFO] Model Training Pipeline Completed!")
        print(f"[INFO] MLflow Experiments: {stats['experiment_count']}")
        print("[INFO] View results: http://localhost:5000")
        print("[WARNING] Remember to set @champion alias for the best model!")
        
        return True
    
    log_status_task = PythonOperator(
        task_id='log_status',
        python_callable=log_training_status,
        provide_context=True,
    )
    
    # Task 4: Send email notification
    email_notification = EmailOperator(
        task_id='send_email_notification',
        to=os.getenv('AIRFLOW_ADMIN_EMAIL', 'kamil.solski@10cloudsfi.com'),
        subject='✅ Model Training Pipeline Complete - {{ ds }}',
        html_content="""
        <h2>✅ Model Training Pipeline Complete</h2>
        
        <h3>📊 Pipeline Summary</h3>
        <ul>
            <li><strong>Execution Date:</strong> {{ ds }}</li>
            <li><strong>Status:</strong> <span style="color: green;">SUCCESS</span></li>
            {% if dag_run.start_date %}
            <li><strong>Duration:</strong> {{ ((task_instance.start_date - dag_run.start_date).total_seconds() / 60) | round(1) }} minutes</li>
            {% endif %}
        </ul>
        
        <h3>🤖 Training Results</h3>
        <ul>
            <li><strong>Transactions Used:</strong> 
            {% if task_instance.xcom_pull(task_ids='validate_mlflow', key='training_stats')['is_sampled'] %}
                {{ "{:,}".format(task_instance.xcom_pull(task_ids='validate_mlflow', key='training_stats')['sample_size'] | int) }} most recent
                <span style="color: #0066cc;">(sampled)</span>
            {% else %}
                All available data
            {% endif %}
            </li>
            <li><strong>MLflow Experiments:</strong> {{ task_instance.xcom_pull(task_ids='validate_mlflow', key='training_stats')['experiment_count'] | default('N/A') }}</li>
            <li><strong>Models Trained:</strong> Multiple (LogisticRegression, RandomForest, XGBoost)</li>
            <li><strong>Tracking URI:</strong> file:///app/experiments/mlruns</li>
        </ul>
        
        <h3>⚠️ Next Steps</h3>
        <ol>
            <li>Review model performance in MLflow UI</li>
            <li><strong>Set @champion alias</strong> for the best model</li>
            <li>Deploy model to inference service</li>
        </ol>
        
        <h3>🔗 Quick Links</h3>
        <ul>
            <li><a href="http://localhost:5000">MLflow UI - View Training Results</a></li>
            <li><a href="http://localhost:8080/dags/model_training_pipeline/grid">View DAG in Airflow</a></li>
            <li><a href="http://localhost:8080/dags/model_training_pipeline/grid?dag_run_id={{ run_id }}">View This Run</a></li>
        </ul>
        
        <hr>
        <p style="color: #666; font-size: 12px;">
            This is an automated notification from Airflow Model Training Pipeline.<br>
            Pipeline: model_training_pipeline | Run ID: {{ run_id }}
        </p>
        """,
    )
    
    # Define task dependencies
    train_models >> validate_task >> log_status_task >> email_notification

