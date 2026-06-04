"""
Airflow DAG for Feature Monitoring Pipeline.

This DAG monitors feature quality and data drift using WhyLogs:
1. Load current features from Feast
2. Profile features with WhyLogs
3. Compare with baseline (reference profile)
4. Detect data drift
5. Send alerts if drift detected (optional)

Schedule: Daily at 4 AM UTC (after feature pipeline)
Dependencies: Feast, WhyLogs, WhyLabs (optional)

Prerequisites:
    1. Set WhyLabs credentials (if using WhyLabs cloud):
        export WHYLABS_DEFAULT_ORG_ID="your-org-id"
        export WHYLABS_API_KEY="your-api-key"
        export WHYLABS_DEFAULT_DATASET_ID="your-dataset-id"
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
monitoring_config = config['monitoring'].copy()
# Add common sample_size to monitoring config
monitoring_config['sample_size'] = config['data_sampling']['sample_size']
whylabs_config = config['whylabs']

with DAG(
    'feature_monitoring_pipeline',
    default_args=get_default_args('feature_monitoring'),  # From config
    description='Feature monitoring and data drift detection',
    schedule_interval=get_schedule('feature_monitoring'),  # From config
    start_date=datetime(2025, 11, 1),  # HARDCODED - historical marker, don't change!
    catchup=False,
    tags=['monitoring', 'drift_detection', 'whylogs', 'fraud_detection', 'production'],
) as dag:
    
    # Task 1: Run feature monitoring with WhyLogs
    # Build environment variables dynamically based on config
    env_vars = {
        'DOCKER_CONTAINER': 'true',
        'MONITORING_CONFIG': json.dumps(monitoring_config),  # Pass production config from dag_config.yaml
    }
    
    # Add WhyLabs credentials if enabled (from Airflow Variables)
    if monitoring_config['enable_whylabs']:
        env_vars.update({
            'WHYLABS_DEFAULT_ORG_ID': f"{{{{ var.value.{whylabs_config['org_id_var']} }}}}",
            'WHYLABS_API_KEY': f"{{{{ var.value.{whylabs_config['api_key_var']} }}}}",
            'WHYLABS_DEFAULT_DATASET_ID': f"{{{{ var.value.{whylabs_config['dataset_id_var']} }}}}",
        })
    
    monitor_features = DockerOperator(
        task_id='monitor_features',
        image='fraud-detection-preprocess:latest',  # Reuse preprocess image (has whylogs)
        api_version='auto',
        auto_remove=docker_config['auto_remove'],  # From config
        force_pull=False,  # Use local image, don't try to pull from Docker Hub
        command=['monitoring'],  # Uses entrypoint.sh
        docker_url='unix://var/run/docker.sock',
        network_mode=docker_config['network'],  # From config
        mounts=get_docker_mounts(),  # From config - centralized paths!
        environment=env_vars,  # Dynamic based on config
        mount_tmp_dir=docker_config['mount_tmp_dir'],  # From config
        tty=True,
    )
    
    # Task 2: Analyze monitoring results and collect stats
    def analyze_drift_results(**context):
        """Analyze drift detection results from monitoring task."""
        from pathlib import Path
        import json
        
        paths = config['paths']
        drift_reports_dir = Path(f"{paths['project_root']}/experiments/drift_reports")
        
        # Get sample_size from config
        sample_size = monitoring_config.get('sample_size', 0)
        
        stats = {
            'drift_detected': False,
            'drifted_features': [],
            'drift_score': 0.0,
            'total_features': 0,
            'sample_size': sample_size,  # Add sample size from config
            'status': 'unknown',
            'report_found': False,
        }
        
        # Look for most recent drift report
        if drift_reports_dir.exists():
            drift_reports = sorted(drift_reports_dir.glob('drift_*.json'))
            
            if drift_reports:
                latest_report = drift_reports[-1]
                stats['report_found'] = True
                
                print(f"[INFO] Analyzing drift report: {latest_report.name}")
                
                try:
                    with open(latest_report, 'r') as f:
                        drift_data = json.load(f)
                    
                    # Extract drift information
                    stats['drift_detected'] = drift_data.get('drift_detected', False)
                    stats['total_features'] = drift_data.get('total_features_monitored', 0)
                    stats['drift_score'] = drift_data.get('summary', {}).get('max_drift_score', 0.0)
                    stats['status'] = 'success'
                    
                    # Extract drifted features
                    drifted = drift_data.get('drifted_features', [])
                    stats['drifted_features'] = [f['feature'] for f in drifted]
                    stats['drifted_features_count'] = len(stats['drifted_features'])
                    
                    # Log results
                    if stats['drift_detected']:
                        print(f"[WARNING] DRIFT DETECTED!")
                        print(f"[WARNING] Drifted features: {stats['drifted_features_count']}/{stats['total_features']}")
                        print(f"[WARNING] Max drift score: {stats['drift_score']:.3f}")
                        for feature in stats['drifted_features'][:5]:
                            print(f"[WARNING]   - {feature}")
                    else:
                        print(f"[INFO] No significant drift detected")
                        print(f"[INFO] Monitored {stats['total_features']} features")
                        print(f"[INFO] Max drift score: {stats['drift_score']:.3f}")
                    
                except Exception as e:
                    print(f"[ERROR] Failed to parse drift report: {e}")
                    stats['status'] = 'error'
            else:
                print("[WARNING] No drift reports found")
                stats['status'] = 'warning'
        else:
            print(f"[WARNING] Drift reports directory not found: {drift_reports_dir}")
            stats['status'] = 'warning'
        
        # Push stats to XCom for downstream tasks
        context['task_instance'].xcom_push(key='monitoring_stats', value=stats)
        
        return stats['status'] == 'success'
    
    analyze_task = PythonOperator(
        task_id='analyze_drift',
        python_callable=analyze_drift_results,
        provide_context=True,
    )
    
    # Task 3: Log alerts to Airflow logs (for troubleshooting)
    def log_drift_alerts(**context):
        """Log alerts to Airflow task logs."""
        ti = context['ti']
        stats = ti.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')
        
        if stats and stats.get('drift_detected'):
            print("[WARNING] Data drift detected!")
            print("[WARNING] Potential data quality issues!")
            print("[WARNING] Check monitoring dashboard")
        else:
            print("[INFO] No significant drift detected")
            print("[INFO] Data quality looks good")
        
        return True
    
    log_alerts_task = PythonOperator(
        task_id='log_alerts',
        python_callable=log_drift_alerts,
        provide_context=True,
    )
    
    # Task 4: Send email notification
    email_notification = EmailOperator(
        task_id='send_email_notification',
        to=os.getenv('AIRFLOW_ADMIN_EMAIL', 'kamil.solski@10cloudsfi.com'),
        subject='{% if task_instance.xcom_pull(task_ids="analyze_drift", key="monitoring_stats")["drift_detected"] %}🚨 Data Drift Detected{% else %}✅ Monitoring Complete{% endif %} - {{ ds }}',
        html_content="""
        <h2>{% if task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['drift_detected'] %}🚨 Data Drift Detected{% else %}✅ Feature Monitoring Complete{% endif %}</h2>
        
        <h3>📊 Monitoring Summary</h3>
        <ul>
            <li><strong>Execution Date:</strong> {{ ds }}</li>
            <li><strong>Status:</strong> {% if task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['drift_detected'] %}<span style="color: red;">DRIFT DETECTED</span>{% else %}<span style="color: green;">NO DRIFT</span>{% endif %}</li>
            {% if dag_run.start_date %}
            <li><strong>Duration:</strong> {{ ((task_instance.start_date - dag_run.start_date).total_seconds() / 60) | round(1) }} minutes</li>
            {% endif %}
        </ul>
        
        <h3>📈 Monitoring Results</h3>
        <ul>
            <li><strong>Transactions Monitored:</strong> {{ "{:,}".format(task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['sample_size'] | default(0) | int) }} most recent</li>
            <li><strong>Drift Detection:</strong> {% if task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['drift_detected'] %}<span style="color: red;">DRIFT DETECTED</span>{% else %}<span style="color: green;">NO DRIFT</span>{% endif %}</li>
            <li><strong>Features Monitored:</strong> {{ task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['total_features'] | default(0) }}</li>
            <li><strong>Drifted Features:</strong> {{ task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['drifted_features_count'] | default(0) }}</li>
            <li><strong>Max Drift Score:</strong> {{ "%.3f"|format(task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['drift_score'] | default(0.0)) }}</li>
            <li><strong>Status:</strong> {{ task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['status'] | default('unknown') | upper }}</li>
        </ul>
        
        {% if task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['drifted_features'] %}
        <h3>🚨 Drifted Features:</h3>
        <ul>
        {% for feature in task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['drifted_features'] %}
            <li><code>{{ feature }}</code></li>
        {% endfor %}
        </ul>
        {% endif %}
        
        {% if task_instance.xcom_pull(task_ids='analyze_drift', key='monitoring_stats')['drift_detected'] %}
        <h3>⚠️ Action Required</h3>
        <ol>
            <li>Review WhyLogs profiles for drift details</li>
            <li>Check recent data changes</li>
            <li>Investigate upstream data sources</li>
            <li>Consider retraining models if drift is significant</li>
        </ol>
        {% endif %}
        
        <h3>🔗 Quick Links</h3>
        <ul>
            <li><a href="http://localhost:8080/dags/feature_monitoring_pipeline/grid">View DAG in Airflow</a></li>
            <li><a href="http://localhost:8080/dags/feature_monitoring_pipeline/grid?dag_run_id={{ run_id }}">View This Run</a></li>
        </ul>
        
        <hr>
        <p style="color: #666; font-size: 12px;">
            This is an automated notification from Airflow Feature Monitoring Pipeline.<br>
            Pipeline: feature_monitoring_pipeline | Run ID: {{ run_id }}
        </p>
        """,
    )
    
    # Define task dependencies
    monitor_features >> analyze_task >> log_alerts_task >> email_notification
