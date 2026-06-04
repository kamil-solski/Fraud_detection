"""
Utility to load DAG configuration from YAML file.

Usage in DAG files:
    from config import load_dag_config, get_docker_mounts, get_schedule
    from datetime import datetime
    
    config = load_dag_config()
    
    with DAG(
        'my_dag',
        schedule_interval=get_schedule('feature_engineering'),
        start_date=datetime(2025, 11, 1),  # HARDCODED - historical marker!
        ...
    ) as dag:
        ...

Note: We import from 'config', not 'airflow.config', to avoid shadowing
the Apache Airflow package.
"""

import os
import yaml
from pathlib import Path
from datetime import datetime
from docker.types import Mount

def load_dag_config():
    """Load DAG configuration from YAML file."""
    config_path = Path(__file__).parent / 'dag_config.yaml'
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def get_schedule(dag_name, config=None):
    """
    Get schedule for a specific DAG.
    
    Args:
        dag_name: Name of the DAG ('feature_engineering', 'model_training', 'feature_monitoring')
        config: Optional config dict (if already loaded)
    
    Returns:
        str: Cron expression for the schedule
    """
    if config is None:
        config = load_dag_config()
    
    return config['schedules'].get(dag_name)


def get_docker_config(config=None):
    """Get Docker-related configuration."""
    if config is None:
        config = load_dag_config()
    
    return config['docker']


def get_notification_config(config=None):
    """Get notification configuration for default_args."""
    if config is None:
        config = load_dag_config()
    
    return config['notifications']


def get_docker_mounts(config=None):
    """
    Get Docker mounts for DAG tasks.
    
    Returns:
        list: List of docker.types.Mount objects
    """
    if config is None:
        config = load_dag_config()
    
    paths = config['paths']
    project_root = os.environ.get('PROJECT_ROOT', paths['project_root'])

    mounts = [
        Mount(
            source=f"{project_root}/{paths['feast_repo']}",
            target='/app/feast_repo',
            type='bind'
        ),
        Mount(
            source=f"{project_root}/{paths['experiments']}",
            target='/app/experiments',
            type='bind'
        ),
        Mount(
            source=f"{project_root}/{paths['scripts']}",
            target='/app/scripts',
            type='bind'
        ),
    ]
    
    return mounts


def get_default_args(dag_name, config=None):
    """
    Get default_args for a DAG based on its configuration.
    
    Args:
        dag_name: Name of the DAG ('feature_engineering', 'model_training', 'feature_monitoring')
        config: Optional config dict (if already loaded)
    
    Returns:
        dict: default_args for Airflow DAG
    """
    if config is None:
        config = load_dag_config()
    
    from datetime import timedelta
    
    notification_config = config['notifications']
    
    # Base default_args
    default_args = {
        'owner': notification_config['owner'],
        'depends_on_past': False,
        'email_on_failure': notification_config['email_on_failure'],
        'email_on_retry': notification_config['email_on_retry'],
    }
    
    # DAG-specific overrides
    if dag_name == 'feature_engineering':
        default_args['retries'] = 2
        default_args['retry_delay'] = timedelta(minutes=5)
    elif dag_name == 'model_training':
        training_config = config['training']
        default_args['retries'] = training_config['retries']
        default_args['retry_delay'] = timedelta(minutes=training_config['retry_delay_minutes'])
        default_args['owner'] = 'ml_team'
    elif dag_name == 'feature_monitoring':
        default_args['retries'] = 1
        default_args['retry_delay'] = timedelta(minutes=5)
    
    return default_args

