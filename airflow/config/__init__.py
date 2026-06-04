"""Configuration module for Airflow DAGs.

This __init__.py allows importing config utilities directly:
    from config import load_dag_config, get_docker_mounts

Note: This is in a 'config' directory, NOT 'airflow', to avoid 
shadowing the Apache Airflow package.
"""

from .dag_loader import (
    load_dag_config,
    get_schedule,
    get_docker_config,
    get_docker_mounts,
    get_default_args,
)

__all__ = [
    'load_dag_config',
    'get_schedule',
    'get_docker_config',
    'get_docker_mounts',
    'get_default_args',
]

