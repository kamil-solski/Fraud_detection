"""LakeFS client wrapper for dataset operations."""

import os
import requests
from pathlib import Path
from typing import Optional, Dict
import time

# Auto-load .env file if it exists
try:
    from dotenv import load_dotenv
    
    # Try to find .env file in platform/infrastructure/ directory
    env_path = Path(__file__).resolve().parent.parent.parent / "platform" / "infrastructure" / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    # python-dotenv not installed, skip
    pass


class LakeFSClient:
    """Wrapper for LakeFS operations using REST API."""
    
    def __init__(
        self,
        host: str = None,
        access_key: str = None,
        secret_key: str = None
    ):
        """
        Initialize LakeFS client.
        
        Args:
            host: LakeFS server URL
            access_key: LakeFS access key ID
            secret_key: LakeFS secret access key
        """
        self.host = (host or os.getenv('LAKEFS_HOST', 'http://localhost:8000')).rstrip('/')
        self.access_key = access_key or os.getenv('LAKEFS_ACCESS_KEY_ID')
        self.secret_key = secret_key or os.getenv('LAKEFS_SECRET_ACCESS_KEY')
        self.repository = 'fraud-detection'
        
        # Set up session with authentication
        self.session = requests.Session()
        if self.access_key and self.secret_key:
            self.session.auth = (self.access_key, self.secret_key)
    
    def wait_for_lakefs(self, timeout: int = 30) -> bool:
        """
        Wait for LakeFS to be ready.
        
        Args:
            timeout: Maximum time to wait in seconds
            
        Returns:
            True if LakeFS is ready, False otherwise
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                response = self.session.get(f"{self.host}/_health")
                if response.status_code == 200:
                    print("LakeFS is ready")
                    return True
            except requests.exceptions.ConnectionError:
                pass
            time.sleep(2)
        
        print(f"LakeFS not ready after {timeout} seconds")
        return False
    
    def ensure_repository(self, storage_namespace: str = None) -> bool:
        """
        Create repository if it doesn't exist.
        
        Args:
            storage_namespace: S3 namespace for the repository
            
        Returns:
            True if repository exists or was created successfully
        """
        # Check if repository exists
        try:
            response = self.session.get(f"{self.host}/api/v1/repositories/{self.repository}")
            if response.status_code == 200:
                print(f"Repository '{self.repository}' already exists")
                return True
        except requests.exceptions.RequestException:
            pass
        
        # Create repository
        if storage_namespace is None:
            storage_namespace = f"s3://fraud-detection-datasets"
        
        create_data = {
            "name": self.repository,
            "storage_namespace": storage_namespace,
            "default_branch": "main"
        }
        
        try:
            response = self.session.post(
                f"{self.host}/api/v1/repositories",
                json=create_data
            )
            
            if response.status_code in [200, 201]:
                print(f"Repository '{self.repository}' created successfully")
                return True
            else:
                print(f"Failed to create repository: {response.status_code} - {response.text}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"Error creating repository: {e}")
            return False
    
    def upload_file(
        self,
        local_path: Path,
        lakefs_path: str,
        branch: str = 'main'
    ) -> bool:
        """
        Upload file to LakeFS.
        
        Args:
            local_path: Path to local file
            lakefs_path: Path in LakeFS (e.g., 'datasets/xyz/train.parquet')
            branch: Branch name
            
        Returns:
            True if upload successful
        """
        url = f"{self.host}/api/v1/repositories/{self.repository}/branches/{branch}/objects"
        
        # Ensure lakefs_path doesn't start with /
        lakefs_path = lakefs_path.lstrip('/')
        
        params = {'path': lakefs_path}
        
        try:
            with open(local_path, 'rb') as f:
                response = self.session.post(
                    url,
                    params=params,
                    data=f,
                    headers={'Content-Type': 'application/octet-stream'}
                )
            
            if response.status_code in [200, 201]:
                print(f"Uploaded: {lakefs_path}")
                return True
            else:
                print(f"Failed to upload {lakefs_path}: {response.status_code} - {response.text}")
                return False
        except Exception as e:
            print(f"Error uploading file: {e}")
            return False
    
    def commit(
        self,
        branch: str,
        message: str,
        metadata: dict = None
    ) -> Optional[str]:
        """
        Commit changes with metadata.
        
        Args:
            branch: Branch name
            message: Commit message
            metadata: Optional metadata dictionary
            
        Returns:
            Commit hash if successful, None otherwise
        """
        url = f"{self.host}/api/v1/repositories/{self.repository}/branches/{branch}/commits"
        
        commit_data = {
            "message": message,
            "metadata": metadata or {}
        }
        
        try:
            response = self.session.post(url, json=commit_data)
            
            if response.status_code in [200, 201]:
                commit_id = response.json().get('id')
                print(f"Committed successfully: {commit_id}")
                return commit_id
            else:
                print(f"Failed to commit: {response.status_code} - {response.text}")
                return None
        except Exception as e:
            print(f"Error committing: {e}")
            return None
    
    def download_file(
        self,
        lakefs_path: str,
        local_path: Path,
        branch: str = 'main',
        commit: str = None
    ) -> bool:
        """
        Download file from LakeFS.
        
        Args:
            lakefs_path: Path in LakeFS
            local_path: Local destination path
            branch: Branch name
            commit: Specific commit ID (optional)
            
        Returns:
            True if download successful
        """
        # Ensure lakefs_path doesn't start with /
        lakefs_path = lakefs_path.lstrip('/')
        
        # Use commit if specified, otherwise use branch
        ref = commit if commit else branch
        url = f"{self.host}/api/v1/repositories/{self.repository}/refs/{ref}/objects"
        params = {'path': lakefs_path}
        
        try:
            response = self.session.get(url, params=params, stream=True)
            
            if response.status_code == 200:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                with open(local_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"Downloaded: {lakefs_path} -> {local_path}")
                return True
            else:
                print(f"Failed to download {lakefs_path}: {response.status_code} - {response.text}")
                return False
        except Exception as e:
            print(f"Error downloading file: {e}")
            return False
    
    def list_objects(self, branch: str = 'main', prefix: str = '') -> list:
        """
        List objects in repository.
        
        Args:
            branch: Branch name
            prefix: Path prefix filter
            
        Returns:
            List of object paths
        """
        url = f"{self.host}/api/v1/repositories/{self.repository}/refs/{branch}/objects/ls"
        params = {'prefix': prefix}
        
        try:
            response = self.session.get(url, params=params)
            
            if response.status_code == 200:
                results = response.json().get('results', [])
                return [obj['path'] for obj in results]
            else:
                print(f"Failed to list objects: {response.status_code}")
                return []
        except Exception as e:
            print(f"Error listing objects: {e}")
            return []

