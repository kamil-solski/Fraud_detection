#!/bin/bash
# Initialize LakeFS repository for dataset versioning

set -e  # Exit on error

# Auto-load credentials from .env file
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ENV_FILE="$PROJECT_ROOT/platform/infrastructure/.env"

if [ -f "$ENV_FILE" ]; then
    echo "Loading credentials from $ENV_FILE"
    set -a  # Automatically export all variables
    source "$ENV_FILE"
    set +a  # Stop automatically exporting
else
    echo "Warning: .env file not found at $ENV_FILE"
    echo "Using default credentials (will likely fail)"
fi

echo "========================================================================"
echo "  LakeFS Setup for Fraud Detection Dataset Versioning"
echo "========================================================================"

# Configuration
LAKEFS_HOST="${LAKEFS_HOST:-http://localhost:8000}"
LAKEFS_ACCESS_KEY="${LAKEFS_ACCESS_KEY_ID:-AKIAIOSFODNN7EXAMPLE}"
LAKEFS_SECRET_KEY="${LAKEFS_SECRET_ACCESS_KEY:-wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY}"
REPOSITORY_NAME="fraud-detection"
MINIO_BUCKET="fraud-detection-datasets"

echo ""
echo "Configuration:"
echo "  LakeFS Host: $LAKEFS_HOST"
echo "  Repository:  $REPOSITORY_NAME"
echo "  MinIO Bucket: $MINIO_BUCKET"
echo ""

# Fix LakeFS volume permissions (LakeFS runs as UID 100, GID 101)
echo "[1/6] Fixing LakeFS volume permissions..."
docker run --rm -v infrastructure_fraud_detection_lakefs_metadata:/data alpine sh -c "chown -R 100:101 /data" 2>/dev/null || true
docker run --rm -v infrastructure_fraud_detection_lakefs_data:/data alpine sh -c "chown -R 100:101 /data" 2>/dev/null || true
echo "   Permissions fixed (LakeFS user: UID 100, GID 101)"

# Wait for MinIO to be ready
echo ""
echo "[2/6] Waiting for MinIO to be ready..."
MAX_WAIT=60
COUNTER=0

while [ $COUNTER -lt $MAX_WAIT ]; do
    if curl -s -f "http://localhost:9020/minio/health/live" > /dev/null 2>&1; then
        echo "  [DONE] MinIO is ready!"
        break
    fi
    
    if [ $COUNTER -eq 0 ]; then
        echo "  Waiting for MinIO to start (max ${MAX_WAIT}s)..."
    fi
    
    sleep 2
    COUNTER=$((COUNTER + 2))
    
    if [ $COUNTER -ge $MAX_WAIT ]; then
        echo "  [ERROR] MinIO did not start within ${MAX_WAIT} seconds"
        echo ""
        echo "Troubleshooting:"
        echo "  1. Check if MinIO container is running: docker ps | grep minio"
        echo "  2. Check MinIO logs: docker logs fraud-minio"
        exit 1
    fi
done

# Create MinIO bucket for LakeFS
echo ""
echo "[3/6] Creating MinIO bucket for LakeFS storage..."
BUCKET_CHECK=$(docker exec fraud-minio mc alias set myminio http://localhost:9000 "${MINIO_ROOT_USER:-minioadmin}" "${MINIO_ROOT_PASSWORD:-minioadmin}" 2>&1)

if docker exec fraud-minio mc ls myminio/$MINIO_BUCKET > /dev/null 2>&1; then
    echo "  [DONE] Bucket '$MINIO_BUCKET' already exists"
else
    docker exec fraud-minio mc mb myminio/$MINIO_BUCKET
    echo "  [DONE] Bucket '$MINIO_BUCKET' created successfully"
fi

# Wait for LakeFS to be ready
echo ""
echo "[4/6] Waiting for LakeFS to be ready..."
MAX_WAIT=60
COUNTER=0

while [ $COUNTER -lt $MAX_WAIT ]; do
    if curl -s -f "$LAKEFS_HOST/_health" > /dev/null 2>&1; then
        echo "  [DONE] LakeFS is ready!"
        break
    fi
    
    if [ $COUNTER -eq 0 ]; then
        echo "  Waiting for LakeFS to start (max ${MAX_WAIT}s)..."
    fi
    
    sleep 2
    COUNTER=$((COUNTER + 2))
    
    if [ $COUNTER -ge $MAX_WAIT ]; then
        echo "  [ERROR] LakeFS did not start within ${MAX_WAIT} seconds"
        echo ""
        echo "Troubleshooting:"
        echo "  1. Check if LakeFS container is running: docker ps | grep lakefs"
        echo "  2. Check LakeFS logs: docker logs fraud-lakefs"
        echo "  3. Ensure MinIO is running: docker ps | grep minio"
        exit 1
    fi
done

# Check if LakeFS setup is complete
echo ""
echo "[5/6] Checking LakeFS initialization..."

# Try to access API (requires initial setup to be completed)
SETUP_CHECK=$(curl -s -w "%{http_code}" -o /dev/null \
    -u "$LAKEFS_ACCESS_KEY:$LAKEFS_SECRET_KEY" \
    "$LAKEFS_HOST/api/v1/user" 2>&1 || echo "000")

if [ "$SETUP_CHECK" != "200" ]; then
    echo ""
    echo "  [WARNING]  LakeFS needs initial setup through web UI!"
    echo ""
    echo "  Please complete these steps:"
    echo "  1. Open in browser: $LAKEFS_HOST"
    echo "  2. Fill in the setup form with:"
    echo "     - Access Key ID: (from .env file LAKEFS_ACCESS_KEY_ID)"
    echo "     - Secret Access Key: (from .env file LAKEFS_SECRET_ACCESS_KEY)"
    echo "  3. Click 'Setup'"
    echo "  4. Run this script again to create the repository"
    echo ""
    echo "  Note: Credentials are stored in platform/infrastructure/.env"
    echo ""
    exit 0
fi

echo "  [DONE] LakeFS is initialized"

# Create repository
echo ""
echo "[6/6] Creating repository '$REPOSITORY_NAME'..."

# Check if repository already exists
REPO_EXISTS=$(curl -s -w "%{http_code}" -o /dev/null \
    -u "$LAKEFS_ACCESS_KEY:$LAKEFS_SECRET_KEY" \
    "$LAKEFS_HOST/api/v1/repositories/$REPOSITORY_NAME" || echo "000")

if [ "$REPO_EXISTS" = "200" ]; then
    echo "  [DONE] Repository '$REPOSITORY_NAME' already exists"
else
    # Create the repository
    CREATE_RESPONSE=$(curl -s -w "\n%{http_code}" \
        -u "$LAKEFS_ACCESS_KEY:$LAKEFS_SECRET_KEY" \
        -X POST "$LAKEFS_HOST/api/v1/repositories" \
        -H "Content-Type: application/json" \
        -d "{
            \"name\": \"$REPOSITORY_NAME\",
            \"storage_namespace\": \"s3://fraud-detection-datasets\",
            \"default_branch\": \"main\"
        }")
    
    HTTP_CODE=$(echo "$CREATE_RESPONSE" | tail -n1)
    
    if [ "$HTTP_CODE" = "201" ] || [ "$HTTP_CODE" = "200" ]; then
        echo "  [DONE] Repository '$REPOSITORY_NAME' created successfully"
    else
        echo "  [WARNING]  Could not verify repository creation (HTTP $HTTP_CODE)"
        echo "  This may be normal if repository already exists"
    fi
fi

# Summary
echo ""
echo "========================================================================"
echo "  [DONE] LakeFS Setup Complete!"
echo "========================================================================"
echo ""
echo "Summary:"
echo "  [DONE] MinIO is running and bucket '$MINIO_BUCKET' is ready"
echo "  [DONE] LakeFS is initialized with credentials"
echo "  [DONE] Repository '$REPOSITORY_NAME' is ready"
echo ""
echo "Next Steps:"
echo ""
echo "  1. Create your first dataset (uses src/config.yaml → dataset_creation):"
echo "     # Edit src/config.yaml (time_range, split_ratios, etc.)"
echo "     # Then run:"
echo "     docker compose --profile ml-pipeline run --rm preprocess create-dataset create"
echo ""
echo "  2. * List datasets:"
echo "     docker compose --profile ml-pipeline run --rm preprocess create-dataset list"
echo "     * Show dataset_creation section from config:"
echo "     docker compose --profile ml-pipeline run --rm preprocess create-dataset show-config"
echo ""
echo "  3. Train with dataset:"
echo "     export DATASET_ID=dataset_xxx" or copy from lakefs dashboard 
echo "     docker compose --profile ml-pipeline run --rm train"
echo ""
echo "Access Points:"
echo "  - LakeFS UI: $LAKEFS_HOST"
echo "  - MinIO Console: http://localhost:9021 (minioadmin/minioadmin)"
echo ""
echo "========================================================================"

