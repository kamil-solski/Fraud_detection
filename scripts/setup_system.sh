#!/bin/bash
# Setup script for Fraud Detection ETL system
# This will:
# - create all directories
# - create .env file if it doesn't exist
# - start docker services (Postgres, Redis, Feast, Airflow, MLflow, Jupyter, MinIO, LakeFS)
# - initialize Feast feature store

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Do not run as root — feast_repo dirs would be owned by root, blocking the
# feast container (runs as UID 1001) from writing its registry and offline store.
if [ "$EUID" -eq 0 ]; then
    echo -e "${RED}Error: Do not run this script as root or with sudo.${NC}"
    echo -e "${YELLOW}The feast container runs as UID 1001 and cannot write to root-owned directories.${NC}"
    exit 1
fi

# Get project root (script is in scripts/, project root is parent)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Allow running from project root or from scripts/
if [ -f "pyproject.toml" ]; then
    PROJECT_ROOT="$(pwd)"
elif [ -f "$PROJECT_ROOT/pyproject.toml" ]; then
    cd "$PROJECT_ROOT"
else
    echo -e "${RED}Error: Must run from project root directory or scripts/${NC}"
    echo -e "${YELLOW}Expected to find pyproject.toml in current directory or parent${NC}"
    exit 1
fi

echo "=========================================="
echo "Fraud Detection ETL System Setup"
echo "=========================================="

echo -e "\n${YELLOW}Step 1: Checking and creating directories...${NC}"

# Array of required directories
DIRS=(
    "feast_repo"
    "feast_repo/data"
    "feast_repo/data/offline_store"
    "feast_repo/data/feature_repo_data"
    "feast_repo/data/reference_profiles"
    "airflow/dags"
    "airflow/config"
    "platform/infrastructure"
    "platform/docker"
    "scripts"
    "notebooks"
    "src"
    "inference_api"
)

# Check and create each directory
for dir in "${DIRS[@]}"; do
    if [ -d "$dir" ]; then
        echo -e "${GREEN}✓${NC} $dir (exists)"
    else
        mkdir -p "$dir"
        echo -e "${YELLOW}+${NC} $dir (created)"
    fi
done

echo -e "${GREEN}✓ All directories ready${NC}"

echo -e "\n${YELLOW}Step 2: Checking environment configuration...${NC}"
if [ -f "platform/infrastructure/.env" ]; then
    echo -e "${GREEN}✓ Custom .env file found - using your configuration${NC}"
else
    echo -e "${YELLOW} No .env file - using defaults from docker-compose.yml${NC}"
    echo -e "${YELLOW}  To customize: cp platform/infrastructure/.env.example platform/infrastructure/.env${NC}"
fi

echo -e "\n${YELLOW}Step 3: Building Docker images...${NC}"
cd platform/infrastructure

echo -e "${YELLOW} Building base image (fraud-detection-base)...${NC}"
docker compose build base
echo -e "${GREEN}  Base image built${NC}"

echo -e "${YELLOW} Building preprocess image...${NC}"
docker compose build preprocess
echo -e "${GREEN}  Preprocess image built${NC}"

echo -e "${YELLOW} Building training image...${NC}"
docker compose build training
echo -e "${GREEN}  Training image built${NC}"

echo -e "${YELLOW} Building inference image...${NC}"
docker compose build inference
echo -e "${GREEN}  Inference image built${NC}"

echo -e "${YELLOW} Building mlflow image...${NC}"
docker compose build mlflow
echo -e "${GREEN}  MLflow image built${NC}"

echo -e "${YELLOW} Building jupyter image...${NC}"
docker compose build jupyter
echo -e "${GREEN}  Jupyter image built${NC}"

cd "$PROJECT_ROOT"
echo -e "${GREEN}✓ All Docker images built successfully${NC}"

echo -e "\n${YELLOW}Step 4: Fixing feast_repo data directory permissions...${NC}"
# The feast container runs as UID 1001 (feastdev/feature-server image default).
# Use an alpine container to chown/chmod so this works regardless of who runs
# the script or what's currently in the directory — no sudo required.
FEAST_DATA_DIRS=(
    "feast_repo/data/feature_repo_data"
    "feast_repo/data/offline_store"
    "feast_repo/data/reference_profiles"
)
for dir in "${FEAST_DATA_DIRS[@]}"; do
    docker run --rm \
        -v "$PROJECT_ROOT/$dir:/data" \
        alpine sh -c "chown -R 1001:1001 /data 2>/dev/null || chmod -R 777 /data" || true
    echo -e "${GREEN}✓${NC} $dir (permissions fixed)"
done
echo -e "${GREEN}✓ Feast data directory permissions ready${NC}"

echo -e "\n${YELLOW}Step 5: Starting Docker services...${NC}"
cd platform/infrastructure
docker compose up -d
cd "$PROJECT_ROOT"
echo -e "${GREEN}✓ Docker services started${NC}"

echo -e "\n${YELLOW}Step 6: Waiting for services to be healthy...${NC}"
sleep 5

MAX_WAIT=60

# Wait for Postgres (with timeout)
echo "Waiting for Postgres..."
COUNTER=0
while [ $COUNTER -lt $MAX_WAIT ]; do
    if docker exec fraud-postgres pg_isready -U frauduser -d frauddb > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Postgres ready${NC}"
        break
    fi
    sleep 2
    COUNTER=$((COUNTER + 2))
done
if [ $COUNTER -ge $MAX_WAIT ]; then
    echo -e "${RED}✗ Postgres not ready after ${MAX_WAIT}s${NC}"
    echo "  Check logs: docker logs fraud-postgres"
    exit 1
fi

# Wait for Redis (with timeout)
echo "Waiting for Redis..."
COUNTER=0
while [ $COUNTER -lt $MAX_WAIT ]; do
    if docker exec fraud-redis redis-cli ping > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Redis ready${NC}"
        break
    fi
    sleep 2
    COUNTER=$((COUNTER + 2))
done
if [ $COUNTER -ge $MAX_WAIT ]; then
    echo -e "${RED}✗ Redis not ready after ${MAX_WAIT}s${NC}"
    echo "  Check logs: docker logs fraud-redis"
    exit 1
fi

# Wait for MinIO (with timeout)
echo "Waiting for MinIO..."
COUNTER=0
while [ $COUNTER -lt $MAX_WAIT ]; do
    if curl -s -f "http://localhost:9020/minio/health/live" > /dev/null 2>&1; then
        echo -e "${GREEN}✓ MinIO ready${NC}"
        break
    fi
    sleep 2
    COUNTER=$((COUNTER + 2))
done
if [ $COUNTER -ge $MAX_WAIT ]; then
    echo -e "${YELLOW}[WARNING] MinIO not ready after ${MAX_WAIT}s - will be configured by setup_lakefs.sh${NC}"
fi

# LakeFS requires manual web UI setup — skip health wait
echo -e "${YELLOW}[WARNING] LakeFS requires manual setup - run setup_lakefs.sh after this script${NC}"
echo -e "${YELLOW}  (LakeFS won't be healthy until you complete web UI setup at http://localhost:8000)${NC}"

echo -e "\n${YELLOW}Step 7: Initializing Feast feature store...${NC}"

# Wait for feast-server to be fully ready (with timeout)
echo "Waiting for Feast server..."
MAX_WAIT=90
COUNTER=0
while [ $COUNTER -lt $MAX_WAIT ]; do
    if docker exec fraud-feast-server bash -c "feast --version" > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Feast server ready${NC}"
        break
    fi
    echo "  Waiting... ($COUNTER/${MAX_WAIT}s)"
    sleep 3
    COUNTER=$((COUNTER + 3))
done

if [ $COUNTER -ge $MAX_WAIT ]; then
    echo -e "${YELLOW}✗ Feast server not ready after ${MAX_WAIT}s${NC}"
    echo -e "${YELLOW}  Run manually once the container is up:${NC}"
    echo -e "${YELLOW}    docker exec fraud-feast-server bash -c 'cd /feast_repo && feast apply'${NC}"
else
    echo -e "${YELLOW} Running 'feast apply' from container (canonical approach)...${NC}"
    if docker exec fraud-feast-server bash -c "cd /feast_repo && feast apply" 2>&1 | tee /tmp/feast_apply.log; then
        echo -e "${GREEN}✓ Feast registry initialized successfully${NC}"
    else
        if grep -q "Permission denied" /tmp/feast_apply.log 2>/dev/null; then
            echo -e "${YELLOW} Permission error detected - fixing and retrying...${NC}"
            docker run --rm \
                -v "$PROJECT_ROOT/feast_repo/data/feature_repo_data:/data" \
                alpine sh -c "chmod -R 777 /data" || true
            sleep 2
            if docker exec fraud-feast-server bash -c "cd /feast_repo && feast apply" > /dev/null 2>&1; then
                echo -e "${GREEN}✓ Feast registry initialized successfully (after permission fix)${NC}"
            else
                echo -e "${YELLOW} Feast apply still failed - check feature definition files${NC}"
                echo -e "${YELLOW}  Run manually: docker exec fraud-feast-server bash -c 'cd /feast_repo && feast apply'${NC}"
            fi
        else
            echo -e "${YELLOW} feast apply failed - this may be normal if feature views have errors${NC}"
            echo -e "${YELLOW}  Run manually: docker exec fraud-feast-server bash -c 'cd /feast_repo && feast apply'${NC}"
        fi
        rm -f /tmp/feast_apply.log 2>/dev/null || true
    fi
fi

echo -e "\n${GREEN}=========================================="
echo "Setup Complete!"
echo "==========================================${NC}"

echo -e "\n${RED}[IMPORTANT] NEXT STEP REQUIRED:${NC}"
echo ""
echo -e "${YELLOW}1. Setup LakeFS (REQUIRED before using the system):${NC}"
echo "   a) Open browser: http://localhost:8000"
echo "   b) Complete initial setup with credentials from platform/infrastructure/.env"
echo "   c) After web setup, run:"
echo "      ./scripts/setup_lakefs.sh"
echo ""
echo -e "${YELLOW}Other steps (after LakeFS setup):${NC}"
echo ""
echo "2. Load raw data to Postgres:"
echo "   Open Jupyter: http://localhost:8888"
echo "   Run: notebooks/create_data.ipynb (execute all cells)"
echo ""
echo "3. Web UIs (already running):"
echo "   - Jupyter Lab:  http://localhost:8888"
echo "   - MLflow UI:    http://localhost:5000"
echo "   - Airflow:      http://localhost:8080 (admin/admin)"
echo "   - Feast:        http://localhost:6566"
echo "   - LakeFS:       http://localhost:8000"
echo "   - MinIO:        http://localhost:9021 (minioadmin/minioadmin)"
echo ""
echo "4. Run first feature engineering:"
echo "   cd platform/infrastructure"
echo "   docker compose --profile ml-pipeline run --rm preprocess preprocess"
echo ""
echo "5. Create versioned dataset:"
echo "   cd platform/infrastructure"
echo "   docker compose --profile ml-pipeline run --rm preprocess create-dataset create"
echo ""
echo "6. Train models:"
echo "   cd platform/infrastructure"
echo "   docker compose --profile ml-pipeline run --rm training"
echo ""
echo "7. (Optional) Create drift monitoring baseline:"
echo "   docker compose --profile ml-pipeline run --rm preprocess python -m src.monitoring.create_baseline --n-samples 50000"
echo ""
echo "8. Enable Airflow DAGs in the UI (optional)"
echo ""
echo -e "${GREEN}For detailed instructions, see README.md${NC}"
echo ""
echo -e "${YELLOW}Common Docker commands:${NC}"
echo "   cd platform/infrastructure"
echo "   docker compose up -d    # Start services"
echo "   docker compose down     # Stop services"
echo "   docker compose logs -f  # View logs"
echo ""
echo -e "${YELLOW}Manual Feast operations (if needed):${NC}"
echo "   docker exec fraud-feast-server bash -c \"cd /feast_repo && feast apply\""
