# Fraud Detection — project-level convenience targets
#
# All docker compose commands run against platform/infrastructure/docker-compose.yml
# so you never need to cd there manually.
#
# Usage:
#   make setup      — full first-time setup (build images, start services, init Feast)
#   make lakefs     — initialize LakeFS repo (run AFTER completing the browser setup)
#   make clean      — stop services and prune containers/networks
#   make help       — list all targets

INFRA_DIR   := platform/infrastructure
COMPOSE     := docker compose -f $(INFRA_DIR)/docker-compose.yml
ML_PIPELINE := $(COMPOSE) --profile ml-pipeline

# Export PROJECT_ROOT so dag_loader.py picks it up without manual configuration.
export PROJECT_ROOT := $(CURDIR)

# ─── Formatting helpers ────────────────────────────────────────────────────────
BOLD  := \033[1m
GREEN := \033[0;32m
YELLOW:= \033[1;33m
RED   := \033[0;31m
RESET := \033[0m

.DEFAULT_GOAL := help

.PHONY: help setup lakefs clean \
        dirs feast-perms build \
        up down logs ps \
        feast-apply \
        preprocess preprocess-incremental dataset train monitoring

# ─── Help ─────────────────────────────────────────────────────────────────────

help: ## Show this help
	@echo ""
	@echo "$(BOLD)Fraud Detection — available targets$(RESET)"
	@echo ""
	@echo "$(YELLOW)Setup$(RESET)"
	@grep -E '^(setup|lakefs|clean|dirs|feast-perms|build):.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-26s$(RESET) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(YELLOW)Services$(RESET)"
	@grep -E '^(up|down|logs|ps|feast-apply):.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-26s$(RESET) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(YELLOW)ML Pipeline$(RESET)"
	@grep -E '^(preprocess|preprocess-incremental|dataset|train|monitoring):.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-26s$(RESET) %s\n", $$1, $$2}'
	@echo ""

# ─── First-time setup ─────────────────────────────────────────────────────────

setup: dirs feast-perms build up wait feast-apply ## Full first-time setup: build images → start services → init Feast
	@echo ""
	@echo "$(GREEN)$(BOLD)Setup complete!$(RESET)"
	@echo ""
	@echo "$(YELLOW)Next steps:$(RESET)"
	@echo "  1. Complete LakeFS web setup at http://localhost:8000, then run:"
	@echo "       make lakefs"
	@echo "  2. Load raw data: open http://localhost:8888 and run notebooks/create_data.ipynb"
	@echo "  3. Run the feature pipeline:  make preprocess"
	@echo "  4. Create a versioned dataset: make dataset"
	@echo "  5. Train models:              make train"
	@echo ""
	@echo "$(YELLOW)Service URLs:$(RESET)"
	@echo "  Jupyter Lab  http://localhost:8888"
	@echo "  MLflow UI    http://localhost:5000"
	@echo "  Airflow      http://localhost:8080  (admin / admin)"
	@echo "  Feast        http://localhost:6566"
	@echo "  LakeFS       http://localhost:8000"
	@echo "  MinIO        http://localhost:9021  (minioadmin / minioadmin)"

lakefs: ## Initialize LakeFS repo + MinIO bucket (run after completing browser setup at :8000)
	@# Resolve credentials from .env, falling back to defaults
	@ENV_FILE=$(INFRA_DIR)/.env; \
	LAKEFS_HOST=$${LAKEFS_HOST:-http://localhost:8000}; \
	LAKEFS_ACCESS_KEY=$${LAKEFS_ACCESS_KEY_ID:-AKIAIOSFODNN7EXAMPLE}; \
	LAKEFS_SECRET_KEY=$${LAKEFS_SECRET_ACCESS_KEY:-wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY}; \
	MINIO_USER=$${MINIO_ROOT_USER:-minioadmin}; \
	MINIO_PASS=$${MINIO_ROOT_PASSWORD:-minioadmin}; \
	REPO=fraud-detection; \
	BUCKET=fraud-detection-datasets; \
	if [ -f "$$ENV_FILE" ]; then \
		set -a && . "$$ENV_FILE" && set +a; \
		LAKEFS_ACCESS_KEY=$${LAKEFS_ACCESS_KEY_ID:-$$LAKEFS_ACCESS_KEY}; \
		LAKEFS_SECRET_KEY=$${LAKEFS_SECRET_ACCESS_KEY:-$$LAKEFS_SECRET_KEY}; \
		MINIO_USER=$${MINIO_ROOT_USER:-$$MINIO_USER}; \
		MINIO_PASS=$${MINIO_ROOT_PASSWORD:-$$MINIO_PASS}; \
	fi; \
	echo "$(YELLOW)[1/4] Fixing LakeFS volume permissions...$(RESET)"; \
	docker run --rm -v infrastructure_fraud_detection_lakefs_metadata:/data alpine sh -c "chown -R 100:101 /data" 2>/dev/null || true; \
	docker run --rm -v infrastructure_fraud_detection_lakefs_data:/data alpine sh -c "chown -R 100:101 /data" 2>/dev/null || true; \
	echo "$(YELLOW)[2/4] Waiting for MinIO...$(RESET)"; \
	for i in $$(seq 1 30); do \
		curl -sf http://localhost:9020/minio/health/live >/dev/null && break; \
		sleep 2; \
	done; \
	echo "$(YELLOW)[3/4] Creating MinIO bucket '$$BUCKET'...$(RESET)"; \
	docker exec fraud-minio mc alias set myminio http://localhost:9000 "$$MINIO_USER" "$$MINIO_PASS" >/dev/null 2>&1; \
	docker exec fraud-minio mc ls myminio/$$BUCKET >/dev/null 2>&1 \
		&& echo "  Bucket '$$BUCKET' already exists" \
		|| (docker exec fraud-minio mc mb myminio/$$BUCKET && echo "  Bucket '$$BUCKET' created"); \
	echo "$(YELLOW)[4/4] Waiting for LakeFS...$(RESET)"; \
	for i in $$(seq 1 30); do \
		curl -sf "$$LAKEFS_HOST/_health" >/dev/null && break; \
		sleep 2; \
	done; \
	STATUS=$$(curl -s -o /dev/null -w "%{http_code}" -u "$$LAKEFS_ACCESS_KEY:$$LAKEFS_SECRET_KEY" "$$LAKEFS_HOST/api/v1/user" 2>/dev/null || echo "000"); \
	if [ "$$STATUS" != "200" ]; then \
		echo "$(RED)LakeFS web setup not complete. Visit $$LAKEFS_HOST, finish the form, then re-run make lakefs$(RESET)"; \
		exit 0; \
	fi; \
	REPO_STATUS=$$(curl -s -o /dev/null -w "%{http_code}" -u "$$LAKEFS_ACCESS_KEY:$$LAKEFS_SECRET_KEY" "$$LAKEFS_HOST/api/v1/repositories/$$REPO"); \
	if [ "$$REPO_STATUS" = "200" ]; then \
		echo "  Repository '$$REPO' already exists"; \
	else \
		curl -sf -u "$$LAKEFS_ACCESS_KEY:$$LAKEFS_SECRET_KEY" \
			-X POST "$$LAKEFS_HOST/api/v1/repositories" \
			-H "Content-Type: application/json" \
			-d "{\"name\":\"$$REPO\",\"storage_namespace\":\"s3://$$BUCKET\",\"default_branch\":\"main\"}" >/dev/null; \
		echo "  Repository '$$REPO' created"; \
	fi; \
	echo "$(GREEN)LakeFS setup complete!$(RESET)"; \
	echo ""; \
	echo "Next: create your first dataset"; \
	echo "  make dataset"

clean: ## Stop all services, remove stopped containers and orphaned networks
	@echo "$(YELLOW)Stopping services...$(RESET)"
	@$(COMPOSE) down
	@echo "$(YELLOW)Pruning containers...$(RESET)"
	@docker container prune -f
	@echo "$(YELLOW)Pruning networks...$(RESET)"
	@docker network prune -f
	@echo "$(GREEN)Clean complete. Run 'make up' to restart.$(RESET)"

# ─── Setup helpers (called by 'setup') ────────────────────────────────────────

dirs: ## Create required project directories
	@echo "$(YELLOW)Creating directories...$(RESET)"
	@mkdir -p \
		feast_repo/data/offline_store \
		feast_repo/data/feature_repo_data \
		feast_repo/data/reference_profiles \
		airflow/dags airflow/config \
		platform/infrastructure platform/docker \
		scripts notebooks src inference_api \
		experiments/mlruns
	@echo "$(GREEN)Directories ready$(RESET)"

feast-perms: ## Fix Feast data directory permissions (Feast server runs as UID 1001)
	@echo "$(YELLOW)Fixing Feast directory permissions...$(RESET)"
	@for d in feast_repo/data/feature_repo_data feast_repo/data/offline_store feast_repo/data/reference_profiles; do \
		docker run --rm -v "$(CURDIR)/$$d:/data" alpine sh -c "chown -R 1001:1001 /data 2>/dev/null || chmod -R 777 /data" || true; \
		echo "  $$d"; \
	done
	@echo "$(GREEN)Permissions fixed$(RESET)"

build: ## Build all custom Docker images
	@echo "$(YELLOW)Building Docker images...$(RESET)"
	@cd $(INFRA_DIR) && docker compose build base preprocess training inference mlflow jupyter
	@echo "$(GREEN)All images built$(RESET)"

# ─── Service management ───────────────────────────────────────────────────────

up: ## Start all services in the background
	@$(COMPOSE) up -d

down: ## Stop all services
	@$(COMPOSE) down

logs: ## Tail logs from all running services (Ctrl-C to stop)
	@$(COMPOSE) logs -f

ps: ## Show status of all services
	@$(COMPOSE) ps

feast-apply: ## Register feature views with Feast (run after services are up)
	@echo "$(YELLOW)Running feast apply...$(RESET)"
	@docker exec fraud-feast-server bash -c "cd /feast_repo && feast apply" \
		|| (echo "$(YELLOW)Permission error — retrying after chmod...$(RESET)" \
			&& docker run --rm -v "$(CURDIR)/feast_repo/data/feature_repo_data:/data" alpine chmod -R 777 /data \
			&& docker exec fraud-feast-server bash -c "cd /feast_repo && feast apply")
	@echo "$(GREEN)Feast registry updated$(RESET)"

# Internal: wait for core services to become healthy before feast-apply
wait:
	@echo "$(YELLOW)Waiting for services...$(RESET)"
	@echo -n "  Postgres  "; \
	for i in $$(seq 1 30); do \
		docker exec fraud-postgres pg_isready -U frauduser -d frauddb >/dev/null 2>&1 && echo "$(GREEN)ready$(RESET)" && break; \
		sleep 2; \
		[ $$i -eq 30 ] && echo "$(RED)timeout$(RESET)" && exit 1; \
	done
	@echo -n "  Redis     "; \
	for i in $$(seq 1 30); do \
		docker exec fraud-redis redis-cli ping >/dev/null 2>&1 && echo "$(GREEN)ready$(RESET)" && break; \
		sleep 2; \
		[ $$i -eq 30 ] && echo "$(RED)timeout$(RESET)" && exit 1; \
	done
	@echo -n "  MinIO     "; \
	for i in $$(seq 1 30); do \
		curl -sf http://localhost:9020/minio/health/live >/dev/null && echo "$(GREEN)ready$(RESET)" && break; \
		sleep 2; \
		[ $$i -eq 30 ] && echo "$(YELLOW)not ready (LakeFS setup still needed)$(RESET)"; \
	done

# ─── ML pipeline ──────────────────────────────────────────────────────────────

preprocess: ## Run full feature engineering pipeline (extract all → transform → load offline store)
	@$(ML_PIPELINE) run --rm preprocess preprocess

preprocess-incremental: ## Run incremental feature pipeline (only new rows since last run)
	@$(ML_PIPELINE) run --rm preprocess preprocess --incremental true

dataset: ## Create a versioned LakeFS dataset from the current offline store (uses src/config.yaml)
	@$(ML_PIPELINE) run --rm preprocess create-dataset create

train: ## Train models and register the best one to MLflow (uses src/config.yaml)
	@$(ML_PIPELINE) run --rm training

monitoring: ## Run drift monitoring against the current online data
	@$(ML_PIPELINE) run --rm preprocess monitoring
