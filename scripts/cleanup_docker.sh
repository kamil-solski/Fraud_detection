#!/bin/bash
# Cleanup script to reset Docker state
# Run this if you get network or container errors

set -e

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${YELLOW}========================================${NC}"
echo -e "${YELLOW}Docker Cleanup Script${NC}"
echo -e "${YELLOW}========================================${NC}"

cd platform/infrastructure

echo -e "\n${YELLOW}Step 1: Stopping all services...${NC}"
docker compose down
echo -e "${GREEN}✓ Services stopped${NC}"

echo -e "\n${YELLOW}Step 2: Removing stopped containers...${NC}"
docker container prune -f
echo -e "${GREEN}✓ Containers pruned${NC}"

echo -e "\n${YELLOW}Step 3: Removing orphaned networks...${NC}"
docker network prune -f
echo -e "${GREEN}✓ Networks pruned${NC}"

echo -e "\n${GREEN}========================================${NC}"
echo -e "${GREEN}Cleanup Complete!${NC}"
echo -e "${GREEN}========================================${NC}"

echo -e "\n${YELLOW}You can now run:${NC}"
echo "  docker compose up -d"
echo "  docker compose --profile ml-pipeline run --rm training"
echo ""

