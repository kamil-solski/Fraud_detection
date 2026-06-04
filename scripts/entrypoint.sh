#!/bin/bash

set -e

# Default mode is preprocess
MODE="preprocess"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        preprocess|preprocessor)
            MODE="preprocess"
            shift
            ;;
        train|training)
            MODE="train"
            shift
            ;;
        inference|infer)
            MODE="inference"
            shift
            ;;
        monitoring|monitor)
            MODE="monitoring"
            shift
            ;;
        create-dataset|dataset)
            MODE="create-dataset"
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [mode] [options]"
            echo ""
            echo "Modes:"
            echo "  preprocess           - Run feature engineering pipeline (default)"
            echo "  create-dataset       - Create versioned LakeFS dataset"
            echo "  monitoring           - Run feature monitoring and drift detection"
            echo "  train                - Run model training"
            echo "  inference            - Run fraud detection inference"
            echo ""
            echo "Preprocess Options:"
            echo "  --fit [true|false]   - Fit target encodings (default: true)"
            echo "  --offline [true|false] - Save to offline store (default: true)"
            echo "  --online [true|false]  - Materialize to online store (default: false)"
            echo "  --help, -h           - Show this help message"
            echo ""
            echo "Training Options:"
            echo "  [args]               - Arguments passed to training script"
            echo "  --help, -h           - Show this help message"
            echo ""
            echo "Monitoring Options:"
            echo "  [args]               - Arguments passed to monitoring script"
            echo "  --help, -h           - Show this help message"
            echo ""
            echo "Inference Options:"
            echo "  [args]               - Arguments passed to inference script"
            echo "  --help, -h           - Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0                                      # Run feature pipeline (all data)"
            echo "  $0 preprocess --fit false --online true      # For inference, online store only"
            echo "  $0 monitoring                            # Run drift detection"
            echo "  $0 train                                 # Train models"
            echo "  $0 inference                             # Run inference"
            echo ""
            echo "Docker Compose Examples:"
            echo "  docker compose --profile ml-pipeline run --rm preprocess preprocess"
            echo "  docker compose --profile ml-pipeline run --rm preprocess monitoring"
            echo "  docker compose --profile ml-pipeline run --rm train"
            echo "  docker compose up -d inference"
            exit 0
            ;;
        *)
            # Pass remaining arguments to the Python script
            break
            ;;
    esac
done

# Run the appropriate command based on mode
case "$MODE" in
    preprocess)
        echo "Running feature engineering pipeline..."
        echo "  Arguments: $@"
        python -m src.data.run_feature_pipeline "$@"
        exit_code=$?
        exit $exit_code
        ;;
    monitoring)
        echo "Running feature monitoring and drift detection..."
        echo "  Arguments: $@"
        python -m src.data.run_monitoring "$@"
        exit_code=$?
        exit $exit_code
        ;;
    create-dataset)
        echo "Dataset commands (config: src/config.yaml → dataset_creation)..."
        echo "  Typical: create-dataset create | create-dataset list | create-dataset show-config"
        echo "  Arguments: $@"
        python -m src.data.dataset_creator "$@"
        exit_code=$?
        exit $exit_code
        ;;
    train)
        echo "Running model training..."
        echo "  Arguments: $@"
        python -m src.cli "$@"
        exit_code=$?
        exit $exit_code
        ;;
    inference)
        echo "Running fraud detection inference..."
        echo "  Arguments: $@"
        python inference_api/inference.py "$@"
        exit_code=$?
        exit $exit_code
        ;;
    *)
        echo "Error: Unknown mode '$MODE'"
        echo "Use '$0 --help' for usage information"
        exit 1
        ;;
esac
