#!/bin/bash
# Generate trajectory datasets for different horizons
# Run from project root: ./src/navigation/imitation/forest/experiments/horizon_experiment/generate_datasets.sh

set -e

# Activate environment
source activate.sh

echo "========================================"
echo "Generating Horizon Experiment Datasets"
echo "========================================"

# Source demonstration file (velocity-based with actions)
SOURCE_DATA="data/navigation/demonstrations/forest/a_star/expert_10k_inf1.5m_walls.hdf5"

# Output directory (trajectory datasets go under forest_trajectory)
OUTPUT_DIR="data/navigation/demonstrations/forest/forest_trajectory/a_star"

# Check if source exists
if [ ! -f "$SOURCE_DATA" ]; then
    echo "ERROR: Source demonstration file not found: $SOURCE_DATA"
    echo "Please ensure the base demonstration file exists."
    exit 1
fi

echo "Source file: $SOURCE_DATA"
echo ""

# Generate H=5 dataset
echo "========================================"
echo "Generating H=5 dataset (2.5s lookahead)"
echo "========================================"
python src/navigation/imitation/forest/convert_to_trajectory_dataset_from_positions.py \
    "$SOURCE_DATA" \
    "${OUTPUT_DIR}/expert_10k_inf1.5m_walls_traj_h5.hdf5" \
    --horizon 5 \
    --dt 0.5

echo ""

# Generate H=15 dataset
echo "========================================"
echo "Generating H=15 dataset (7.5s lookahead)"
echo "========================================"
python src/navigation/imitation/forest/convert_to_trajectory_dataset_from_positions.py \
    "$SOURCE_DATA" \
    "${OUTPUT_DIR}/expert_10k_inf1.5m_walls_traj_h15.hdf5" \
    --horizon 15 \
    --dt 0.5

# Also generate H=10 dataset for consistency
echo ""
echo "========================================"
echo "Generating H=10 dataset (5.0s lookahead)"
echo "========================================"
python src/navigation/imitation/forest/convert_to_trajectory_dataset_from_positions.py \
    "$SOURCE_DATA" \
    "${OUTPUT_DIR}/expert_10k_inf1.5m_walls_traj_h10.hdf5" \
    --horizon 10 \
    --dt 0.5

echo ""
echo "========================================"
echo "Dataset generation complete!"
echo "========================================"
echo ""
echo "Generated datasets:"
echo "  - H=5:  ${OUTPUT_DIR}/expert_10k_inf1.5m_walls_traj_h5.hdf5"
echo "  - H=10: ${OUTPUT_DIR}/expert_10k_inf1.5m_walls_traj_h10.hdf5"
echo "  - H=15: ${OUTPUT_DIR}/expert_10k_inf1.5m_walls_traj_h15.hdf5"
