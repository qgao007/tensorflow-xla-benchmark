#!/bin/bash
# Reproduce Intel TensorFlow XLA BERT Large benchmark
# Based on Jenkins run: Intel-TensorFlow-Nightly-Run-DNNL-NF-TP-XLA/781

set -e

# Configuration
MODEL_NAME="bert_large_hf"
DATASET_NAME="squad"
PRECISION="bfloat16"
MODE="inference"
BATCH_SIZE=1
NUM_CORES=4
NUM_INTER_THREADS=3
NUM_INTRA_THREADS=4
WARMUP_STEPS=100
STEPS=300
NUMA_CORES_PER_INSTANCE=4
MODEL_NAME_OR_PATH="bert-large-uncased-whole-word-masking"

# Directories
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="${WORKSPACE_DIR}/output/bert_large_hf_bfloat16_bs1_latency_$(date +%Y%m%d_%H%M%S)"
BENCHMARK_DIR="${WORKSPACE_DIR}/intel-models/benchmarks"
MODEL_DIR="${WORKSPACE_DIR}/intel-models/models/language_modeling/tensorflow/bert_large_hf"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Environment variables
export TF_ENABLE_ONEDNN_OPTS=1
export TF_THREAD_PINNING_MODE="none,3,400"
export KMP_AFFINITY="granularity=fine,verbose,compact,1,0"
export OMP_NUM_THREADS=${NUM_CORES}
export KMP_BLOCKTIME=1
export KMP_SETTINGS=1
export DISABLE_TCMALLOC=True
export TCMALLOC_LARGE_ALLOC_REPORT_THRESHOLD=2147483648

echo "=========================================="
echo "Intel TensorFlow XLA BERT Large Benchmark"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Model: ${MODEL_NAME} (${MODEL_NAME_OR_PATH})"
echo "  Dataset: ${DATASET_NAME}"
echo "  Precision: ${PRECISION}"
echo "  Batch Size: ${BATCH_SIZE}"
echo "  Cores per instance: ${NUM_CORES}"
echo "  Inter threads: ${NUM_INTER_THREADS}"
echo "  Intra threads: ${NUM_INTRA_THREADS}"
echo "  Warmup steps: ${WARMUP_STEPS}"
echo "  Benchmark steps: ${STEPS}"
echo "  Output directory: ${OUTPUT_DIR}"
echo ""

# Check if Intel Model Zoo is available
if [ ! -d "${BENCHMARK_DIR}" ]; then
    echo "Error: Intel Model Zoo not found at ${BENCHMARK_DIR}"
    echo "Please run the setup script first: .devcontainer/setup.sh"
    exit 1
fi

# Check if model directory exists
if [ ! -d "${MODEL_DIR}" ]; then
    echo "Error: Model directory not found at ${MODEL_DIR}"
    echo "Please ensure Intel Model Zoo is properly cloned"
    exit 1
fi

# Run the benchmark using Intel Model Zoo launch_benchmark.py
cd "${BENCHMARK_DIR}"

echo "Starting benchmark..."
echo ""

python launch_benchmark.py \
    --model-name="${MODEL_NAME}" \
    --dataset-name="${DATASET_NAME}" \
    --precision="${PRECISION}" \
    --mode="${MODE}" \
    --framework=tensorflow \
    --output-dir="${OUTPUT_DIR}" \
    --batch-size="${BATCH_SIZE}" \
    --numa-cores-per-instance="${NUMA_CORES_PER_INSTANCE}" \
    --warmup-steps="${WARMUP_STEPS}" \
    --num-inter-threads="${NUM_INTER_THREADS}" \
    --num-intra-threads="${NUM_INTRA_THREADS}" \
    --num-cores="${NUM_CORES}" \
    --steps="${STEPS}" \
    --benchmark-only \
    --verbose \
    --model-name-or-path="${MODEL_NAME_OR_PATH}" \
    --xla

echo ""
echo "=========================================="
echo "Benchmark Complete!"
echo "=========================================="
echo ""
echo "Results location: ${OUTPUT_DIR}"
echo ""
echo "Log files:"
ls -lh "${OUTPUT_DIR}"/*.log 2>/dev/null || echo "No log files found"
echo ""
echo "To view combined results:"
echo "  cat ${OUTPUT_DIR}/bert_large_hf_bfloat16_inference_bs1_cores4_all_instances.log"
echo ""
