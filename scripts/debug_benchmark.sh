#!/bin/bash
# Debug version of BERT benchmark with profiling and debugging tools
# Useful for investigating performance issues or crashes

set -e

# Configuration (same as run_bert_benchmark.sh but with debugging enabled)
MODEL_NAME="bert_large_hf"
DATASET_NAME="squad"
PRECISION="bfloat16"
MODE="inference"
BATCH_SIZE=1
NUM_CORES=4
NUM_INTER_THREADS=3
NUM_INTRA_THREADS=4
WARMUP_STEPS=10  # Reduced for faster debugging
STEPS=50         # Reduced for faster debugging
NUMA_CORES_PER_INSTANCE=4
MODEL_NAME_OR_PATH="bert-large-uncased-whole-word-masking"

# Debug options
DEBUG_MODE=${DEBUG_MODE:-"profile"}  # Options: gdb, profile, trace, memory
PROFILE_OUTPUT=${PROFILE_OUTPUT:-"profile_output"}

# Directories
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="${WORKSPACE_DIR}/output/debug_bert_$(date +%Y%m%d_%H%M%S)"
BENCHMARK_DIR="${WORKSPACE_DIR}/intel-models/benchmarks"
MODEL_DIR="${WORKSPACE_DIR}/intel-models/models/language_modeling/tensorflow/bert_large_hf"

mkdir -p "${OUTPUT_DIR}"

# Environment variables
export TF_ENABLE_ONEDNN_OPTS=1
export TF_THREAD_PINNING_MODE="none,3,400"
export KMP_AFFINITY="granularity=fine,verbose,compact,1,0"
export OMP_NUM_THREADS=${NUM_CORES}
export KMP_BLOCKTIME=1
export KMP_SETTINGS=1
export DISABLE_TCMALLOC=True

# Additional debug environment variables
export TF_CPP_MIN_LOG_LEVEL=0  # Show all TensorFlow logs
export TF_XLA_FLAGS="--tf_xla_enable_xla_devices --tf_xla_cpu_global_jit"
export XLA_FLAGS="--xla_dump_to=${OUTPUT_DIR}/xla_dumps --xla_dump_hlo_as_text"

echo "=========================================="
echo "Debug Mode: ${DEBUG_MODE}"
echo "=========================================="
echo ""

# Check if Intel Model Zoo is available
if [ ! -d "${BENCHMARK_DIR}" ]; then
    echo "Error: Intel Model Zoo not found at ${BENCHMARK_DIR}"
    exit 1
fi

cd "${BENCHMARK_DIR}"

# Prepare the benchmark command
BENCHMARK_CMD="python launch_benchmark.py \
    --model-name=${MODEL_NAME} \
    --dataset-name=${DATASET_NAME} \
    --precision=${PRECISION} \
    --mode=${MODE} \
    --framework=tensorflow \
    --output-dir=${OUTPUT_DIR} \
    --batch-size=${BATCH_SIZE} \
    --numa-cores-per-instance=${NUMA_CORES_PER_INSTANCE} \
    --warmup-steps=${WARMUP_STEPS} \
    --num-inter-threads=${NUM_INTER_THREADS} \
    --num-intra-threads=${NUM_INTRA_THREADS} \
    --num-cores=${NUM_CORES} \
    --steps=${STEPS} \
    --benchmark-only \
    --verbose \
    --model-name-or-path=${MODEL_NAME_OR_PATH} \
    --xla"

case ${DEBUG_MODE} in
    gdb)
        echo "Running with GDB debugger..."
        echo "Commands:"
        echo "  run     - start execution"
        echo "  bt      - backtrace on crash"
        echo "  c       - continue"
        echo "  quit    - exit"
        echo ""
        gdb --args ${BENCHMARK_CMD}
        ;;

    profile)
        echo "Running with profiling (py-spy)..."
        echo "Profile output: ${OUTPUT_DIR}/${PROFILE_OUTPUT}.svg"
        echo ""
        py-spy record -o "${OUTPUT_DIR}/${PROFILE_OUTPUT}.svg" -n -- ${BENCHMARK_CMD}
        echo ""
        echo "Profile saved to: ${OUTPUT_DIR}/${PROFILE_OUTPUT}.svg"
        echo "Open this file in a web browser to view the flame graph"
        ;;

    trace)
        echo "Running with strace (system call tracing)..."
        echo "Trace output: ${OUTPUT_DIR}/strace.log"
        echo ""
        strace -tt -T -o "${OUTPUT_DIR}/strace.log" ${BENCHMARK_CMD}
        echo ""
        echo "System call trace saved to: ${OUTPUT_DIR}/strace.log"
        ;;

    memory)
        echo "Running with memory profiler..."
        echo "Memory output: ${OUTPUT_DIR}/memory_profile.log"
        echo ""
        # Create a wrapper script for memory profiler
        cat > /tmp/memory_wrapper.py << 'WRAPPER_EOF'
import sys
from memory_profiler import profile
sys.path.insert(0, '.')
import launch_benchmark

if __name__ == '__main__':
    launch_benchmark.main()
WRAPPER_EOF

        python -m memory_profiler /tmp/memory_wrapper.py \
            --model-name=${MODEL_NAME} \
            --dataset-name=${DATASET_NAME} \
            --precision=${PRECISION} \
            --mode=${MODE} \
            --framework=tensorflow \
            --output-dir=${OUTPUT_DIR} \
            --batch-size=${BATCH_SIZE} \
            --numa-cores-per-instance=${NUMA_CORES_PER_INSTANCE} \
            --warmup-steps=${WARMUP_STEPS} \
            --num-inter-threads=${NUM_INTER_THREADS} \
            --num-intra-threads=${NUM_INTRA_THREADS} \
            --num-cores=${NUM_CORES} \
            --steps=${STEPS} \
            --benchmark-only \
            --verbose \
            --model-name-or-path=${MODEL_NAME_OR_PATH} \
            --xla 2>&1 | tee "${OUTPUT_DIR}/memory_profile.log"
        ;;

    perf)
        echo "Running with perf (Linux performance profiler)..."
        echo "Perf output: ${OUTPUT_DIR}/perf.data"
        echo ""
        perf record -g -o "${OUTPUT_DIR}/perf.data" ${BENCHMARK_CMD}
        echo ""
        echo "Perf data saved to: ${OUTPUT_DIR}/perf.data"
        echo "View with: perf report -i ${OUTPUT_DIR}/perf.data"
        ;;

    *)
        echo "Unknown debug mode: ${DEBUG_MODE}"
        echo "Available modes: gdb, profile, trace, memory, perf"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "Debug session complete"
echo "=========================================="
echo "Output directory: ${OUTPUT_DIR}"
echo ""
