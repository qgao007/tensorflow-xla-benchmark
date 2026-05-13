#!/bin/bash
# Utility to pin processes to specific CPU cores
# Useful for running multiple benchmark instances with controlled CPU affinity

usage() {
    echo "Usage: $0 <start_core> <num_cores> <command>"
    echo ""
    echo "Pin a process to specific CPU cores using numactl"
    echo ""
    echo "Arguments:"
    echo "  start_core    Starting CPU core number (0-based)"
    echo "  num_cores     Number of cores to use"
    echo "  command       Command to execute (quote if contains spaces)"
    echo ""
    echo "Examples:"
    echo "  $0 0 4 'python benchmark.py'              # Run on cores 0-3"
    echo "  $0 8 4 'python benchmark.py'              # Run on cores 8-11"
    echo ""
    echo "Multi-instance example:"
    echo "  $0 0 4 'python bench.py' > log0.txt 2>&1 &"
    echo "  $0 4 4 'python bench.py' > log1.txt 2>&1 &"
    echo ""
    exit 1
}

if [ $# -lt 3 ]; then
    usage
fi

START_CORE=$1
NUM_CORES=$2
shift 2
COMMAND="$@"

# Calculate end core
END_CORE=$((START_CORE + NUM_CORES - 1))

# Build core list
CORE_LIST="${START_CORE}"
for ((i=START_CORE+1; i<=END_CORE; i++)); do
    CORE_LIST="${CORE_LIST},${i}"
done

# Determine NUMA node
TOTAL_CORES=$(nproc)
NUM_NUMA=$(numactl --hardware | grep "available:" | awk '{print $2}')
CORES_PER_NUMA=$((TOTAL_CORES / NUM_NUMA))
NUMA_NODE=$((START_CORE / CORES_PER_NUMA))

# Set environment variables
export OMP_NUM_THREADS=${NUM_CORES}
export KMP_AFFINITY="granularity=fine,verbose,compact,1,0"

echo "=========================================="
echo "CPU Core Pinning Configuration"
echo "=========================================="
echo "Start core:       ${START_CORE}"
echo "Number of cores:  ${NUM_CORES}"
echo "End core:         ${END_CORE}"
echo "Core list:        ${CORE_LIST}"
echo "NUMA node:        ${NUMA_NODE}"
echo "OMP_NUM_THREADS:  ${OMP_NUM_THREADS}"
echo "Command:          ${COMMAND}"
echo "=========================================="
echo ""

# Execute with numactl
exec numactl --localalloc --physcpubind=${CORE_LIST} ${COMMAND}
