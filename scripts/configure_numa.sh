#!/bin/bash
# Configure NUMA settings for optimal TensorFlow performance
# Based on Intel Xeon Platinum 8480+ with 2 sockets, 56 cores/socket

echo "=========================================="
echo "NUMA Configuration Tool"
echo "=========================================="
echo ""

# Get NUMA information
NUM_NODES=$(numactl --hardware | grep "available:" | awk '{print $2}')
echo "NUMA Nodes available: ${NUM_NODES}"
echo ""

# Display current NUMA configuration
echo "Current NUMA topology:"
echo "----------------------"
numactl --hardware
echo ""

# Display CPU to NUMA mapping
echo "CPU to NUMA Node mapping:"
echo "-------------------------"
lscpu | grep "NUMA node"
echo ""

# Show memory per NUMA node
echo "Memory per NUMA node:"
echo "---------------------"
numactl --hardware | grep "size:"
echo ""

# Check current policy
echo "Current NUMA policy:"
echo "--------------------"
numactl --show
echo ""

# Function to run command on specific NUMA node
run_on_numa_node() {
    local node=$1
    local cores=$2
    local command=$3

    echo "Running on NUMA node ${node} with cores ${cores}:"
    echo "Command: ${command}"
    echo ""

    numactl --cpunodebind=${node} --membind=${node} ${command}
}

# Function to display CPU affinity settings for multi-instance
show_multi_instance_layout() {
    echo "Multi-instance CPU layout for 4 cores per instance:"
    echo "----------------------------------------------------"
    echo ""

    local total_cores=$(nproc)
    local cores_per_instance=4
    local num_instances=$((total_cores / cores_per_instance))

    echo "Total logical CPUs: ${total_cores}"
    echo "Cores per instance: ${cores_per_instance}"
    echo "Number of instances: ${num_instances}"
    echo ""

    echo "Instance layout (core assignments):"
    for ((i=0; i<num_instances; i++)); do
        local start_core=$((i * cores_per_instance))
        local end_core=$((start_core + cores_per_instance - 1))
        local numa_node=$((i * cores_per_instance / (total_cores / NUM_NODES)))

        echo "  Instance ${i}: cores ${start_core}-${end_core} (NUMA node ${numa_node})"
    done
    echo ""
}

# Function to test NUMA memory bandwidth
test_numa_bandwidth() {
    echo "Testing NUMA memory bandwidth..."
    echo "--------------------------------"

    if command -v mbw &> /dev/null; then
        for ((node=0; node<NUM_NODES; node++)); do
            echo "Testing NUMA node ${node}:"
            numactl --cpunodebind=${node} --membind=${node} mbw 1024
            echo ""
        done
    else
        echo "mbw tool not installed. Install with: apt-get install mbw"
        echo "Skipping bandwidth test."
    fi
    echo ""
}

# Function to set CPU governor to performance mode
set_performance_mode() {
    echo "Setting CPU governor to performance mode..."
    echo "-------------------------------------------"

    local success=0
    for cpu in /sys/devices/system/cpu/cpu[0-9]*; do
        if [ -f "$cpu/cpufreq/scaling_governor" ]; then
            echo performance | sudo tee $cpu/cpufreq/scaling_governor > /dev/null 2>&1 && success=1 || true
        fi
    done

    if [ $success -eq 1 ]; then
        echo "CPU governor set to performance mode"
    else
        echo "Could not set CPU governor (may require host-level privileges)"
    fi
    echo ""
}

# Function to disable CPU frequency scaling
disable_turbo() {
    echo "CPU Turbo Boost status:"
    echo "-----------------------"

    if [ -f /sys/devices/system/cpu/intel_pstate/no_turbo ]; then
        echo "Current turbo status: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
        echo "  0 = turbo enabled"
        echo "  1 = turbo disabled"
    else
        echo "Intel P-State driver not available (may be in container)"
    fi
    echo ""
}

# Function to show recommended settings
show_recommendations() {
    echo "Recommended NUMA settings for TensorFlow XLA:"
    echo "----------------------------------------------"
    echo ""
    echo "Environment Variables:"
    echo "  export OMP_NUM_THREADS=4"
    echo "  export KMP_AFFINITY='granularity=fine,verbose,compact,1,0'"
    echo "  export KMP_BLOCKTIME=1"
    echo "  export KMP_SETTINGS=1"
    echo "  export TF_NUM_INTEROP_THREADS=3"
    echo "  export TF_NUM_INTRAOP_THREADS=4"
    echo "  export TF_ENABLE_ONEDNN_OPTS=1"
    echo ""
    echo "For single instance on NUMA node 0:"
    echo "  numactl --cpunodebind=0 --membind=0 python your_script.py"
    echo ""
    echo "For multi-instance (example with 4 cores each):"
    echo "  OMP_NUM_THREADS=4 numactl --localalloc --physcpubind=0,1,2,3 python script.py &"
    echo "  OMP_NUM_THREADS=4 numactl --localalloc --physcpubind=4,5,6,7 python script.py &"
    echo ""
}

# Main menu
if [ $# -eq 0 ]; then
    show_multi_instance_layout
    show_recommendations
    set_performance_mode
    disable_turbo
else
    case "$1" in
        --show)
            show_multi_instance_layout
            ;;
        --test)
            test_numa_bandwidth
            ;;
        --perf)
            set_performance_mode
            ;;
        --recommendations)
            show_recommendations
            ;;
        *)
            echo "Usage: $0 [--show|--test|--perf|--recommendations]"
            echo ""
            echo "Options:"
            echo "  (no args)           Show all information"
            echo "  --show              Show multi-instance CPU layout"
            echo "  --test              Test NUMA memory bandwidth"
            echo "  --perf              Set CPU to performance mode"
            echo "  --recommendations   Show recommended settings"
            exit 1
            ;;
    esac
fi

echo "=========================================="
echo "NUMA configuration complete"
echo "=========================================="
