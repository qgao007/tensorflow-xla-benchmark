#!/bin/bash
# Check system configuration for TensorFlow XLA benchmarking

echo "=========================================="
echo "System Information Check"
echo "=========================================="
echo ""

echo "OS Information:"
echo "---------------"
lsb_release -a 2>/dev/null || cat /etc/os-release
echo ""

echo "Kernel Information:"
echo "-------------------"
uname -a
echo ""

echo "CPU Information:"
echo "----------------"
lscpu | grep -E "Model name|Architecture|CPU\(s\)|Thread|Core|Socket|NUMA|Vendor ID|CPU family|Model:|Stepping|CPU max MHz|CPU min MHz|Flags"
echo ""

echo "CPU Model:"
cat /proc/cpuinfo | grep "model name" | head -1
echo ""

echo "Total Physical CPUs (Sockets):"
lscpu | grep "Socket(s):" | awk '{print $2}'
echo ""

echo "Cores per Socket:"
lscpu | grep "Core(s) per socket:" | awk '{print $4}'
echo ""

echo "Total Logical CPUs:"
nproc
echo ""

echo "NUMA Nodes:"
numactl --hardware | grep available
echo ""

echo "Memory Information:"
echo "-------------------"
free -h
echo ""
echo "Total Memory:"
grep MemTotal /proc/meminfo
echo ""

echo "AVX Instructions Supported:"
echo "---------------------------"
cat /proc/cpuinfo | grep -o 'avx[^ ]*' | sort -u | tr '\n' ' '
echo ""
echo ""

echo "Additional AVX/AMX flags:"
cat /proc/cpuinfo | grep flags | head -1 | grep -o '\(amx\|avx\)[^ ]*' | sort -u | tr '\n' ' '
echo ""
echo ""

echo "CPU Frequency Scaling:"
echo "----------------------"
if [ -f "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor" ]; then
    echo "Current governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    echo "Available governors: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors 2>/dev/null || echo 'N/A')"
else
    echo "CPU frequency scaling information not available (may be in container)"
fi
echo ""

echo "Python Environment:"
echo "-------------------"
python3 --version
echo ""
echo "Python executable: $(which python3)"
echo ""

echo "Pip version:"
pip3 --version
echo ""

echo "TensorFlow Information:"
echo "-----------------------"
python3 -c "
import sys
try:
    import tensorflow as tf
    print(f'TensorFlow version: {tf.__version__}')
    print(f'TensorFlow built with CUDA: {tf.test.is_built_with_cuda()}')
    print(f'TensorFlow GPU available: {len(tf.config.list_physical_devices(\"GPU\")) > 0}')

    # Check for XLA
    try:
        from tensorflow.python.compiler.xla import jit
        print('XLA JIT available: Yes')
    except:
        print('XLA JIT available: Unknown')

    # Check for oneDNN
    try:
        print(f'oneDNN enabled: {tf.config.threading.get_inter_op_parallelism_threads()}')
    except:
        pass

    # Print build config
    print('\nTensorFlow Build Configuration:')
    print('-' * 40)
    build_info = tf.sysconfig.get_build_info()
    for key, value in sorted(build_info.items()):
        print(f'{key}: {value}')

except ImportError as e:
    print(f'TensorFlow not installed: {e}')
    sys.exit(1)
" 2>&1
echo ""

echo "Key Python Packages:"
echo "--------------------"
pip3 list | grep -E "(tensorflow|transformers|datasets|numpy|scipy|jax)"
echo ""

echo "Environment Variables (TF/OMP/KMP):"
echo "------------------------------------"
env | grep -E "(TF_|OMP_|KMP_|ONEDNN)" | sort
echo ""

echo "NUMA Control:"
echo "-------------"
numactl --show
echo ""

echo "Disk Space:"
echo "-----------"
df -h /workspaces 2>/dev/null || df -h /
echo ""

echo "=========================================="
echo "System Check Complete"
echo "=========================================="
