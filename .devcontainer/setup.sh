#!/bin/bash
set -e

echo "=========================================="
echo "Intel TensorFlow XLA Benchmark Environment Setup"
echo "=========================================="

# Configure apt proxy for Intel network
echo "Configuring apt proxy..."
echo 'Acquire::http::Proxy "http://proxy-dmz.intel.com:912";' | sudo tee /etc/apt/apt.conf.d/proxy.conf
echo 'Acquire::https::Proxy "http://proxy-dmz.intel.com:912";' | sudo tee -a /etc/apt/apt.conf.d/proxy.conf

# Update package list
echo "Updating package list..."
sudo apt-get update

# Install system dependencies
echo "Installing system dependencies..."
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    numactl \
    libnuma-dev \
    hwloc \
    libhwloc-dev \
    python3-dev \
    python3-pip \
    python3-venv \
    gdb \
    gdbserver \
    valgrind \
    linux-tools-common \
    linux-tools-generic \
    sysstat \
    htop \
    iotop \
    strace \
    ltrace \
    libgomp1 \
    libomp-dev \
    clang \
    clangd \
    llvm \
    vim \
    nano \
    jq

# Upgrade pip
echo "Upgrading pip..."
python3 -m pip install --upgrade pip setuptools wheel

# Install Python packages from requirements.txt
echo "Installing Python packages..."
if [ -f "/workspaces/tensorflowXLA/requirements.txt" ]; then
    pip3 install -r /workspaces/tensorflowXLA/requirements.txt
else
    echo "Warning: requirements.txt not found, skipping Python package installation"
fi

# Clone Intel Model Zoo
echo "Cloning Intel Model Zoo..."
cd /workspaces/tensorflowXLA
if [ ! -d "intel-models" ]; then
    git clone https://github.com/IntelAI/models.git intel-models
    cd intel-models
    # Use the latest stable branch or specific commit if needed
    git checkout master
    cd ..
else
    echo "Intel Model Zoo already exists, skipping clone"
fi

# Set up CPU performance mode
echo "Configuring CPU performance settings..."
cat > /tmp/setup_cpu_perf.sh << 'EOF'
#!/bin/bash
# This requires privileged access and may need to run on host
for cpu in /sys/devices/system/cpu/cpu[0-9]*; do
    if [ -f "$cpu/cpufreq/scaling_governor" ]; then
        echo performance | sudo tee $cpu/cpufreq/scaling_governor > /dev/null 2>&1 || true
    fi
done
EOF
chmod +x /tmp/setup_cpu_perf.sh
sudo /tmp/setup_cpu_perf.sh || echo "Note: Could not set CPU governor (may need host-level access)"

# Create output directories
echo "Creating output directories..."
mkdir -p /workspaces/tensorflowXLA/output
mkdir -p /workspaces/tensorflowXLA/logs
mkdir -p /workspaces/tensorflowXLA/datasets

# Create a symlink for easier access
ln -sf /workspaces/tensorflowXLA ~/tf-xla

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Environment Information:"
echo "  Python: $(python3 --version)"
echo "  TensorFlow: $(python3 -c 'import tensorflow as tf; print(tf.__version__)' 2>/dev/null || echo 'Not installed yet')"
echo "  Intel Model Zoo: /workspaces/tensorflowXLA/intel-models"
echo ""
echo "CPU Information:"
lscpu | grep -E "Model name|CPU\(s\)|Thread|Core|Socket|NUMA"
echo ""
echo "Available AVX Instructions:"
cat /proc/cpuinfo | grep -o 'avx[^ ]*' | sort -u
echo ""
echo "Next steps:"
echo "  1. Verify TensorFlow installation: python3 -c 'import tensorflow as tf; print(tf.__version__)'"
echo "  2. Run system info: ./scripts/check_system.sh"
echo "  3. Run benchmark: ./scripts/run_bert_benchmark.sh"
echo "  4. Check logs in: ./logs/"
echo ""
