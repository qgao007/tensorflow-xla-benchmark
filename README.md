# Intel TensorFlow XLA Benchmark Environment

Complete development and debugging environment for reproducing Intel TensorFlow XLA benchmarks, specifically configured for BERT Large inference with bfloat16 precision.

## Hardware Target

- **CPU**: Intel Xeon Platinum 8480+ (2 sockets, 56 cores/socket, 224 logical CPUs)
- **OS**: Ubuntu 24.04.1
- **Kernel**: 6.8.0-100-generic
- **Memory**: 1TB
- **Features**: AVX-512, AMX (BF16, INT8, Tile), AVX-VNNI

## Quick Start

### 1. Open in VS Code

```bash
cd tensorflowXLA
code .
```

Then: **Reopen in Container** when prompted (or use Command Palette: "Dev Containers: Reopen in Container")

### 2. Verify Installation

```bash
./scripts/check_system.sh
```

This will verify:
- System configuration (CPU, memory, NUMA)
- TensorFlow installation and XLA support
- Python environment and dependencies
- Environment variables

### 3. Run Benchmark

```bash
./scripts/run_bert_benchmark.sh
```

This reproduces the Jenkins benchmark run with:
- Model: BERT Large (bert-large-uncased-whole-word-masking)
- Dataset: SQuAD
- Precision: bfloat16
- Batch size: 1
- XLA enabled
- Multi-instance execution (28 instances, 4 cores each)

## Directory Structure

```
tensorflowXLA/
├── .devcontainer/
│   ├── devcontainer.json    # VS Code dev container configuration
│   └── setup.sh             # Environment setup script
├── scripts/
│   ├── run_bert_benchmark.sh    # Main benchmark script
│   ├── debug_benchmark.sh       # Debug/profiling version
│   ├── check_system.sh          # System verification
│   ├── configure_numa.sh        # NUMA configuration tool
│   └── pin_to_cores.sh          # CPU core pinning utility
├── requirements.txt         # Python dependencies
├── intel-models/           # Intel Model Zoo (cloned during setup)
├── output/                 # Benchmark results
├── logs/                   # Log files
└── datasets/               # Downloaded datasets
```

## Benchmark Configuration

The benchmark matches the Jenkins run configuration:

| Parameter | Value |
|-----------|-------|
| Model | bert_large_hf |
| Model Path | bert-large-uncased-whole-word-masking |
| Dataset | squad |
| Precision | bfloat16 |
| Batch Size | 1 |
| Cores per Instance | 4 |
| Inter Threads | 3 |
| Intra Threads | 4 |
| Warmup Steps | 100 |
| Benchmark Steps | 300 |
| XLA | Enabled |

### Environment Variables

Key performance-related environment variables (set in devcontainer.json):

```bash
TF_ENABLE_ONEDNN_OPTS=1
TF_THREAD_PINNING_MODE=none,3,400
KMP_AFFINITY=granularity=fine,verbose,compact,1,0
OMP_NUM_THREADS=4
KMP_BLOCKTIME=1
```

## Debugging and Profiling

### Debug Mode

Run the benchmark with various debugging/profiling tools:

```bash
# Profile with py-spy (flame graph)
DEBUG_MODE=profile ./scripts/debug_benchmark.sh

# Run with GDB debugger
DEBUG_MODE=gdb ./scripts/debug_benchmark.sh

# System call tracing with strace
DEBUG_MODE=trace ./scripts/debug_benchmark.sh

# Memory profiling
DEBUG_MODE=memory ./scripts/debug_benchmark.sh

# Linux perf profiler
DEBUG_MODE=perf ./scripts/debug_benchmark.sh
```

### NUMA Configuration

Check and configure NUMA settings:

```bash
# Show full NUMA information and recommendations
./scripts/configure_numa.sh

# Show multi-instance CPU layout only
./scripts/configure_numa.sh --show

# Test NUMA memory bandwidth
./scripts/configure_numa.sh --test

# Set CPU to performance mode
./scripts/configure_numa.sh --perf
```

### CPU Core Pinning

Run single instances pinned to specific cores:

```bash
# Run on cores 0-3
./scripts/pin_to_cores.sh 0 4 "python benchmark_script.py"

# Run multiple instances in parallel
./scripts/pin_to_cores.sh 0 4 "python bench.py" > log0.txt 2>&1 &
./scripts/pin_to_cores.sh 4 4 "python bench.py" > log1.txt 2>&1 &
./scripts/pin_to_cores.sh 8 4 "python bench.py" > log2.txt 2>&1 &
```

## Analyzing Results

### Benchmark Output

Results are saved in timestamped directories under `output/`:

```bash
output/bert_large_hf_bfloat16_bs1_latency_YYYYMMDD_HHMMSS/
├── bert_large_hf_bfloat16_inference_bs1_cores4_instance0.log
├── bert_large_hf_bfloat16_inference_bs1_cores4_instance1.log
├── ...
└── bert_large_hf_bfloat16_inference_bs1_cores4_all_instances.log
```

### View Results

```bash
# View combined results from all instances
cat output/bert_large_hf_bfloat16_bs1_latency_*/bert_large_hf_bfloat16_inference_bs1_cores4_all_instances.log

# Extract throughput summary
grep "Throughput" output/bert_large_hf_bfloat16_bs1_latency_*/bert_large_hf_bfloat16_inference_bs1_cores4_all_instances.log
```

### Profile Visualization

After running with `DEBUG_MODE=profile`:

```bash
# Profile flame graph is saved as SVG
firefox output/debug_bert_*/profile_output.svg
```

## TensorFlow Version

This environment uses Intel-optimized TensorFlow nightly builds:

- `tf-nightly`: 2.22.0.dev0
- `tf-keras-nightly`: 2.21.0.dev2026051009
- XLA JIT compilation enabled
- oneDNN optimizations enabled

## Troubleshooting

### TensorFlow Not Found

```bash
# Reinstall TensorFlow
pip3 install -r requirements.txt
```

### NUMA Errors

The container needs privileged access for full NUMA control. The devcontainer is configured with:
- `--privileged` flag
- `/sys/devices/system/cpu` mounted
- `/dev/cpu` mounted

### CPU Governor Not Set

CPU frequency scaling requires host-level access. If running in a container, you may need to set this on the host:

```bash
# On the host machine
for cpu in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
    echo performance | sudo tee $cpu
done
```

### Intel Model Zoo Not Found

```bash
# Clone manually
cd /workspaces/tensorflowXLA
git clone https://github.com/IntelAI/models.git intel-models
```

### Memory Issues

If you encounter OOM errors:
- The devcontainer is configured with 16GB shared memory (`--shm-size=16gb`)
- Reduce the number of parallel instances
- Reduce batch size or benchmark steps

## Customization

### Modify Benchmark Parameters

Edit [scripts/run_bert_benchmark.sh](scripts/run_bert_benchmark.sh) and adjust:

```bash
BATCH_SIZE=1          # Batch size
NUM_CORES=4           # Cores per instance
WARMUP_STEPS=100      # Warmup iterations
STEPS=300             # Benchmark iterations
PRECISION="bfloat16"  # fp32, fp16, bfloat16
```

### Different Model

```bash
# Change model in run_bert_benchmark.sh
MODEL_NAME="bert_base_hf"
MODEL_NAME_OR_PATH="bert-base-uncased"
```

### XLA Flags

Set additional XLA debugging flags in [scripts/debug_benchmark.sh](scripts/debug_benchmark.sh):

```bash
export XLA_FLAGS="--xla_dump_to=./xla_dumps --xla_dump_hlo_as_text --xla_dump_hlo_as_html"
```

## Performance Tips

1. **CPU Affinity**: Always use numactl for CPU pinning to avoid thread migration
2. **NUMA Locality**: Pin memory and CPUs to the same NUMA node
3. **Performance Mode**: Set CPU governor to performance mode
4. **Turbo Boost**: Ensure Intel Turbo Boost is enabled for maximum performance
5. **Hyperthreading**: The benchmark uses physical cores; adjust for your HT configuration
6. **Thread Settings**: Tune `OMP_NUM_THREADS`, `TF_NUM_INTEROP_THREADS`, `TF_NUM_INTRAOP_THREADS`

## Additional Resources

- [Intel Model Zoo](https://github.com/IntelAI/models)
- [TensorFlow XLA Documentation](https://www.tensorflow.org/xla)
- [Intel Optimization for TensorFlow](https://www.intel.com/content/www/us/en/developer/articles/guide/optimization-for-tensorflow-installation-guide.html)
- [NUMA Best Practices](https://www.kernel.org/doc/html/latest/vm/numa.html)

## Contributing

This environment is configured for the specific Jenkins benchmark run. To adapt it:

1. Update hardware specifications in README
2. Modify benchmark scripts for your use case
3. Adjust NUMA configuration for your topology
4. Update requirements.txt with your package versions

## License

Based on Intel Model Zoo (Apache 2.0) and TensorFlow (Apache 2.0).
