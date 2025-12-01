# FlashInfer-Bench LLM Trace Generator

Generate benchmarking traces for FlashInfer operators used in LLM inference.

## Overview

This directory contains tools to generate FlashInfer-Bench compatible traces
for all operators used in LLM inference, including:

| Operator | Op Type | Description |
|----------|---------|-------------|
| RMSNorm | `rmsnorm` | RMS layer normalization |
| Linear | `gemm` | Matrix multiplication for projections (Q, K, V, O, MLP) |
| Embedding | `embedding` | Token embedding lookup |
| RoPE | `rope` | Rotary Position Embedding |
| Prefill Attention | `gqa_ragged` | Multi-head attention for prefill phase |
| Decode Attention | `gqa_decode` | Single-token attention for decode phase |
| SiLU & Mul | `activation` | Gated MLP activation function |
| Sampling | `sampling` | Top-k/Top-p token sampling |

## Quick Start

### Generate Traces

```bash
# Generate traces for Qwen2.5-1.5B-Instruct
python llm_trace_generator.py \
    --model "Qwen/Qwen2.5-1.5B-Instruct" \
    --output "./llm_traces" \
    --seq-lengths "32,64,128,256,512"
```

### Run Benchmarks

```bash
# Run benchmarks for all operators
python run_llm_benchmarks.py --traces ./llm_traces

# Run benchmarks for specific operator types
python run_llm_benchmarks.py --traces ./llm_traces --filter-op rmsnorm
python run_llm_benchmarks.py --traces ./llm_traces --filter-op gemm
python run_llm_benchmarks.py --traces ./llm_traces --filter-op gqa_ragged
```

### Load Traces in Python

```python
from flashinfer_bench.data import TraceSet

# Load the generated traces
ts = TraceSet.from_path('./llm_traces')

# Access definitions
print(f"Definitions: {len(ts.definitions)}")
for name, defn in ts.definitions.items():
    print(f"  {name}: {defn.op_type}")

# Access solutions
for def_name, solutions in ts.solutions.items():
    for sol in solutions:
        print(f"  {sol.name} -> {def_name}")

# Access workloads
for def_name, workloads in ts.workloads.items():
    for wl_trace in workloads:
        print(f"  {def_name}: axes={wl_trace.workload.axes}")
```

## Generated Trace Structure

```
llm_traces/
├── definitions/
│   ├── activation/
│   │   └── silu_and_mul_i*.json
│   ├── embedding/
│   │   └── embedding_v*_h*.json
│   ├── gemm/
│   │   └── linear_i*_o*_*.json
│   ├── gqa_decode/
│   │   └── single_decode_h*_kv*_d*.json
│   ├── gqa_ragged/
│   │   └── single_prefill_h*_kv*_d*.json
│   ├── rmsnorm/
│   │   └── rmsnorm_h*.json
│   ├── rope/
│   │   └── rope_d*_*.json
│   └── sampling/
│       └── top_k_top_p_sampling_v*.json
├── solutions/
│   └── (same structure as definitions)
├── workloads/
│   └── (same structure as definitions)
└── metadata.json
```

## Definition Schema

Each definition follows the FlashInfer-Bench schema:

```json
{
  "name": "rmsnorm_h1536",
  "op_type": "rmsnorm",
  "axes": {
    "batch_size": {"type": "var"},
    "hidden_size": {"type": "const", "value": 1536}
  },
  "inputs": {
    "hidden_states": {"shape": ["batch_size", "hidden_size"], "dtype": "bfloat16"},
    "weight": {"shape": ["hidden_size"], "dtype": "bfloat16"}
  },
  "outputs": {
    "output": {"shape": ["batch_size", "hidden_size"], "dtype": "bfloat16"}
  },
  "reference": "import torch\n\ndef run(hidden_states, weight):\n    ...",
  "tags": ["normalization", "rmsnorm", "llm"]
}
```

## Solution Schema

Each solution provides a FlashInfer implementation:

```json
{
  "name": "rmsnorm_h1536_flashinfer",
  "definition": "rmsnorm_h1536",
  "author": "flashinfer",
  "spec": {
    "language": "python",
    "target_hardware": ["gpu"],
    "entry_point": "main.py::run"
  },
  "sources": [{
    "path": "main.py",
    "content": "import flashinfer\n\ndef run(hidden_states, weight):\n    return flashinfer.rmsnorm(hidden_states, weight, 1e-6)"
  }]
}
```

## Benchmark Results

Example benchmark output for Qwen2.5-1.5B-Instruct:

```
============================================================
BENCHMARK SUMMARY
============================================================
Total: 45, Passed: 41, Failed: 4
Latency: min=0.029ms, max=0.679ms, avg=0.091ms
Speedup: min=0.27x, max=6.55x, avg=1.72x
```

### Known Limitations

1. **Decode Attention**: FlashInfer's `single_decode_with_kv_cache` doesn't support
   all GQA group sizes. Models with non-power-of-2 group sizes may fail.

2. **Sampling**: The sampling operator is inherently random, so benchmarks verify
   that outputs are valid token indices rather than exact numerical matches.

## Supported Models

The trace generator works with any HuggingFace transformer model. Tested models:

- ✅ Qwen/Qwen2.5-1.5B-Instruct
- ✅ Qwen/Qwen3-4B-Instruct-2507
- ✅ meta-llama/Llama-3.1-8B-Instruct

## Requirements

```bash
pip install flashinfer-bench flashinfer torch transformers
```

