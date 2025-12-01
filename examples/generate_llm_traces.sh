#!/bin/bash
# Generate FlashInfer-Bench traces for various LLM models
#
# This script generates trace datasets for FlashInfer operators
# used in LLM inference, covering multiple model architectures.
#
# Usage:
#   ./generate_llm_traces.sh [output_dir]
#
# Example:
#   ./generate_llm_traces.sh ./llm_traces

set -e

OUTPUT_DIR="${1:-./llm_traces}"
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"

echo "=== FlashInfer-Bench LLM Trace Generator ==="
echo "Output directory: $OUTPUT_DIR"
echo ""

# Models to generate traces for
# Start with smaller models for faster iteration
MODELS=(
    "Qwen/Qwen2.5-1.5B-Instruct"
    # Add more models as needed:
    # "Qwen/Qwen3-4B-Instruct-2507"
    # "meta-llama/Llama-3.1-8B-Instruct"
)

SEQ_LENGTHS="32,64,128,256,512"

for model in "${MODELS[@]}"; do
    echo "Generating traces for: $model"
    model_dir=$(echo "$model" | tr '/' '_')
    
    python "$SCRIPT_DIR/llm_trace_generator.py" \
        --model "$model" \
        --output "$OUTPUT_DIR/$model_dir" \
        --seq-lengths "$SEQ_LENGTHS"
    
    echo ""
done

echo "=== Trace Generation Complete ==="
echo ""
echo "Generated traces in: $OUTPUT_DIR"
ls -la "$OUTPUT_DIR"

# Validate the traces can be loaded
echo ""
echo "=== Validating Traces ==="
for model in "${MODELS[@]}"; do
    model_dir=$(echo "$model" | tr '/' '_')
    python -c "
from flashinfer_bench.data import TraceSet
ts = TraceSet.from_path('$OUTPUT_DIR/$model_dir')
print(f'$model: {len(ts.definitions)} definitions, {sum(len(v) for v in ts.solutions.values())} solutions, {sum(len(v) for v in ts.workloads.values())} workloads')
"
done

echo ""
echo "Done!"

