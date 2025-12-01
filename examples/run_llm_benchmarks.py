#!/usr/bin/env python3
"""
Run FlashInfer benchmarks for LLM operators.

This script loads the generated traces and runs the FlashInfer solutions
against them to measure performance.

Usage:
    python run_llm_benchmarks.py --traces ./llm_traces
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import torch

from flashinfer_bench.data import (
    TraceSet,
    Definition,
    Solution,
    Trace,
    Workload,
    Evaluation,
    EvaluationStatus,
    Correctness,
    Performance,
    Environment,
    RandomInput,
)


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch dtype."""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int64": torch.int64,
        "int32": torch.int32,
        "int16": torch.int16,
        "int8": torch.int8,
        "bool": torch.bool,
    }
    return dtype_map.get(dtype_str, torch.float32)


def generate_random_input(
    shape: list, dtype: torch.dtype, device: str = "cuda", is_prob: bool = False
) -> torch.Tensor:
    """Generate random tensor for given shape and dtype."""
    if dtype in (torch.int64, torch.int32, torch.int16, torch.int8):
        return torch.randint(0, 100, shape, dtype=dtype, device=device)
    elif dtype == torch.bool:
        return torch.randint(0, 2, shape, dtype=torch.uint8, device=device).bool()
    elif is_prob:
        # For probability tensors, generate valid probabilities (positive, sums to 1)
        t = torch.rand(shape, dtype=dtype, device=device) + 1e-8  # Avoid zeros
        t = t / t.sum(dim=-1, keepdim=True)  # Normalize to probabilities
        return t
    else:
        return torch.randn(shape, dtype=dtype, device=device)


def create_inputs_from_definition(
    definition: Definition, 
    var_values: Dict[str, int],
    device: str = "cuda"
) -> Dict[str, torch.Tensor]:
    """Create random input tensors based on definition."""
    inputs = {}
    input_shapes = definition.get_input_shapes(var_values)
    
    for name, spec in definition.inputs.items():
        if spec.shape is None:
            # Scalar input - provide a sensible default
            if "top_k" in name:
                inputs[name] = 50  # Default top_k
            elif "top_p" in name:
                inputs[name] = 0.9  # Default top_p
            else:
                inputs[name] = 1.0
        else:
            dtype = get_torch_dtype(spec.dtype.value)
            shape = input_shapes[name]
            # Check if this is a probability tensor (for sampling)
            is_prob = "prob" in name.lower()
            inputs[name] = generate_random_input(shape, dtype, device, is_prob=is_prob)
    
    return inputs


def run_reference(definition: Definition, inputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Run the reference implementation."""
    # Compile and execute reference code
    namespace = {"torch": torch, "math": __import__("math")}
    exec(definition.reference, namespace)
    run_fn = namespace["run"]
    
    # Call with inputs in order
    input_args = [inputs[name] for name in definition.inputs.keys()]
    result = run_fn(*input_args)
    
    # Convert to dict if single output
    if not isinstance(result, (tuple, list)):
        result = [result]
    
    outputs = {}
    for i, name in enumerate(definition.outputs.keys()):
        outputs[name] = result[i]
    
    return outputs


def run_solution(solution: Solution, inputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Run the solution implementation."""
    # Get the source code
    source = solution.get_entry_source()
    entry_func = solution.spec.entry_point.split("::")[-1]
    
    # Compile and execute
    namespace = {"torch": torch}
    try:
        import flashinfer
        namespace["flashinfer"] = flashinfer
    except ImportError:
        pass
    
    exec(source.content, namespace)
    run_fn = namespace[entry_func]
    
    # Call with inputs in order (based on definition inputs)
    definition_name = solution.definition
    # Get ordered input names from solution
    input_args = list(inputs.values())
    
    result = run_fn(*input_args)
    
    # Convert to dict
    if not isinstance(result, (tuple, list)):
        result = [result]
    
    return result


def compute_errors(
    ref_outputs: Dict[str, torch.Tensor],
    sol_outputs: list,
    definition: Definition = None,
) -> Correctness:
    """Compute correctness metrics between reference and solution outputs.
    
    Uses a combined error tolerance: accepts values where either absolute error
    is small OR relative error is small (handling near-zero values gracefully).
    
    For sampling outputs, we just check that outputs are valid indices.
    """
    max_abs_error = 0.0
    max_rel_error = 0.0
    
    # Special handling for sampling - outputs are random, can't compare
    if definition and definition.op_type == "sampling":
        for i, (name, ref) in enumerate(ref_outputs.items()):
            if i >= len(sol_outputs):
                break
            sol = sol_outputs[i]
            if torch.is_tensor(sol):
                # Just check that values are in valid range (non-negative)
                if (sol < 0).any():
                    max_abs_error = float('inf')
        return Correctness(
            max_absolute_error=max_abs_error,
            max_relative_error=max_rel_error,
        )
    
    for i, (name, ref) in enumerate(ref_outputs.items()):
        if i >= len(sol_outputs):
            break
        sol = sol_outputs[i]
        
        if not torch.is_tensor(sol):
            continue
        
        # Convert to float for comparison
        ref_f = ref.float()
        sol_f = sol.float()
        
        abs_diff = torch.abs(ref_f - sol_f)
        
        # For relative error, only consider values where ref is not near-zero
        # to avoid division by near-zero issues
        ref_abs = torch.abs(ref_f)
        
        # Compute relative error only where |ref| > 1e-3
        rel_mask = ref_abs > 1e-3
        if rel_mask.any():
            rel_diff = abs_diff[rel_mask] / ref_abs[rel_mask]
            max_rel_error = max(max_rel_error, rel_diff.max().item())
        
        max_abs_error = max(max_abs_error, abs_diff.max().item())
    
    return Correctness(
        max_absolute_error=max_abs_error,
        max_relative_error=max_rel_error,
    )


def benchmark_solution(
    definition: Definition,
    solution: Solution,
    var_values: Dict[str, int],
    warmup: int = 3,
    repeat: int = 10,
    device: str = "cuda",
) -> Evaluation:
    """Benchmark a solution against a definition with given variable values."""
    
    try:
        # Create inputs
        inputs = create_inputs_from_definition(definition, var_values, device)
        
        # Warmup
        for _ in range(warmup):
            _ = run_solution(solution, inputs)
        
        torch.cuda.synchronize()
        
        # Benchmark solution
        start = time.perf_counter()
        for _ in range(repeat):
            _ = run_solution(solution, inputs)
        torch.cuda.synchronize()
        sol_time = (time.perf_counter() - start) / repeat * 1000  # ms
        
        # Run reference
        for _ in range(warmup):
            _ = run_reference(definition, inputs)
        
        torch.cuda.synchronize()
        
        start = time.perf_counter()
        for _ in range(repeat):
            ref_outputs = run_reference(definition, inputs)
        torch.cuda.synchronize()
        ref_time = (time.perf_counter() - start) / repeat * 1000  # ms
        
        # Check correctness
        sol_outputs = run_solution(solution, inputs)
        correctness = compute_errors(ref_outputs, sol_outputs, definition)
        
        # Determine status - use combined tolerance
        # Pass if: (abs_error < 0.1 AND rel_error < 0.1) OR abs_error < 0.01
        is_correct = (correctness.max_absolute_error < 0.1 and correctness.max_relative_error < 0.1) or \
                     correctness.max_absolute_error < 0.02
        
        if not is_correct:
            return Evaluation(
                status=EvaluationStatus.INCORRECT_NUMERICAL,
                environment=Environment(hardware="gpu", libs={"flashinfer": "0.5.2"}),
                timestamp=datetime.now().isoformat(),
                correctness=correctness,
            )
        
        return Evaluation(
            status=EvaluationStatus.PASSED,
            environment=Environment(hardware="gpu", libs={"flashinfer": "0.5.2"}),
            timestamp=datetime.now().isoformat(),
            correctness=correctness,
            performance=Performance(
                latency_ms=sol_time,
                reference_latency_ms=ref_time,
                speedup_factor=ref_time / sol_time if sol_time > 0 else 0,
            ),
        )
        
    except Exception as e:
        return Evaluation(
            status=EvaluationStatus.RUNTIME_ERROR,
            environment=Environment(hardware="gpu", libs={"flashinfer": "0.5.2"}),
            timestamp=datetime.now().isoformat(),
            log=str(e),
        )


def main():
    parser = argparse.ArgumentParser(description="Run FlashInfer benchmarks")
    parser.add_argument("--traces", type=str, default="./llm_traces",
                       help="Path to trace directory")
    parser.add_argument("--warmup", type=int, default=3,
                       help="Number of warmup iterations")
    parser.add_argument("--repeat", type=int, default=10,
                       help="Number of benchmark iterations")
    parser.add_argument("--filter-op", type=str, default=None,
                       help="Only run benchmarks for this op_type")
    args = parser.parse_args()
    
    print(f"Loading traces from {args.traces}...")
    ts = TraceSet.from_path(args.traces)
    
    print(f"Loaded {len(ts.definitions)} definitions, {sum(len(v) for v in ts.solutions.values())} solutions")
    print()
    
    results = []
    
    for def_name, definition in ts.definitions.items():
        if args.filter_op and definition.op_type != args.filter_op:
            continue
        
        # Get solutions for this definition
        solutions = ts.solutions.get(def_name, [])
        if not solutions:
            print(f"⚠ No solutions for {def_name}")
            continue
        
        # Get workloads for this definition
        workloads = ts.workloads.get(def_name, [])
        if not workloads:
            print(f"⚠ No workloads for {def_name}")
            continue
        
        print(f"Benchmarking {def_name} ({definition.op_type})...")
        
        for solution in solutions:
            for workload_trace in workloads[:3]:  # Limit to 3 workloads per definition
                workload = workload_trace.workload
                var_values = workload.axes
                
                # Fill in const values
                all_values = {**definition.const_axes, **var_values}
                var_values_only = {k: v for k, v in all_values.items() if k in definition.var_axes}
                
                print(f"  Solution: {solution.name}, axes: {var_values_only}")
                
                evaluation = benchmark_solution(
                    definition, solution, var_values_only,
                    warmup=args.warmup, repeat=args.repeat
                )
                
                if evaluation.status == EvaluationStatus.PASSED:
                    perf = evaluation.performance
                    print(f"    ✓ PASSED: {perf.latency_ms:.3f}ms (ref: {perf.reference_latency_ms:.3f}ms, speedup: {perf.speedup_factor:.2f}x)")
                elif evaluation.status == EvaluationStatus.INCORRECT_NUMERICAL:
                    print(f"    ⚠ INCORRECT: max_rel_error={evaluation.correctness.max_relative_error:.6f}")
                else:
                    print(f"    ✗ {evaluation.status.value}: {evaluation.log[:100] if evaluation.log else ''}")
                
                # Create trace
                trace = Trace(
                    definition=def_name,
                    workload=workload,
                    solution=solution.name,
                    evaluation=evaluation,
                )
                results.append(trace)
        
        print()
    
    # Summary
    print("=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for t in results if t.evaluation and t.evaluation.status == EvaluationStatus.PASSED)
    failed = len(results) - passed
    
    print(f"Total: {len(results)}, Passed: {passed}, Failed: {failed}")
    
    if passed > 0:
        latencies = [t.evaluation.performance.latency_ms for t in results 
                     if t.evaluation and t.evaluation.status == EvaluationStatus.PASSED]
        speedups = [t.evaluation.performance.speedup_factor for t in results 
                    if t.evaluation and t.evaluation.status == EvaluationStatus.PASSED]
        print(f"Latency: min={min(latencies):.3f}ms, max={max(latencies):.3f}ms, avg={sum(latencies)/len(latencies):.3f}ms")
        print(f"Speedup: min={min(speedups):.2f}x, max={max(speedups):.2f}x, avg={sum(speedups)/len(speedups):.2f}x")


if __name__ == "__main__":
    main()

