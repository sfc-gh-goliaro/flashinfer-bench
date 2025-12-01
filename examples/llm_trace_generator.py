#!/usr/bin/env python3
"""
FlashInfer LLM Trace Generator

This script generates flashinfer-bench traces for all FlashInfer operators
used in LLM inference. It creates definitions and solutions for:
- rmsnorm (RMS normalization)
- linear (GEMM for projections)
- embedding (token embedding lookup)
- rope (rotary position embeddings)
- attention (prefill and decode)
- silu_and_mul (SiLU activation)
- sampling (top-k/top-p sampling)

Usage:
    python llm_trace_generator.py --model Qwen/Qwen2.5-1.5B-Instruct --output ./llm_traces
"""

import argparse
import json
import uuid
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

import torch
from transformers import AutoConfig, AutoTokenizer


# ============================================================================
# Definition Templates for FlashInfer Operators
# ============================================================================

def create_rmsnorm_definition(hidden_size: int) -> Dict[str, Any]:
    """Create a definition for RMSNorm operator."""
    return {
        "name": f"rmsnorm_h{hidden_size}",
        "op_type": "rmsnorm",
        "axes": {
            "batch_size": {"type": "var"},
            "hidden_size": {"type": "const", "value": hidden_size},
        },
        "inputs": {
            "hidden_states": {"shape": ["batch_size", "hidden_size"], "dtype": "bfloat16"},
            "weight": {"shape": ["hidden_size"], "dtype": "bfloat16"},
        },
        "outputs": {
            "output": {"shape": ["batch_size", "hidden_size"], "dtype": "bfloat16"},
        },
        "reference": '''
import torch

def run(hidden_states, weight):
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + 1e-6)
    return hidden_states * weight
''',
        "description": f"RMS normalization with hidden_size={hidden_size}",
        "tags": ["normalization", "rmsnorm", "llm"],
    }


def create_linear_definition(in_features: int, out_features: int, name_suffix: str = "") -> Dict[str, Any]:
    """Create a definition for Linear/GEMM operator."""
    name = f"linear_i{in_features}_o{out_features}"
    if name_suffix:
        name = f"{name}_{name_suffix}"
    
    return {
        "name": name,
        "op_type": "gemm",
        "axes": {
            "batch_size": {"type": "var"},
            "in_features": {"type": "const", "value": in_features},
            "out_features": {"type": "const", "value": out_features},
        },
        "inputs": {
            "input": {"shape": ["batch_size", "in_features"], "dtype": "bfloat16"},
            "weight": {"shape": ["out_features", "in_features"], "dtype": "bfloat16"},
        },
        "outputs": {
            "output": {"shape": ["batch_size", "out_features"], "dtype": "bfloat16"},
        },
        "reference": '''
import torch
import torch.nn.functional as F

def run(input, weight):
    return F.linear(input, weight)
''',
        "description": f"Linear projection {in_features} -> {out_features}",
        "tags": ["gemm", "linear", "projection", "llm"],
    }


def create_embedding_definition(vocab_size: int, hidden_size: int) -> Dict[str, Any]:
    """Create a definition for Embedding operator."""
    return {
        "name": f"embedding_v{vocab_size}_h{hidden_size}",
        "op_type": "embedding",
        "axes": {
            "seq_len": {"type": "var"},
            "vocab_size": {"type": "const", "value": vocab_size},
            "hidden_size": {"type": "const", "value": hidden_size},
        },
        "inputs": {
            "input_ids": {"shape": ["seq_len"], "dtype": "int64"},
            "weight": {"shape": ["vocab_size", "hidden_size"], "dtype": "bfloat16"},
        },
        "outputs": {
            "output": {"shape": ["seq_len", "hidden_size"], "dtype": "bfloat16"},
        },
        "reference": '''
import torch
import torch.nn.functional as F

def run(input_ids, weight):
    return F.embedding(input_ids, weight)
''',
        "description": f"Token embedding lookup vocab_size={vocab_size}, hidden_size={hidden_size}",
        "tags": ["embedding", "lookup", "llm"],
    }


def create_rope_definition(head_dim: int, interleave: bool = False) -> Dict[str, Any]:
    """Create a definition for RoPE (Rotary Position Embedding) operator."""
    interleave_str = "interleaved" if interleave else "half"
    return {
        "name": f"rope_d{head_dim}_{interleave_str}",
        "op_type": "rope",
        "axes": {
            "total_tokens": {"type": "var"},
            "num_heads": {"type": "var"},
            "head_dim": {"type": "const", "value": head_dim},
        },
        "inputs": {
            "q": {"shape": ["total_tokens", "num_heads", "head_dim"], "dtype": "bfloat16"},
            "k": {"shape": ["total_tokens", "num_heads", "head_dim"], "dtype": "bfloat16"},
            "pos_ids": {"shape": ["total_tokens"], "dtype": "int32"},
        },
        "outputs": {
            "q_out": {"shape": ["total_tokens", "num_heads", "head_dim"], "dtype": "bfloat16"},
            "k_out": {"shape": ["total_tokens", "num_heads", "head_dim"], "dtype": "bfloat16"},
        },
        "reference": '''
import torch

def run(q, k, pos_ids):
    # RoPE reference implementation (half-style, not interleaved)
    # This matches FlashInfer's interleave=False behavior
    head_dim = q.shape[-1]
    half_dim = head_dim // 2
    rope_theta = 10000.0
    
    # Create frequency tensor: inv_freq[i] = 1 / (theta^(2i/d))
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half_dim, dtype=torch.float32, device=q.device) / half_dim))
    
    # Compute sin/cos for each position
    # freqs[pos, i] = pos * inv_freq[i]
    freqs = pos_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    
    # For half-style rotation, we need cos and sin of shape [total_tokens, half_dim]
    # then broadcast to [total_tokens, num_heads, half_dim]
    cos = torch.cos(freqs).unsqueeze(1).to(q.dtype)  # [total_tokens, 1, half_dim]
    sin = torch.sin(freqs).unsqueeze(1).to(q.dtype)  # [total_tokens, 1, half_dim]
    
    # Split q and k into first half and second half
    q1, q2 = q[..., :half_dim], q[..., half_dim:]
    k1, k2 = k[..., :half_dim], k[..., half_dim:]
    
    # Apply rotation (half style):
    # q_out[..., :half_dim] = q1 * cos - q2 * sin
    # q_out[..., half_dim:] = q2 * cos + q1 * sin
    q_out = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
    k_out = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
    
    return q_out, k_out
''',
        "description": f"Rotary Position Embedding with head_dim={head_dim}",
        "tags": ["rope", "position_embedding", "llm"],
    }


def create_prefill_attention_definition(
    num_qo_heads: int, num_kv_heads: int, head_dim: int
) -> Dict[str, Any]:
    """Create a definition for prefill attention (causal self-attention)."""
    return {
        "name": f"single_prefill_h{num_qo_heads}_kv{num_kv_heads}_d{head_dim}",
        "op_type": "gqa_ragged",
        "axes": {
            "qo_len": {"type": "var"},
            "kv_len": {"type": "var"},
            "num_qo_heads": {"type": "const", "value": num_qo_heads},
            "num_kv_heads": {"type": "const", "value": num_kv_heads},
            "head_dim": {"type": "const", "value": head_dim},
        },
        "inputs": {
            "q": {"shape": ["qo_len", "num_qo_heads", "head_dim"], "dtype": "bfloat16"},
            "k": {"shape": ["kv_len", "num_kv_heads", "head_dim"], "dtype": "bfloat16"},
            "v": {"shape": ["kv_len", "num_kv_heads", "head_dim"], "dtype": "bfloat16"},
        },
        "outputs": {
            "output": {"shape": ["qo_len", "num_qo_heads", "head_dim"], "dtype": "bfloat16"},
        },
        "reference": '''
import torch
import math

def run(q, k, v):
    qo_len, num_qo_heads, head_dim = q.shape
    kv_len, num_kv_heads, _ = k.shape
    num_groups = num_qo_heads // num_kv_heads
    
    # Expand KV for GQA: [kv_len, num_kv_heads, head_dim] -> [kv_len, num_qo_heads, head_dim]
    k_expanded = k.unsqueeze(2).expand(-1, -1, num_groups, -1).reshape(kv_len, num_qo_heads, head_dim)
    v_expanded = v.unsqueeze(2).expand(-1, -1, num_groups, -1).reshape(kv_len, num_qo_heads, head_dim)
    
    # Transpose to [num_qo_heads, seq_len, head_dim] for batched matmul
    q_t = q.permute(1, 0, 2)  # [num_qo_heads, qo_len, head_dim]
    k_t = k_expanded.permute(1, 0, 2)  # [num_qo_heads, kv_len, head_dim]
    v_t = v_expanded.permute(1, 0, 2)  # [num_qo_heads, kv_len, head_dim]
    
    # Compute attention scores
    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.bmm(q_t, k_t.transpose(1, 2)) * scale  # [num_qo_heads, qo_len, kv_len]
    
    # Causal mask (lower triangular)
    mask = torch.triu(torch.ones(qo_len, kv_len, device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    
    # Softmax and weighted sum
    attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    output = torch.bmm(attn_weights, v_t)  # [num_qo_heads, qo_len, head_dim]
    
    # Transpose back to [qo_len, num_qo_heads, head_dim]
    output = output.permute(1, 0, 2)
    
    return output
''',
        "description": f"Single prefill attention with GQA: heads={num_qo_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}",
        "tags": ["attention", "prefill", "gqa", "llm"],
    }


def create_decode_attention_definition(
    num_qo_heads: int, num_kv_heads: int, head_dim: int
) -> Dict[str, Any]:
    """Create a definition for decode attention (single query token)."""
    return {
        "name": f"single_decode_h{num_qo_heads}_kv{num_kv_heads}_d{head_dim}",
        "op_type": "gqa_decode",
        "axes": {
            "kv_len": {"type": "var"},
            "num_qo_heads": {"type": "const", "value": num_qo_heads},
            "num_kv_heads": {"type": "const", "value": num_kv_heads},
            "head_dim": {"type": "const", "value": head_dim},
        },
        "inputs": {
            "q": {"shape": ["num_qo_heads", "head_dim"], "dtype": "bfloat16"},
            "k": {"shape": ["kv_len", "num_kv_heads", "head_dim"], "dtype": "bfloat16"},
            "v": {"shape": ["kv_len", "num_kv_heads", "head_dim"], "dtype": "bfloat16"},
        },
        "outputs": {
            "output": {"shape": ["num_qo_heads", "head_dim"], "dtype": "bfloat16"},
        },
        "reference": '''
import torch
import math

def run(q, k, v):
    num_qo_heads, head_dim = q.shape
    kv_len, num_kv_heads, _ = k.shape
    num_groups = num_qo_heads // num_kv_heads
    
    # Expand KV for GQA: [kv_len, num_kv_heads, head_dim] -> [kv_len, num_qo_heads, head_dim]
    k_expanded = k.unsqueeze(2).expand(-1, -1, num_groups, -1).reshape(kv_len, num_qo_heads, head_dim)
    v_expanded = v.unsqueeze(2).expand(-1, -1, num_groups, -1).reshape(kv_len, num_qo_heads, head_dim)
    
    # Compute attention scores: q[h, d] @ k[l, h, d] -> [h, l]
    scale = 1.0 / math.sqrt(head_dim)
    
    # scores[h, l] = sum_d(q[h, d] * k[l, h, d])
    scores = torch.einsum("hd,lhd->hl", q, k_expanded) * scale
    
    # Softmax over KV length dimension
    attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    
    # Weighted sum: output[h, d] = sum_l(attn[h, l] * v[l, h, d])
    output = torch.einsum("hl,lhd->hd", attn_weights, v_expanded)
    
    return output
''',
        "description": f"Single decode attention with GQA: heads={num_qo_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}",
        "tags": ["attention", "decode", "gqa", "llm"],
    }


def create_silu_and_mul_definition(intermediate_size: int) -> Dict[str, Any]:
    """Create a definition for SiLU and Mul (gated MLP activation).
    
    Note: gate_up has shape [batch, 2 * intermediate_size] where the first half is gate
    and second half is up. Output has shape [batch, intermediate_size].
    """
    double_intermediate = intermediate_size * 2
    return {
        "name": f"silu_and_mul_i{intermediate_size}",
        "op_type": "activation",
        "axes": {
            "batch_size": {"type": "var"},
            "double_intermediate": {"type": "const", "value": double_intermediate},
            "intermediate_size": {"type": "const", "value": intermediate_size},
        },
        "inputs": {
            "gate_up": {"shape": ["batch_size", "double_intermediate"], "dtype": "bfloat16"},
        },
        "outputs": {
            "output": {"shape": ["batch_size", "intermediate_size"], "dtype": "bfloat16"},
        },
        "reference": '''
import torch
import torch.nn.functional as F

def run(gate_up):
    # gate_up has shape [batch, 2 * intermediate_size]
    # Split and apply SiLU to gate, then multiply with up
    intermediate_size = gate_up.shape[-1] // 2
    gate = gate_up[..., :intermediate_size]
    up = gate_up[..., intermediate_size:]
    return F.silu(gate) * up
''',
        "description": f"SiLU and Mul activation for gated MLP, intermediate_size={intermediate_size}",
        "tags": ["activation", "silu", "gated_mlp", "llm"],
    }


def create_sampling_definition(vocab_size: int) -> Dict[str, Any]:
    """Create a definition for top-k/top-p sampling.
    
    Note: Sampling outputs are random, so correctness is checked by verifying
    the output is within valid range [0, vocab_size).
    """
    return {
        "name": f"top_k_top_p_sampling_v{vocab_size}",
        "op_type": "sampling",
        "axes": {
            "batch_size": {"type": "var"},
            "vocab_size": {"type": "const", "value": vocab_size},
        },
        "inputs": {
            "probs": {"shape": ["batch_size", "vocab_size"], "dtype": "float32"},
            "top_k": {"shape": None, "dtype": "int32"},
            "top_p": {"shape": None, "dtype": "float32"},
        },
        "outputs": {
            "samples": {"shape": ["batch_size"], "dtype": "int32"},
        },
        "reference": '''
import torch

def run(probs, top_k, top_p):
    batch_size, vocab_size = probs.shape
    
    # Normalize input probs
    probs = probs / probs.sum(dim=-1, keepdim=True)
    
    # For reference, just sample from the distribution
    samples = torch.multinomial(probs, num_samples=1).squeeze(-1).int()
    
    return samples
''',
        "description": f"Top-k/Top-p sampling with vocab_size={vocab_size}",
        "tags": ["sampling", "top_k", "top_p", "llm"],
    }


# ============================================================================
# Solution Templates (using FlashInfer)
# ============================================================================

def create_flashinfer_solution(def_name: str, op_type: str) -> Dict[str, Any]:
    """Create a FlashInfer solution for a given definition."""
    
    solutions_by_op = {
        "rmsnorm": '''
import torch
import flashinfer

def run(hidden_states, weight):
    eps = 1e-6
    return flashinfer.rmsnorm(hidden_states, weight, eps)
''',
        "gemm": '''
import torch
import flashinfer

def run(input, weight):
    return flashinfer.linear(input, weight)
''',
        "embedding": '''
import torch
import flashinfer

def run(input_ids, weight):
    return flashinfer.embedding(input_ids, weight)
''',
        "rope": '''
import torch
import flashinfer

def run(q, k, pos_ids):
    # FlashInfer RoPE works inplace, so we need to clone first
    q_out = q.clone()
    k_out = k.clone()
    flashinfer.apply_rope_pos_ids_inplace(q_out, k_out, pos_ids, interleave=False)
    return q_out, k_out
''',
        "gqa_ragged": '''
import torch
import flashinfer

def run(q, k, v):
    # Prefill attention (3D q: [qo_len, num_heads, head_dim])
    return flashinfer.single_prefill_with_kv_cache(q, k, v, causal=True, kv_layout="NHD")
''',
        "gqa_decode": '''
import torch
import flashinfer

def run(q, k, v):
    # Decode attention (2D q: [num_heads, head_dim])
    return flashinfer.single_decode_with_kv_cache(q, k, v, kv_layout="NHD")
''',
        "activation": '''
import torch
import flashinfer

def run(gate_up):
    return flashinfer.silu_and_mul(gate_up)
''',
        "sampling": '''
import torch
import flashinfer

def run(probs, top_k, top_p):
    return flashinfer.top_k_top_p_sampling_from_probs(probs, top_k, top_p)
''',
    }
    
    code = solutions_by_op.get(op_type, "# Not implemented")
    
    return {
        "name": f"{def_name}_flashinfer",
        "definition": def_name,
        "author": "flashinfer",
        "spec": {
            "language": "python",
            "target_hardware": ["gpu"],
            "entry_point": "main.py::run",
            "dependencies": ["flashinfer>=0.5.0", "torch>=2.0"],
        },
        "sources": [{"path": "main.py", "content": code}],
        "description": f"FlashInfer implementation for {def_name}",
    }


# ============================================================================
# Trace Generation
# ============================================================================

@dataclass
class LLMTraceCollector:
    """Collects trace data from LLM inference."""
    
    model_name: str
    config: Any
    output_path: Path
    definitions: Dict[str, Dict] = field(default_factory=dict)
    solutions: Dict[str, Dict] = field(default_factory=dict)
    workloads: List[Dict] = field(default_factory=list)
    
    def add_definition(self, definition: Dict):
        """Add a definition if not already present."""
        name = definition["name"]
        if name not in self.definitions:
            self.definitions[name] = definition
            # Also create the FlashInfer solution
            self.solutions[name] = create_flashinfer_solution(name, definition["op_type"])
    
    def add_workload(self, def_name: str, axes: Dict[str, int], inputs: Dict[str, Any]):
        """Add a workload trace."""
        workload = {
            "definition": def_name,
            "workload": {
                "axes": axes,
                "inputs": {k: {"type": "random"} for k in inputs.keys()},
                "uuid": str(uuid.uuid4())[:8],
            },
            "solution": None,
            "evaluation": None,
        }
        self.workloads.append(workload)
    
    def generate_from_config(self):
        """Generate definitions based on model config."""
        config = self.config
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = hidden_size // num_heads
        vocab_size = config.vocab_size
        intermediate_size = config.intermediate_size
        
        # RMSNorm
        self.add_definition(create_rmsnorm_definition(hidden_size))
        
        # Embedding
        self.add_definition(create_embedding_definition(vocab_size, hidden_size))
        
        # Attention projections (Q, K, V, O)
        self.add_definition(create_linear_definition(hidden_size, num_heads * head_dim, "q_proj"))
        self.add_definition(create_linear_definition(hidden_size, num_kv_heads * head_dim, "k_proj"))
        self.add_definition(create_linear_definition(hidden_size, num_kv_heads * head_dim, "v_proj"))
        self.add_definition(create_linear_definition(num_heads * head_dim, hidden_size, "o_proj"))
        
        # MLP projections
        self.add_definition(create_linear_definition(hidden_size, intermediate_size, "gate_proj"))
        self.add_definition(create_linear_definition(hidden_size, intermediate_size, "up_proj"))
        self.add_definition(create_linear_definition(intermediate_size, hidden_size, "down_proj"))
        
        # LM head
        self.add_definition(create_linear_definition(hidden_size, vocab_size, "lm_head"))
        
        # RoPE
        self.add_definition(create_rope_definition(head_dim))
        
        # Attention
        self.add_definition(create_prefill_attention_definition(num_heads, num_kv_heads, head_dim))
        self.add_definition(create_decode_attention_definition(num_heads, num_kv_heads, head_dim))
        
        # SiLU and Mul (input is gate_up with shape [batch, 2*intermediate_size])
        self.add_definition(create_silu_and_mul_definition(intermediate_size))
        
        # Sampling
        self.add_definition(create_sampling_definition(vocab_size))
        
        print(f"Generated {len(self.definitions)} definitions")
    
    def add_workloads_for_sequence(self, seq_len: int, kv_len: int = 0):
        """Add workload traces for a given sequence length."""
        config = self.config
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = hidden_size // num_heads
        vocab_size = config.vocab_size
        intermediate_size = config.intermediate_size
        
        # RMSNorm workload
        rmsnorm_def = f"rmsnorm_h{hidden_size}"
        self.add_workload(rmsnorm_def, {"batch_size": seq_len}, {"hidden_states": None, "weight": None})
        
        # Embedding workload
        embedding_def = f"embedding_v{vocab_size}_h{hidden_size}"
        self.add_workload(embedding_def, {"seq_len": seq_len}, {"input_ids": None, "weight": None})
        
        # Linear projections
        for proj, in_f, out_f in [
            ("q_proj", hidden_size, num_heads * head_dim),
            ("k_proj", hidden_size, num_kv_heads * head_dim),
            ("v_proj", hidden_size, num_kv_heads * head_dim),
            ("o_proj", num_heads * head_dim, hidden_size),
            ("gate_proj", hidden_size, intermediate_size),
            ("up_proj", hidden_size, intermediate_size),
            ("down_proj", intermediate_size, hidden_size),
        ]:
            def_name = f"linear_i{in_f}_o{out_f}_{proj}"
            self.add_workload(def_name, {"batch_size": seq_len}, {"input": None, "weight": None})
        
        # LM head
        lm_head_def = f"linear_i{hidden_size}_o{vocab_size}_lm_head"
        self.add_workload(lm_head_def, {"batch_size": 1}, {"input": None, "weight": None})
        
        # RoPE
        rope_def = f"rope_d{head_dim}_half"
        self.add_workload(rope_def, {"total_tokens": seq_len, "num_heads": num_heads}, {"q": None, "k": None, "pos_ids": None})
        
        # Prefill attention (self-attention: qo_len == kv_len)
        prefill_def = f"single_prefill_h{num_heads}_kv{num_kv_heads}_d{head_dim}"
        self.add_workload(prefill_def, {"qo_len": seq_len, "kv_len": seq_len}, {"q": None, "k": None, "v": None})
        
        # Decode attention (if kv_len > 0)
        if kv_len > 0:
            decode_def = f"single_decode_h{num_heads}_kv{num_kv_heads}_d{head_dim}"
            self.add_workload(decode_def, {"kv_len": kv_len}, {"q": None, "k": None, "v": None})
        
        # SiLU and Mul
        silu_def = f"silu_and_mul_i{intermediate_size}"
        self.add_workload(silu_def, {"batch_size": seq_len}, {"gate_up": None})
        
        # Sampling
        sampling_def = f"top_k_top_p_sampling_v{vocab_size}"
        self.add_workload(sampling_def, {"batch_size": 1}, {"probs": None, "top_k": None, "top_p": None})
        
        print(f"Added workloads for seq_len={seq_len}, kv_len={kv_len}")
    
    def save(self):
        """Save all traces to disk in flashinfer-bench format."""
        output_path = self.output_path
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save definitions
        defs_path = output_path / "definitions"
        for op_type in set(d["op_type"] for d in self.definitions.values()):
            (defs_path / op_type).mkdir(parents=True, exist_ok=True)
        
        for name, definition in self.definitions.items():
            op_type = definition["op_type"]
            def_file = defs_path / op_type / f"{name}.json"
            with open(def_file, "w") as f:
                json.dump(definition, f, indent=2)
        
        print(f"Saved {len(self.definitions)} definitions to {defs_path}")
        
        # Save solutions
        sols_path = output_path / "solutions"
        for op_type in set(d["op_type"] for d in self.definitions.values()):
            (sols_path / op_type).mkdir(parents=True, exist_ok=True)
        
        for def_name, solution in self.solutions.items():
            op_type = self.definitions[def_name]["op_type"]
            sol_file = sols_path / op_type / f"{solution['name']}.json"
            with open(sol_file, "w") as f:
                json.dump(solution, f, indent=2)
        
        print(f"Saved {len(self.solutions)} solutions to {sols_path}")
        
        # Save workloads
        workloads_path = output_path / "workloads"
        workload_buckets: Dict[str, List[Dict]] = {}
        
        for workload in self.workloads:
            def_name = workload["definition"]
            op_type = self.definitions[def_name]["op_type"]
            bucket_key = f"{op_type}/{def_name}"
            if bucket_key not in workload_buckets:
                workload_buckets[bucket_key] = []
            workload_buckets[bucket_key].append(workload)
        
        for bucket_key, workloads in workload_buckets.items():
            wl_file = workloads_path / f"{bucket_key}.jsonl"
            wl_file.parent.mkdir(parents=True, exist_ok=True)
            with open(wl_file, "w") as f:
                for wl in workloads:
                    f.write(json.dumps(wl) + "\n")
        
        print(f"Saved {len(self.workloads)} workloads to {workloads_path}")
        
        # Save metadata
        metadata = {
            "model_name": self.model_name,
            "num_definitions": len(self.definitions),
            "num_solutions": len(self.solutions),
            "num_workloads": len(self.workloads),
            "config": {
                "hidden_size": self.config.hidden_size,
                "num_attention_heads": self.config.num_attention_heads,
                "num_key_value_heads": self.config.num_key_value_heads,
                "vocab_size": self.config.vocab_size,
                "intermediate_size": self.config.intermediate_size,
                "num_hidden_layers": self.config.num_hidden_layers,
            }
        }
        with open(output_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved metadata to {output_path / 'metadata.json'}")


def main():
    parser = argparse.ArgumentParser(description="Generate FlashInfer-Bench traces for LLM operators")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                       help="HuggingFace model name")
    parser.add_argument("--output", type=str, default="./llm_traces",
                       help="Output directory for traces")
    parser.add_argument("--seq-lengths", type=str, default="32,64,128,256,512,1024",
                       help="Comma-separated list of sequence lengths to generate workloads for")
    args = parser.parse_args()
    
    print(f"Loading config for {args.model}...")
    config = AutoConfig.from_pretrained(args.model)
    
    output_path = Path(args.output)
    collector = LLMTraceCollector(
        model_name=args.model,
        config=config,
        output_path=output_path,
    )
    
    # Generate definitions
    collector.generate_from_config()
    
    # Generate workloads for various sequence lengths
    seq_lengths = [int(s.strip()) for s in args.seq_lengths.split(",")]
    for seq_len in seq_lengths:
        # Prefill workload
        collector.add_workloads_for_sequence(seq_len, kv_len=0)
        # Decode workload (with KV cache from prefill)
        collector.add_workloads_for_sequence(1, kv_len=seq_len)
    
    # Save everything
    collector.save()
    
    print(f"\n✓ Trace generation complete!")
    print(f"  Output: {output_path}")
    print(f"  Definitions: {len(collector.definitions)}")
    print(f"  Solutions: {len(collector.solutions)}")
    print(f"  Workloads: {len(collector.workloads)}")


if __name__ == "__main__":
    main()

