from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch

from flashinfer_bench.integration.patch_manager import PatchSpec
from flashinfer_bench.integration.utils import ArgBinder


def _cutlass_moe_def_name(hidden_states, w1, w2, topk_weights, topk_ids):
    # hidden_states: [num_tokens, hidden_size]
    # w1: [num_experts, intermediate_size, hidden_size]
    # w2: [num_experts, hidden_size, intermediate_size]
    num_experts = w1.shape[0]
    hidden_size = hidden_states.shape[-1]
    intermediate_size = w1.shape[1]
    topk = topk_ids.shape[-1]
    return f"cutlass_moe_e{num_experts}_h{hidden_size}_i{intermediate_size}_k{topk}"


def _trtllm_fp8_moe_def_name(hidden_states, w1, w2, topk_weights, topk_ids):
    num_experts = w1.shape[0]
    hidden_size = hidden_states.shape[-1]
    intermediate_size = w1.shape[1]
    topk = topk_ids.shape[-1]
    return f"trtllm_fp8_moe_e{num_experts}_h{hidden_size}_i{intermediate_size}_k{topk}"


def _trtllm_fp4_moe_def_name(routing_logits, hidden_states, w1, w2):
    num_experts = w1.shape[0] if hasattr(w1, 'shape') else 8
    hidden_size = hidden_states.shape[-1]
    return f"trtllm_fp4_moe_e{num_experts}_h{hidden_size}"


class FusedMoEAdapter:
    """Adapter for flashinfer.fused_moe functions."""

    def targets(self) -> List[PatchSpec]:
        return [
            PatchSpec(
                path="flashinfer.fused_moe.cutlass_fused_moe",
                kind="function",
                name="cutlass_fused_moe",
                ctx_key="fused_moe_cutlass",
            ),
            PatchSpec(
                path="flashinfer.fused_moe.trtllm_fp8_block_scale_moe",
                kind="function",
                name="trtllm_fp8_block_scale_moe",
                ctx_key="fused_moe_fp8_block",
            ),
            PatchSpec(
                path="flashinfer.fused_moe.trtllm_fp8_per_tensor_scale_moe",
                kind="function",
                name="trtllm_fp8_per_tensor_scale_moe",
                ctx_key="fused_moe_fp8_tensor",
            ),
            PatchSpec(
                path="flashinfer.fused_moe.trtllm_fp4_block_scale_moe",
                kind="function",
                name="trtllm_fp4_block_scale_moe",
                ctx_key="fused_moe_fp4",
            ),
        ]

    def make_wrapper(self, spec: PatchSpec, orig: Callable[..., Any]) -> Callable[..., Any]:
        binder = ArgBinder.from_callable(orig)

        if spec.name == "cutlass_fused_moe":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                hidden_states: torch.Tensor = bound["hidden_states"]
                w1: torch.Tensor = bound["w1"]
                w2: torch.Tensor = bound["w2"]
                topk_weights: torch.Tensor = bound["topk_weights"]
                topk_ids: torch.Tensor = bound["topk_ids"]

                def_name = _cutlass_moe_def_name(hidden_states, w1, w2, topk_weights, topk_ids)

                rk: Dict[str, Any] = {
                    "hidden_states": hidden_states,
                    "w1": w1,
                    "w2": w2,
                    "topk_weights": topk_weights,
                    "topk_ids": topk_ids,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name in ("trtllm_fp8_block_scale_moe", "trtllm_fp8_per_tensor_scale_moe"):
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                hidden_states: torch.Tensor = bound.get("hidden_states", bound.get("x"))
                w1 = bound.get("w1", bound.get("w13"))
                w2 = bound.get("w2")
                topk_weights = bound.get("topk_weights", bound.get("gating_output"))
                topk_ids = bound.get("topk_ids")

                if hidden_states is None or w1 is None:
                    return orig(*args, **kwargs)

                def_name = _trtllm_fp8_moe_def_name(hidden_states, w1, w2, topk_weights, topk_ids)

                rk: Dict[str, Any] = {
                    "hidden_states": hidden_states,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name == "trtllm_fp4_block_scale_moe":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                routing_logits = bound.get("routing_logits")
                hidden_states = bound.get("hidden_states", bound.get("x"))
                w1 = bound.get("w1", bound.get("w13"))
                w2 = bound.get("w2")

                if hidden_states is None:
                    return orig(*args, **kwargs)

                def_name = _trtllm_fp4_moe_def_name(routing_logits, hidden_states, w1, w2)

                rk: Dict[str, Any] = {
                    "hidden_states": hidden_states,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        else:
            return orig

