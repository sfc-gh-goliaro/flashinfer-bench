from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch

from flashinfer_bench.integration.patch_manager import PatchSpec
from flashinfer_bench.integration.utils import ArgBinder


def _allreduce_def_name(input_tensor):
    # input_tensor: [batch, hidden_size] or similar
    hidden_size = input_tensor.shape[-1]
    return f"allreduce_fusion_h{hidden_size}"


def _all2all_def_name(input_tensor, num_experts):
    hidden_size = input_tensor.shape[-1]
    return f"moe_all2all_h{hidden_size}_e{num_experts}"


class CommAdapter:
    """Adapter for flashinfer.comm functions (AllReduce, All2All)."""

    def targets(self) -> List[PatchSpec]:
        return [
            PatchSpec(
                path="flashinfer.comm.trtllm_allreduce_fusion",
                kind="function",
                name="trtllm_allreduce_fusion",
                ctx_key="comm_allreduce",
            ),
            PatchSpec(
                path="flashinfer.comm.trtllm_custom_all_reduce",
                kind="function",
                name="trtllm_custom_all_reduce",
                ctx_key="comm_custom_allreduce",
            ),
        ]

    def make_wrapper(self, spec: PatchSpec, orig: Callable[..., Any]) -> Callable[..., Any]:
        binder = ArgBinder.from_callable(orig)

        if spec.name in ("trtllm_allreduce_fusion", "trtllm_custom_all_reduce"):
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                input_tensor = bound.get("input", bound.get("x", bound.get("tensor")))

                if input_tensor is None:
                    return orig(*args, **kwargs)

                def_name = _allreduce_def_name(input_tensor)

                rk: Dict[str, Any] = {
                    "input": input_tensor,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        else:
            return orig


class MnnvlMoEAdapter:
    """Adapter for flashinfer MnnvlMoe All2All operations."""

    def targets(self) -> List[PatchSpec]:
        return [
            PatchSpec(
                path="flashinfer.comm.trtllm_alltoall.MnnvlMoe.dispatch",
                kind="method",
                name="mnnvl_moe_dispatch",
                ctx_key="moe_dispatch",
            ),
            PatchSpec(
                path="flashinfer.comm.trtllm_alltoall.MnnvlMoe.combine",
                kind="method",
                name="mnnvl_moe_combine",
                ctx_key="moe_combine",
            ),
        ]

    def make_wrapper(self, spec: PatchSpec, orig: Callable[..., Any]) -> Callable[..., Any]:
        binder = ArgBinder.from_callable(orig)

        if spec.name == "mnnvl_moe_dispatch":
            def wrapper(inst, *args, **kwargs):
                bound = binder.bind((inst, *args), kwargs)
                hidden_states = bound.get("hidden_states", bound.get("x"))

                if hidden_states is None:
                    return orig(inst, *args, **kwargs)

                hidden_size = hidden_states.shape[-1]
                def_name = f"mnnvl_moe_dispatch_h{hidden_size}"

                rk: Dict[str, Any] = {
                    "hidden_states": hidden_states,
                }

                def _fb(**_rk):
                    return orig(inst, *args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name == "mnnvl_moe_combine":
            def wrapper(inst, *args, **kwargs):
                bound = binder.bind((inst, *args), kwargs)
                hidden_states = bound.get("hidden_states", bound.get("x"))

                if hidden_states is None:
                    return orig(inst, *args, **kwargs)

                hidden_size = hidden_states.shape[-1]
                def_name = f"mnnvl_moe_combine_h{hidden_size}"

                rk: Dict[str, Any] = {
                    "hidden_states": hidden_states,
                }

                def _fb(**_rk):
                    return orig(inst, *args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        else:
            return orig

