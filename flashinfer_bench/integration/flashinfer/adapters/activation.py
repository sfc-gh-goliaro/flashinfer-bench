from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch

from flashinfer_bench.integration.patch_manager import PatchSpec
from flashinfer_bench.integration.utils import ArgBinder


def _silu_def_name(input_tensor):
    return f"silu_and_mul_d{input_tensor.shape[-1]}"


def _gelu_def_name(input_tensor):
    return f"gelu_and_mul_d{input_tensor.shape[-1]}"


def _gelu_tanh_def_name(input_tensor):
    return f"gelu_tanh_and_mul_d{input_tensor.shape[-1]}"


class ActivationAdapter:
    """Adapter for flashinfer.activation functions (SiLU, GELU)."""

    def targets(self) -> List[PatchSpec]:
        return [
            PatchSpec(
                path="flashinfer.activation.silu_and_mul",
                kind="function",
                name="silu_and_mul",
                ctx_key="activation_silu",
            ),
            PatchSpec(
                path="flashinfer.activation.gelu_and_mul",
                kind="function",
                name="gelu_and_mul",
                ctx_key="activation_gelu",
            ),
            PatchSpec(
                path="flashinfer.activation.gelu_tanh_and_mul",
                kind="function",
                name="gelu_tanh_and_mul",
                ctx_key="activation_gelu_tanh",
            ),
        ]

    def make_wrapper(self, spec: PatchSpec, orig: Callable[..., Any]) -> Callable[..., Any]:
        binder = ArgBinder.from_callable(orig)

        if spec.name == "silu_and_mul":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                input_tensor: torch.Tensor = bound["input"]

                def_name = _silu_def_name(input_tensor)

                rk: Dict[str, Any] = {
                    "input": input_tensor,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name == "gelu_and_mul":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                input_tensor: torch.Tensor = bound["input"]

                def_name = _gelu_def_name(input_tensor)

                rk: Dict[str, Any] = {
                    "input": input_tensor,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name == "gelu_tanh_and_mul":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                input_tensor: torch.Tensor = bound["input"]

                def_name = _gelu_tanh_def_name(input_tensor)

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

