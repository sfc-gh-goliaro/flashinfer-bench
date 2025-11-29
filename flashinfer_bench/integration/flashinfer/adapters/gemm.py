from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import torch

from flashinfer_bench.integration.patch_manager import PatchSpec
from flashinfer_bench.integration.utils import ArgBinder


def _mm_fp4_def_name(a, b):
    """FP4 matrix multiplication: a @ b.T"""
    m = a.shape[0]
    k = a.shape[1] * 2  # FP4 is packed, so actual K is 2x
    n = b.shape[0]
    return f"mm_fp4_m{m}_k{k}_n{n}"


def _bmm_fp8_def_name(A, B):
    """FP8 batched matrix multiplication."""
    if len(A.shape) == 3:
        batch, m, k = A.shape
        n = B.shape[2] if len(B.shape) == 3 else B.shape[1]
        return f"bmm_fp8_b{batch}_m{m}_k{k}_n{n}"
    else:
        m, k = A.shape
        n = B.shape[1] if len(B.shape) == 2 else B.shape[0]
        return f"mm_fp8_m{m}_k{k}_n{n}"


def _grouped_gemm_def_name(lhs, rhs, masked_m):
    """Grouped GEMM for MoE."""
    # lhs is a tuple of (data, scale)
    lhs_data = lhs[0] if isinstance(lhs, tuple) else lhs
    rhs_data = rhs[0] if isinstance(rhs, tuple) else rhs
    
    # Shape: [num_groups, M, K] or similar
    if len(lhs_data.shape) == 3:
        num_groups, m, k = lhs_data.shape
        n = rhs_data.shape[2] if len(rhs_data.shape) == 3 else rhs_data.shape[1]
    else:
        k = lhs_data.shape[-1]
        n = rhs_data.shape[-1] if len(rhs_data.shape) > 1 else rhs_data.shape[0]
        num_groups = masked_m.shape[0] if masked_m is not None else 1
    
    return f"grouped_gemm_g{num_groups}_k{k}_n{n}"


class GEMMAdapter:
    """Adapter for FlashInfer GEMM and matrix multiplication functions."""

    def targets(self) -> List[PatchSpec]:
        return [
            # FP4 matrix multiplication
            PatchSpec(
                path="flashinfer.mm_fp4",
                kind="function",
                name="mm_fp4",
                ctx_key="gemm_fp4",
            ),
            # FP8 batched matrix multiplication
            PatchSpec(
                path="flashinfer.bmm_fp8",
                kind="function",
                name="bmm_fp8",
                ctx_key="gemm_fp8",
            ),
            # Grouped GEMM for MoE (CUTEDSL)
            PatchSpec(
                path="flashinfer.cute_dsl.blockscaled_gemm.grouped_gemm_nt_masked",
                kind="function",
                name="grouped_gemm_nt_masked",
                ctx_key="gemm_grouped",
            ),
        ]

    def make_wrapper(self, spec: PatchSpec, orig: Callable[..., Any]) -> Callable[..., Any]:
        binder = ArgBinder.from_callable(orig)

        if spec.name == "mm_fp4":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                a: torch.Tensor = bound["a"]
                b: torch.Tensor = bound["b"]
                a_descale: torch.Tensor = bound["a_descale"]
                b_descale: torch.Tensor = bound["b_descale"]

                def_name = _mm_fp4_def_name(a, b)

                rk: Dict[str, Any] = {
                    "a": a,
                    "b": b,
                    "a_descale": a_descale,
                    "b_descale": b_descale,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name == "bmm_fp8":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                A: torch.Tensor = bound["A"]
                B: torch.Tensor = bound["B"]
                A_scale: torch.Tensor = bound["A_scale"]
                B_scale: torch.Tensor = bound["B_scale"]

                def_name = _bmm_fp8_def_name(A, B)

                rk: Dict[str, Any] = {
                    "A": A,
                    "B": B,
                    "A_scale": A_scale,
                    "B_scale": B_scale,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name == "grouped_gemm_nt_masked":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                lhs = bound["lhs"]  # Tuple of (data, scale)
                rhs = bound["rhs"]  # Tuple of (data, scale)
                out = bound.get("out")
                masked_m = bound.get("masked_m")

                def_name = _grouped_gemm_def_name(lhs, rhs, masked_m)

                # Extract tensors from tuples
                lhs_data = lhs[0] if isinstance(lhs, tuple) else lhs
                rhs_data = rhs[0] if isinstance(rhs, tuple) else rhs

                rk: Dict[str, Any] = {
                    "lhs": lhs_data,
                    "rhs": rhs_data,
                }
                if masked_m is not None:
                    rk["masked_m"] = masked_m

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        else:
            return orig
