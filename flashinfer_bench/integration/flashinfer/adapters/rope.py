from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch

from flashinfer_bench.integration.patch_manager import PatchSpec
from flashinfer_bench.integration.utils import ArgBinder


def _rope_def_name(q, cos_cache, interleave):
    head_dim = q.shape[-1]
    interleave_str = "_interleave" if interleave else ""
    return f"rope_inplace_h{head_dim}{interleave_str}"


class RoPEAdapter:
    """Adapter for flashinfer.rope functions."""

    def targets(self) -> List[PatchSpec]:
        return [
            PatchSpec(
                path="flashinfer.rope.apply_rope_with_cos_sin_cache_inplace",
                kind="function",
                name="apply_rope_with_cos_sin_cache_inplace",
                ctx_key="rope_inplace",
            ),
        ]

    def make_wrapper(self, spec: PatchSpec, orig: Callable[..., Any]) -> Callable[..., Any]:
        binder = ArgBinder.from_callable(orig)

        def wrapper(*args, **kwargs):
            bound = binder.bind(args, kwargs)
            q: torch.Tensor = bound["q"]
            k: torch.Tensor = bound["k"]
            cos_cache: torch.Tensor = bound["cos_cache"]
            sin_cache: torch.Tensor = bound["sin_cache"]
            pos_ids: torch.Tensor = bound["pos_ids"]
            interleave: bool = bool(bound.get("interleave", False))

            def_name = _rope_def_name(q, cos_cache, interleave)

            rk: Dict[str, Any] = {
                "q": q,
                "k": k,
                "cos_cache": cos_cache,
                "sin_cache": sin_cache,
                "pos_ids": pos_ids,
                "interleave": interleave,
            }

            def _fb(**_rk):
                return orig(*args, **kwargs)

            from flashinfer_bench.apply import apply
            ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
            return ret

        return wrapper

