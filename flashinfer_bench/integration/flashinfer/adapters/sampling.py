from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch

from flashinfer_bench.integration.patch_manager import PatchSpec
from flashinfer_bench.integration.utils import ArgBinder


def _top_k_def_name(probs):
    return f"top_k_sampling_v{probs.shape[1]}"


def _top_p_def_name(probs):
    return f"top_p_sampling_v{probs.shape[1]}"


def _top_k_top_p_def_name(logits):
    return f"top_k_top_p_sampling_v{logits.shape[1]}"


class SamplingAdapter:
    """Adapter for flashinfer.sampling functions."""

    def targets(self) -> List[PatchSpec]:
        return [
            PatchSpec(
                path="flashinfer.sampling.top_k_sampling_from_probs",
                kind="function",
                name="top_k_sampling_from_probs",
                ctx_key="sampling_top_k",
            ),
            PatchSpec(
                path="flashinfer.sampling.top_p_sampling_from_probs",
                kind="function",
                name="top_p_sampling_from_probs",
                ctx_key="sampling_top_p",
            ),
            PatchSpec(
                path="flashinfer.sampling.top_k_top_p_sampling_from_logits",
                kind="function",
                name="top_k_top_p_sampling_from_logits",
                ctx_key="sampling_top_k_top_p",
            ),
        ]

    def make_wrapper(self, spec: PatchSpec, orig: Callable[..., Any]) -> Callable[..., Any]:
        binder = ArgBinder.from_callable(orig)

        if spec.name == "top_k_sampling_from_probs":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                probs: torch.Tensor = bound["probs"]

                def_name = _top_k_def_name(probs)

                rk: Dict[str, Any] = {
                    "probs": probs,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name == "top_p_sampling_from_probs":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                probs: torch.Tensor = bound["probs"]

                def_name = _top_p_def_name(probs)

                rk: Dict[str, Any] = {
                    "probs": probs,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        elif spec.name == "top_k_top_p_sampling_from_logits":
            def wrapper(*args, **kwargs):
                bound = binder.bind(args, kwargs)
                logits: torch.Tensor = bound["logits"]

                def_name = _top_k_top_p_def_name(logits)

                rk: Dict[str, Any] = {
                    "logits": logits,
                }

                def _fb(**_rk):
                    return orig(*args, **kwargs)

                from flashinfer_bench.apply import apply
                ret = apply(def_name, runtime_kwargs=rk, fallback=_fb)
                return ret

            return wrapper

        else:
            return orig
