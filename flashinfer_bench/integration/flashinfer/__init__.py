from __future__ import annotations

from flashinfer_bench.integration.patch_manager import get_manager

from .adapters.gqa_paged_decode import GQAPagedDecodeAdapter
from .adapters.gqa_paged_prefill import GQAPagedPrefillAdapter
from .adapters.mla_paged import MLAPagedAdapter
from .adapters.ragged_prefill import RaggedPrefillAdapter
from .adapters.rmsnorm import RMSNormAdapter
from .adapters.sampling import SamplingAdapter
from .adapters.activation import ActivationAdapter
from .adapters.rope import RoPEAdapter
from .adapters.fused_moe import FusedMoEAdapter
from .adapters.gemm import GEMMAdapter
from .adapters.comm import CommAdapter, MnnvlMoEAdapter


def install_flashinfer_integrations() -> None:
    """
    Install patches for a set of adapters. If a target does not exist in
    the current environment, skip silently. Idempotent.
    """
    import os
    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"[FLASHINFER-BENCH] Installing flashinfer integrations in PID={os.getpid()}...")
    mgr = get_manager()

    adapters = [
        # Attention adapters
        GQAPagedPrefillAdapter(),
        RaggedPrefillAdapter(),
        GQAPagedDecodeAdapter(),
        MLAPagedAdapter(),
        # Normalization
        RMSNormAdapter(),
        # Sampling
        SamplingAdapter(),
        # Activations
        ActivationAdapter(),
        # RoPE
        RoPEAdapter(),
        # MoE/GEMM
        FusedMoEAdapter(),
        GEMMAdapter(),
        # Communication
        CommAdapter(),
        MnnvlMoEAdapter(),
    ]

    for adp in adapters:
        try:
            targets = adp.targets()
        except Exception as e:
            logger.warning(f"[FLASHINFER-BENCH] Failed to get targets for {adp.__class__.__name__}: {e}")
            continue
        for spec in targets:
            logger.info(f"[FLASHINFER-BENCH] Patching {spec.path} ({spec.kind})")
            success = mgr.patch(spec, adp.make_wrapper)
            logger.info(f"[FLASHINFER-BENCH] Patch {'SUCCESS' if success else 'FAILED'} for {spec.path}")


__all__ = ["install_flashinfer_integrations"]
