"""Deterministic negative controls for evidence-gated transfer experiments."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch


_COVERAGE_MODES = {"observed", "ones", "shuffled", "random"}
_EVIDENCE_MODES = {"observed", "zero", "pathway_shuffle", "gaussian_noise", "dropout"}


def prepare_coverage_ablation(
    observed: torch.Tensor, mode: str = "observed", seed: int = 0,
    severity: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Create a fixed coverage control without touching global RNG state."""
    if mode not in _COVERAGE_MODES:
        raise ValueError(f"unknown coverage mode {mode!r}; expected one of {sorted(_COVERAGE_MODES)}")
    if not 0.0 <= severity <= 1.0:
        raise ValueError("coverage corruption severity must be in [0, 1]")
    observed = observed.detach()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if mode == "observed":
        result = observed.clone()
        metadata: Dict[str, Any] = {"mode": mode, "seed": seed, "severity": 0.0}
    elif mode == "ones":
        result = torch.ones_like(observed)
        metadata = {"mode": mode, "seed": seed, "severity": severity}
    elif mode == "shuffled":
        permutation = torch.randperm(observed.numel(), generator=generator)
        result = observed.cpu()[permutation].to(observed.device)
        metadata = {"mode": mode, "seed": seed, "severity": severity, "permutation": permutation}
    else:
        result = torch.rand(observed.shape, generator=generator, dtype=observed.dtype).to(observed.device)
        metadata = {"mode": mode, "seed": seed, "severity": severity}
    if mode != "observed":
        result = observed * (1.0 - severity) + result * severity
    return result, metadata


def prepare_evidence_ablation(
    evidence: torch.Tensor, mode: str = "observed", seed: int = 0,
    severity: float = 1.0,
) -> Dict[str, Any]:
    """Prepare a reusable transform for every recomputed BRIDGE output."""
    if mode not in _EVIDENCE_MODES:
        raise ValueError(f"unknown evidence mode {mode!r}; expected one of {sorted(_EVIDENCE_MODES)}")
    if not 0.0 <= severity <= 1.0:
        raise ValueError("evidence corruption severity must be in [0, 1]")
    state: Dict[str, Any] = {
        "mode": mode,
        "seed": seed,
        "severity": 0.0 if mode == "observed" else severity,
    }
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if mode == "pathway_shuffle":
        state["permutation"] = torch.randperm(evidence.size(0), generator=generator)
    elif mode == "gaussian_noise":
        source = evidence.detach().cpu()
        scale = float(source.std(unbiased=False).clamp_min(1e-8))
        center = float(source.mean())
        state["noise"] = (torch.randn(source.shape, generator=generator, dtype=source.dtype) * scale + center)
        state["source_mean"] = center
        state["source_std"] = scale
    elif mode == "dropout":
        state["keep_mask"] = (
            torch.rand((evidence.size(0), 1), generator=generator) >= severity
        ).to(evidence.dtype)
    return state


def apply_evidence_ablation(evidence: torch.Tensor, state: Dict[str, Any]) -> torch.Tensor:
    """Apply a prepared evidence control while preserving gradients when meaningful."""
    mode = state["mode"]
    severity = float(state.get("severity", 1.0))
    if mode == "observed":
        return evidence
    if mode == "zero":
        return evidence * 0.0
    if mode == "pathway_shuffle":
        corrupted = evidence[state["permutation"].to(evidence.device)]
        return evidence * (1.0 - severity) + corrupted * severity
    if mode == "gaussian_noise":
        corrupted = state["noise"].to(device=evidence.device, dtype=evidence.dtype)
        return evidence * (1.0 - severity) + corrupted * severity
    if mode == "dropout":
        mask = state["keep_mask"].to(device=evidence.device, dtype=evidence.dtype)
        return evidence * mask
    raise ValueError(f"unsupported prepared evidence mode {mode!r}")
