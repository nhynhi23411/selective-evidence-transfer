"""Context-dependent evidence gate for the B2B-Net paper MVP.

The original prototype used a single, sample-independent BRIDGE(k) bias.  This
module makes the transfer decision conditional on (i) pathway activity in the
sample, (ii) the drug fragment set, (iii) the binding-derived evidence for the
pathway, and (iv) evidence coverage.  The gate is intentionally small so it
can be trained on the scarce Tier-2/Tier-3 labels without replacing the core
DeepSADR graph model.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EvidenceGatedBridge(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, dropout: float = 0.1,
                 safe_residual: bool = False, transfer_scale_init: float = 1.0,
                 density_normalization: str = "none",
                 lincs_dim: int | None = None):
        super().__init__()
        # sample, binding evidence, drug context, absolute disagreement, coverage
        self.gate = nn.Sequential(
            nn.Linear(dim * 4 + 1, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # A bias would make zero evidence produce a learned constant residual,
        # invalidating the zero-evidence negative control.
        self.evidence_proj = nn.Linear(dim, dim, bias=False)
        self.safe_residual = safe_residual
        if density_normalization not in {"none", "sqrt", "linear"}:
            raise ValueError(f"unknown evidence density normalization {density_normalization!r}")
        self.density_normalization = density_normalization
        if safe_residual:
            # beta=0 makes the initial forward exactly equal to the matched
            # no-evidence pathway representation. The model must earn any
            # departure from that baseline through Tier-2 gradients.
            self.transfer_scale = nn.Parameter(torch.tensor(float(transfer_scale_init)))
        else:
            self.register_parameter("transfer_scale", None)
        # Conservative initialization: begin close to the gene-only model and
        # earn the right to inject binding evidence during Tier-2 training.
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -2.0)

        # Optional second, independent evidence channel (e.g. LINCS L1000
        # transcriptional-perturbation evidence: one scalar magnitude per
        # pathway, a different kind of signal than the dense binding-evidence
        # embedding above, so it gets its own gate/projection rather than
        # being concatenated into evidence_features). Only created when
        # lincs_dim is given, so existing BindingDB-only checkpoints and
        # state_dicts are completely unaffected (opt-in, not a default).
        self.lincs_dim = lincs_dim
        if lincs_dim is not None:
            # sample, drug context, lincs scalar, lincs coverage
            self.lincs_gate = nn.Sequential(
                nn.Linear(dim * 2 + lincs_dim + 1, hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
            self.lincs_proj = nn.Linear(lincs_dim, dim, bias=False)
            nn.init.zeros_(self.lincs_gate[-1].weight)
            nn.init.constant_(self.lincs_gate[-1].bias, -2.0)
            if safe_residual:
                self.lincs_transfer_scale = nn.Parameter(torch.tensor(float(transfer_scale_init)))
            else:
                self.register_parameter("lincs_transfer_scale", None)

    def forward(
        self,
        sample_features: torch.Tensor,
        evidence_features: torch.Tensor,
        drug_features: torch.Tensor,
        coverage: torch.Tensor | None = None,
        reliability: torch.Tensor | None = None,
        lincs_evidence: torch.Tensor | None = None,
        lincs_coverage: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return gated pathway node features and per-pathway gate values.

        Shapes: sample/evidence ``(K,D)``, drug features ``(N,D)``;
        coverage is optional ``(K,)`` in [0,1]. ``lincs_evidence`` is an
        optional independent second evidence channel, shape ``(K,lincs_dim)``,
        with its own optional ``(K,)`` coverage; only used if this module was
        constructed with ``lincs_dim`` set.
        """
        if drug_features.ndim != 2 or drug_features.size(0) == 0:
            drug_context = sample_features.new_zeros(sample_features.size(0), sample_features.size(1))
        else:
            drug_context = drug_features.mean(dim=0, keepdim=True).expand(sample_features.size(0), -1)
        if coverage is None:
            coverage = sample_features.new_ones(sample_features.size(0), 1)
        else:
            coverage = coverage.to(sample_features).reshape(-1, 1).clamp(0.0, 1.0)
        x = torch.cat(
            [sample_features, evidence_features, drug_context,
             (sample_features - evidence_features).abs(), coverage], dim=-1
        )
        alpha = torch.sigmoid(self.gate(x))
        # Coverage is a reliability signal: no evidence should not inject a
        # learned arbitrary vector into the graph.
        alpha = alpha * coverage
        # Prevent broad evidence coverage from increasing the total residual
        # solely because more pathway slots are populated. This is computed
        # from availability only and never uses response outcomes.
        density = coverage.sum().clamp_min(1.0)
        if self.density_normalization == "sqrt":
            alpha = alpha / density.sqrt()
        elif self.density_normalization == "linear":
            alpha = alpha / density
        if reliability is not None:
            alpha = alpha * reliability.to(alpha).reshape(1, 1).clamp(0.0, 1.0)
        scale = self.transfer_scale if self.transfer_scale is not None else 1.0
        out = sample_features + scale * alpha * self.evidence_proj(evidence_features)

        if self.lincs_dim is not None and lincs_evidence is not None:
            if lincs_coverage is None:
                lincs_cov = sample_features.new_ones(sample_features.size(0), 1)
            else:
                lincs_cov = lincs_coverage.to(sample_features).reshape(-1, 1).clamp(0.0, 1.0)
            lincs_x = torch.cat(
                [sample_features, drug_context, lincs_evidence.reshape(sample_features.size(0), -1),
                 lincs_cov], dim=-1
            )
            lincs_alpha = torch.sigmoid(self.lincs_gate(lincs_x)) * lincs_cov
            lincs_scale = self.lincs_transfer_scale if self.lincs_transfer_scale is not None else 1.0
            out = out + lincs_scale * lincs_alpha * self.lincs_proj(lincs_evidence.reshape(sample_features.size(0), -1))
            # combined alpha reported for diagnostics: mean of the two gates
            alpha = (alpha + lincs_alpha) / 2.0

        return out, alpha.squeeze(-1)
