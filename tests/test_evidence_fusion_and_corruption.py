import torch

from b2bnet.modules.evidence_baselines import EvidenceConcatBridge, EvidenceCrossAttentionBridge
from evaluate_stage2_fixed_corruption import corrupt


def _evidence():
    generator = torch.Generator().manual_seed(4)
    return {
        "drug_a": {
            "bias": torch.randn(5, 8, generator=generator),
            "coverage": torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0]),
            "target_supported": True,
        },
        "drug_b": {
            "bias": torch.randn(5, 8, generator=generator),
            "coverage": torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0]),
            "target_supported": True,
        },
    }


def test_standard_fusions_are_finite_and_attention_zero_is_exact():
    sample, evidence, drug = torch.randn(5, 8), torch.randn(5, 8), torch.randn(3, 8)
    coverage = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0])
    for module in (EvidenceConcatBridge(8, hidden=8), EvidenceCrossAttentionBridge(8, num_heads=2)):
        output, alpha = module(sample, evidence, drug, coverage)
        assert output.shape == sample.shape
        assert torch.isfinite(output).all()
        assert alpha is None
    attention = EvidenceCrossAttentionBridge(8, num_heads=2).eval()
    output, _ = attention(sample, evidence, drug, torch.zeros(5))
    assert torch.equal(output, sample)


def test_corruptions_are_deterministic_and_partial_shuffle_is_not_identity():
    evidence = _evidence()
    for mode in ("zero", "drug_shuffle", "removal", "pathway_shuffle", "noise"):
        first = corrupt(evidence, mode, 0.25, 17)
        second = corrupt(evidence, mode, 0.25, 17)
        for name in evidence:
            assert torch.equal(first[name]["bias"], second[name]["bias"])
            assert torch.equal(first[name]["coverage"], second[name]["coverage"])
    shuffled = corrupt(evidence, "pathway_shuffle", 0.25, 17)
    assert any(not torch.equal(shuffled[name]["bias"], evidence[name]["bias"])
               for name in evidence)
