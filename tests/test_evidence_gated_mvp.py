from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2bnet.data.tier3_dataset import PatientDataset, Tier3Example
from b2bnet.modules.bridge import Bridge
from b2bnet.modules.evidence_gate import EvidenceGatedBridge
from b2bnet.models.tier2_model import DeepSADRCore
from b2bnet.models.tier3_model import PatientFineTuneModel


def test_bridge_and_gate_receive_gradients():
    torch.manual_seed(0)
    dim, pathways = 16, 5
    bridge = Bridge(dim, pathways, variant="attention")
    gate = EvidenceGatedBridge(dim, hidden=32, dropout=0.0)
    z_target = torch.randn(12, dim)
    membership = [[0, 5], [1, 6], [2, 7], [3, 8], []]
    evidence = bridge(z_target, membership)
    sample = torch.randn(pathways, dim)
    drug = torch.randn(3, dim)
    coverage = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
    out, alpha = gate(sample, evidence, drug, coverage)
    out.square().mean().backward()
    assert bridge.pma.seeds.grad is not None and bridge.pma.seeds.grad.abs().sum() > 0
    assert gate.gate[-1].bias.grad is not None and gate.gate[-1].bias.grad.abs().sum() > 0
    assert gate.evidence_proj.weight.grad is not None and gate.evidence_proj.weight.grad.abs().sum() > 0
    assert alpha[-1].item() == 0.0


def test_drug_label_stratified_split_keeps_both_labels():
    examples = []
    for drug in ("A", "B"):
        for label in (0.0, 1.0):
            for i in range(6):
                examples.append(Tier3Example("CCO", {"G": float(i)}, label, drug_name=drug,
                                             patient_id=f"{drug}-{label}-{i}"))
    train, test = PatientDataset(examples=examples).split_train_test(0.7, seed=0, stratify_by_drug=True)
    for drug in ("A", "B"):
        assert {int(x.response) for x in test.examples if x.drug_name == drug} == {0, 1}


def test_vectorized_variable_graph_batch_backward():
    torch.manual_seed(0)
    core = DeepSADRCore(node_dim=16, hidden_dim=16, latent_dim=16, threshold=0.3,
                        ar_encoder_layers=1, ar_decoder_sabs=1, dropout=0.0)
    drugs = [torch.randn(1, 16), torch.randn(3, 16), torch.randn(2, 16)]
    genes = [torch.randn(5, 16), torch.randn(5, 16), torch.randn(5, 16)]
    pred, kl, _ = core.forward_batch(drugs, genes)
    assert pred.shape == (3,) and torch.isfinite(pred).all() and torch.isfinite(kl)
    (pred.square().mean() + 0.001 * kl).backward()
    assert core.interaction.bilinear.W.grad is not None
    ft = PatientFineTuneModel(core, ar_encoder_layers=1, ar_decoder_sabs=1, dropout=0.0)
    pred3 = ft.forward_batch(drugs, genes)
    assert pred3.shape == (3,) and torch.isfinite(pred3).all()


if __name__ == "__main__":
    test_bridge_and_gate_receive_gradients()
    test_drug_label_stratified_split_keeps_both_labels()
    test_vectorized_variable_graph_batch_backward()
    print("EVIDENCE-GATED MVP TESTS PASSED")
