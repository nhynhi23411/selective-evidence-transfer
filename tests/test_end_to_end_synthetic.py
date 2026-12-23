"""End-to-end smoke test: exercises every tier of B2B-Net on tiny synthetic
data with dependency-light HashProjectionEncoder stand-ins (no GPU, no
internet, no real BindingDB/DepMap/TCGA needed). This does NOT validate
biological/scientific correctness -- it validates that the architecture
described in the proposal is wired correctly end-to-end (shapes, losses
finite, gradients flow, staged freeze/train works as specified).

Run: python tests/test_end_to_end_synthetic.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from b2bnet.data.overlap_analysis import build_report
from b2bnet.data.tier2_dataset import make_synthetic_tier2
from b2bnet.data.tier3_dataset import make_synthetic_tier3
from b2bnet.eval.interpretability import random_baseline_recall_at_k, recall_at_k_binding_site
from b2bnet.eval.metrics import auc_aupr
from b2bnet.eval.significance import compare_methods
from b2bnet.modules.brics_decompose import brics_decompose
from b2bnet.modules.encoders import HashProjectionEncoder
from b2bnet.modules.gene_enrich import cluster_genes_offline, pathway_cluster_features
from b2bnet.models.b2bnet import make_bridge
from b2bnet.models.tier1_model import MODALITIES, Tier1Model
from b2bnet.models.tier2_model import DeepSADRCore, tier2_loss
from b2bnet.models.tier3_model import PatientFineTuneModel, tier3_loss

NODE_DIM = 32


def build_tier1_model() -> Tier1Model:
    encoders = {m: HashProjectionEncoder(out_dim=64) for m in MODALITIES}
    return Tier1Model(encoders, shared_dim=NODE_DIM, use_modality_dropout=True)


def test_tier1_pretraining_step():
    from b2bnet.data.tier1_dataset import collate_tier1, make_synthetic_tier1

    model = build_tier1_model()
    ds = make_synthetic_tier1(n=8)
    batch, ic50_labels = collate_tier1([ds[i] for i in range(len(ds))])

    losses = model.compute_losses(batch, ic50_labels)
    total = losses["total"]
    assert torch.isfinite(total), f"Tier-1 total loss not finite: {total}"
    total.backward()
    grad_found = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projectors.parameters())
    assert grad_found, "no gradient reached the Tier-1 projectors"
    print(f"[tier1] total={total.item():.4f} l_vol={losses['l_vol'].item():.4f} "
          f"l_bi={losses['l_bi'].item():.4f} l_ic50={losses['l_ic50'].item():.4f} "
          f"dropped={losses['dropped_modality']}")


def test_fragment_and_domain_embeddings():
    model = build_tier1_model()
    frags = model.encode_drug_fragments("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    assert frags.dim() == 2 and frags.size(1) == NODE_DIM and frags.size(0) >= 1
    domains = model.encode_protein_domains("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ",
                                            domain_regions=[(0, 20), (20, 40), (40, 57)])
    assert domains.shape == (3, NODE_DIM)
    print(f"[tier1] {frags.size(0)} BRICS fragments, {domains.size(0)} protein domains -- shapes OK")


def test_bridge_variants():
    from b2bnet.modules.bridge import build_pathway_index

    num_pathways = 5
    z_target = torch.randn(12, NODE_DIM)
    protein_ids = [f"P{i}" for i in range(12)]
    protein_to_pathways = {pid: [i % num_pathways] for i, pid in enumerate(protein_ids)}
    idx = build_pathway_index(protein_ids, protein_to_pathways, num_pathways)

    bridge_mean = make_bridge(NODE_DIM, num_pathways, "bridge_mean")
    out_mean = bridge_mean(z_target, idx)
    assert out_mean.shape == (num_pathways, NODE_DIM)

    bridge_attn = make_bridge(NODE_DIM, num_pathways, "bridge_attention")
    out_attn = bridge_attn(z_target, idx)
    assert out_attn.shape == (num_pathways, NODE_DIM)
    print("[bridge] mean and attention variants both produce (num_pathways, dim) -- OK")


def _gene_expr_to_pathway_feats(gene_expr: dict, gene_to_pathway_idx: dict, num_pathways: int) -> torch.Tensor:
    feats = np.zeros(num_pathways, dtype=np.float32)
    counts = np.zeros(num_pathways, dtype=np.float32)
    for gene, val in gene_expr.items():
        k = gene_to_pathway_idx.get(gene)
        if k is not None:
            feats[k] += val
            counts[k] += 1
    feats = feats / np.clip(counts, 1, None)
    return torch.tensor(feats, dtype=torch.float32).unsqueeze(-1).expand(-1, NODE_DIM).clone() * 0 + \
        torch.randn(num_pathways, NODE_DIM) * 0.1 + torch.tensor(feats, dtype=torch.float32).unsqueeze(-1)


def test_gene_enrich_offline_fallback():
    genes = [f"GENE{i}" for i in range(30)]
    expr_matrix = np.random.randn(10, 30)  # 10 synthetic samples x 30 genes
    clusters = cluster_genes_offline(expr_matrix, genes, num_clusters=5)
    assert len(clusters) == 5
    sample_expr = {g: float(np.random.randn()) for g in genes}
    feats = pathway_cluster_features(sample_expr, clusters)
    assert feats.shape == (5,)
    print(f"[gene_enrich] offline clustering -> {len(clusters)} pseudo-pathways, feature vec shape {feats.shape}")


def test_tier2_and_tier3_pipeline():
    num_pathways = 6
    ds2 = make_synthetic_tier2(n=6, num_genes=20)
    gene_ids = list(ds2.examples[0].gene_expr.keys())
    gene_to_pathway_idx = {g: i % num_pathways for i, g in enumerate(gene_ids)}

    core = DeepSADRCore(node_dim=NODE_DIM, hidden_dim=32, latent_dim=NODE_DIM, threshold=0.0)

    def make_features(smiles: str, gene_expr: dict):
        n_frags = max(1, len(brics_decompose(smiles)))
        drug_feats = torch.randn(n_frags, NODE_DIM, requires_grad=False)  # stand-in for BRIDGE/Tier-1 output
        gene_feats = _gene_expr_to_pathway_feats(gene_expr, gene_to_pathway_idx, num_pathways)
        return drug_feats, gene_feats

    drug_list, gene_list, targets = [], [], []
    for ex in ds2.examples:
        d, g = make_features(ex.drug_smiles, ex.gene_expr)
        drug_list.append(d)
        gene_list.append(g)
        targets.append(ex.response)
    targets = torch.tensor(targets, dtype=torch.float32)

    pred, kl, _ = core.forward_batch(drug_list, gene_list)
    assert pred.shape == targets.shape
    loss2 = tier2_loss(pred, targets, kl)
    assert torch.isfinite(loss2)
    loss2.backward()
    print(f"[tier2] L_T2={loss2.item():.4f} (mse-kl), pred shape {tuple(pred.shape)} -- backward OK")

    # ---- Tier 3: freeze core, fine-tune AR + new predictor -----------------
    core_frozen = DeepSADRCore(node_dim=NODE_DIM, hidden_dim=32, latent_dim=NODE_DIM, threshold=0.0)
    core_frozen.load_state_dict(core.state_dict())
    ft_model = PatientFineTuneModel(core_frozen)

    n_frozen_params = sum(p.numel() for p in ft_model.interaction.parameters()) + \
        sum(p.numel() for p in ft_model.frozen_readout.parameters())
    n_trainable_params = sum(p.numel() for p in ft_model.parameters() if p.requires_grad)
    assert not any(p.requires_grad for p in ft_model.interaction.parameters()), "Tier-2 interaction must be frozen"
    assert not any(p.requires_grad for p in ft_model.frozen_readout.parameters()), "frozen AR copy must stay frozen"
    assert any(p.requires_grad for p in ft_model.trainable_readout.parameters()), "trainable AR must require grad"

    ds3 = make_synthetic_tier3(n=8, num_genes=20)
    drug_list3, gene_list3, targets3 = [], [], []
    for ex in ds3.examples:
        d, g = make_features(ex.drug_smiles, ex.gene_expr)
        drug_list3.append(d)
        gene_list3.append(g)
        targets3.append(ex.response)
    targets3 = torch.tensor(targets3, dtype=torch.float32)

    pred3 = ft_model.forward_batch(drug_list3, gene_list3)
    assert pred3.shape == targets3.shape
    loss3 = tier3_loss(pred3, targets3)
    assert torch.isfinite(loss3)
    loss3.backward()
    assert ft_model.trainable_readout.out_ff.weight.grad is not None, "trainable AR did not receive gradient"
    assert ft_model.frozen_readout.out_ff.weight.grad is None, "frozen AR must NOT receive gradient"
    print(f"[tier3] L_T3={loss3.item():.4f}, frozen params={n_frozen_params}, "
          f"trainable params={n_trainable_params} -- freeze/train split verified")


def test_eval_utilities():
    y_true = [0, 1, 1, 0, 1, 0, 1, 1]
    y_score = [0.2, 0.8, 0.6, 0.3, 0.9, 0.1, 0.4, 0.7]
    m = auc_aupr(y_true, y_score)
    assert 0 <= m["auc"] <= 1 and 0 <= m["aupr"] <= 1

    rng = np.random.default_rng(0)
    scores_a = 0.80 + 0.02 * rng.standard_normal(12)
    scores_b = 0.78 + 0.02 * rng.standard_normal(12)
    result = compare_methods(scores_a.tolist(), scores_b.tolist())
    assert result.n_seeds == 12

    pairs = [(np.array([0.1, 0.7, 0.2]), 1), (np.array([0.5, 0.1, 0.4]), 0)]
    r_at_1 = recall_at_k_binding_site(pairs, k=1)
    baseline = random_baseline_recall_at_k([3, 3], k=1, n_trials=200)
    assert 0 <= r_at_1 <= 1 and 0 <= baseline <= 1
    print(f"[eval] auc={m['auc']:.3f} aupr={m['aupr']:.3f} sig-test n={result.n_seeds} "
          f"p={result.p_value:.3f} recall@1={r_at_1:.2f} vs random-baseline={baseline:.2f}")


def test_overlap_analysis():
    target_drug_smiles = {"Temozolomide": "CN1C(=O)N2C=NC2=NN1C(=O)N", "MadeUpDrug": "CCCCCCCC"}
    bindingdb_smiles = ["CN1C(=O)N2C=NC2=NN1C(=O)N", "CCO", "c1ccccc1"]
    report = build_report(
        target_drug_smiles=target_drug_smiles,
        bindingdb_smiles=bindingdb_smiles,
        target_drug_proteins={"Temozolomide": ["P1"], "MadeUpDrug": ["P2"]},
        bindingdb_proteins={"P1"},
        protein_to_pathways={"P1": [0, 1]},
        deepsadr_drug_pathways={"Temozolomide": [1]},
    )
    assert report.n_drug_hits == 1
    assert report.protein_pathway_pairs == 1
    print(f"[overlap] {report.recommendation}")


def main():
    tests = [
        test_tier1_pretraining_step,
        test_fragment_and_domain_embeddings,
        test_bridge_variants,
        test_gene_enrich_offline_fallback,
        test_tier2_and_tier3_pipeline,
        test_eval_utilities,
        test_overlap_analysis,
    ]
    for t in tests:
        t()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
