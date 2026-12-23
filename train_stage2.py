"""Stage 2 training: Tier-2 cell-line response, node features initialized via
BRIDGE(.) from a Stage-1 checkpoint (de cuong Muc 5, Giai doan 2 / Muc 9
"MVP 2 tang" roadmap step). Also where the Muc 7.2 ablation table's node-init
variants (bridge_attention / bridge_mean / bridge_random / from_scratch) are
selected via configs/tier2.yaml -> node_init.variant.

Usage:
    python train_stage2.py --config configs/tier2.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml

from b2bnet.data.tier2_dataset import (
    CellLineDataset, make_synthetic_tier2, scaffold_manifest_fold_indices,
)
from b2bnet.models.b2bnet import make_bridge
from b2bnet.models.tier1_model import MODALITIES, Tier1Model
from b2bnet.models.tier2_model import DeepSADRCore, tier2_loss
from b2bnet.eval.metrics import auc_aupr
from b2bnet.modules.encoders import build_encoder
from b2bnet.modules.gene_enrich import cluster_genes_offline
from b2bnet.modules.gene_enrich import pathway_cluster_features
from b2bnet.modules.brics_decompose import brics_decompose
from b2bnet.modules.sub_extractor import GeneSubExtractor, TrainableFragmentEmbedding
from b2bnet.pipeline_utils import (
    make_drug_node_features, make_gene_node_features, precompute_bridge_bias,
    precompute_bridge_inputs, precompute_drug_conditioned_evidence,
    load_pretrained_drug_conditioned_evidence, load_lincs_evidence,
    select_drug_conditioned_evidence,
)
from b2bnet.modules.evidence_gate import EvidenceGatedBridge
from b2bnet.modules.evidence_baselines import EvidenceConcatBridge, EvidenceCrossAttentionBridge
from b2bnet.modules.evidence_reliability import EvidenceReliabilityEstimator
from b2bnet.modules.isolated_residual import (
    IsolatedEvidenceResidual, apply_isolated_residual,
)
from b2bnet.ablation import apply_evidence_ablation, prepare_coverage_ablation, prepare_evidence_ablation

_TOY_PROTEIN_AA = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWELVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"


def load_real_pathway_to_genes(path: Path) -> Dict[str, List[str]]:
    """data_real/gene_to_pathway_real.json, built by scripts/build_gene_to_pathway_real.py:
    real UniProt-GO cross-reference of every Tier-2 gene against DeepSADR's
    real 13 ENRICH() clusters -- same taxonomy the protein side uses, so
    BRIDGE(k) and gene-side pathway node k refer to the same real pathway.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    pathway_to_genes: Dict[str, List[str]] = {name: [] for name in data["cluster_names"]}
    for gene, clusters in data["gene_to_cluster"].items():
        for c in clusters:
            pathway_to_genes[c].append(gene)
    return pathway_to_genes


def load_real_bridge_protein_pool(path: Path):
    """data_real/bridge_protein_pool_real.json, built by
    scripts/build_bridge_protein_pool_real.py: real BindingDB protein
    accessions + real sequences + real GO-matched pathway indices, reusing
    the Stage-0 overlap findings instead of a toy protein stub.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    protein_ids = data["protein_ids"]
    protein_sequences = data["protein_sequences"]
    protein_domains = {pid: [] for pid in protein_ids}  # no residue-range domain annotation available; whole-sequence pooling
    protein_to_pathways = {pid: idxs for pid, idxs in data["protein_to_pathways"].items()}
    return protein_ids, protein_sequences, protein_domains, protein_to_pathways, data["cluster_names"]


def load_tier1_model(checkpoint_path: str, device: torch.device) -> Tier1Model:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt["config"]
    if cfg["encoder_kind"] == "hf":
        encoders = {m: build_encoder("hf", model_name=cfg["encoders_hf"][m]) for m in MODALITIES}
    else:
        encoders = {m: build_encoder("hash", out_dim=64) for m in MODALITIES}
    model = Tier1Model(encoders, shared_dim=cfg["shared_dim"], use_modality_dropout=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model.to(device)


def build_pathway_to_genes(gene_ids: List[str], num_pathways: int, expr_matrix: np.ndarray) -> Dict[str, List[str]]:
    """Real runs: replace with gene_enrich.enrich_pathways_gseapy(...) against
    a real KEGG/GO library, as Muc 4.3 specifies. Here (no real gene-set
    library on hand): offline KMeans fallback, see gene_enrich.py docstring.
    """
    return cluster_genes_offline(expr_matrix, gene_ids, num_clusters=num_pathways)


def stratified_train_test_indices(dataset: CellLineDataset, test_frac: float, seed: int):
    """Deterministic split within every (drug, response-label) stratum."""
    if not 0.0 < test_frac < 1.0:
        raise ValueError("train.eval_frac must be in (0, 1)")
    groups: Dict[tuple[str, int], List[int]] = {}
    for index, example in enumerate(dataset.examples):
        key = ((example.drug_name or example.drug_smiles).strip().casefold(), int(example.response))
        groups.setdefault(key, []).append(index)
    rng = random.Random(seed)
    train_indices, test_indices = [], []
    for key in sorted(groups):
        indices = groups[key]
        rng.shuffle(indices)
        if len(indices) < 2:
            train_indices.extend(indices)
            continue
        n_test = min(len(indices) - 1, max(1, round(len(indices) * test_frac)))
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])
    if not train_indices or not test_indices:
        raise ValueError("stratified Tier-2 split produced an empty train or test partition")
    return sorted(train_indices), sorted(test_indices)


def heldout_drug_train_test_indices(
    dataset: CellLineDataset, test_frac: float, seed: int,
    supported_drugs: set[str] | None = None,
):
    """Hold out entire drugs, stratifying only by evidence availability.

    No response outcome is used to select held-out drugs. Evidence-supported
    and unsupported names are sampled separately so every development split
    can diagnose transfer utility rather than accidentally containing no
    supported test drug.
    """
    if not 0.0 < test_frac < 1.0:
        raise ValueError("train.eval_frac must be in (0, 1)")
    names = sorted({
        (example.drug_name or example.drug_smiles).strip().casefold()
        for example in dataset.examples
    })
    supported_drugs = supported_drugs or set()
    strata = [
        [name for name in names if name in supported_drugs],
        [name for name in names if name not in supported_drugs],
    ]
    rng = random.Random(seed)
    heldout = set()
    for stratum in strata:
        if not stratum:
            continue
        rng.shuffle(stratum)
        n_test = min(len(stratum) - 1, max(1, round(len(stratum) * test_frac))) \
            if len(stratum) > 1 else 1
        heldout.update(stratum[:n_test])
    train_indices, test_indices = [], []
    for index, example in enumerate(dataset.examples):
        name = (example.drug_name or example.drug_smiles).strip().casefold()
        (test_indices if name in heldout else train_indices).append(index)
    if not train_indices or not test_indices:
        raise ValueError("held-out-drug split produced an empty train or test partition")
    train_names = {
        (dataset.examples[index].drug_name or dataset.examples[index].drug_smiles).strip().casefold()
        for index in train_indices
    }
    assert not (train_names & heldout)
    return sorted(train_indices), sorted(test_indices), sorted(heldout)


def heldout_drug_fold_indices(
    dataset: CellLineDataset, fold: int, n_folds: int, seed: int,
    supported_drugs: set[str] | None = None,
):
    """Deterministic drug-disjoint folds covering every drug exactly once."""
    if n_folds < 2 or not 0 <= fold < n_folds:
        raise ValueError("held-out-drug fold must satisfy 0 <= fold < n_folds and n_folds >= 2")
    names = sorted({
        (example.drug_name or example.drug_smiles).strip().casefold()
        for example in dataset.examples
    })
    supported_drugs = supported_drugs or set()
    strata = [
        [name for name in names if name in supported_drugs],
        [name for name in names if name not in supported_drugs],
    ]
    rng = random.Random(seed)
    fold_names = [set() for _ in range(n_folds)]
    for stratum in strata:
        rng.shuffle(stratum)
        for index, name in enumerate(stratum):
            fold_names[index % n_folds].add(name)
    heldout = fold_names[fold]
    train_indices, test_indices = [], []
    for index, example in enumerate(dataset.examples):
        name = (example.drug_name or example.drug_smiles).strip().casefold()
        (test_indices if name in heldout else train_indices).append(index)
    if not train_indices or not test_indices:
        raise ValueError("held-out-drug fold produced an empty partition")
    return sorted(train_indices), sorted(test_indices), sorted(heldout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tier2.yaml")
    parser.add_argument("--device", default=None, help="cuda | cpu; default: cuda if available")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_stage2] device={device}")

    random.seed(cfg["train"]["seed"])
    np.random.seed(cfg["train"]["seed"])
    torch.manual_seed(cfg["train"]["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["train"]["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)

    if cfg["data"]["csv_path"]:
        dataset = CellLineDataset(
            csv_path=cfg["data"]["csv_path"],
            max_rows=cfg["data"].get("max_rows"),
            exclude_drugs=cfg["data"].get("exclude_drugs"),
        )
        if cfg["data"].get("exclude_drugs"):
            print(f"[train_stage2] held-out drugs excluded from Tier-2: {cfg['data']['exclude_drugs']}; "
                  f"remaining rows={len(dataset)}")
    else:
        print("[train_stage2] data.csv_path is null -> using synthetic DepMap-shaped data "
              "(architecture/plumbing check only, NOT a real training run)")
        dataset = make_synthetic_tier2(
            n=cfg["data"]["synthetic_n"], num_genes=cfg["data"]["synthetic_num_genes"], seed=cfg["train"]["seed"]
        )

    node_dim = cfg["node_dim"]
    variant = cfg["node_init"]["variant"]
    num_pathways = cfg["node_init"]["num_pathways"]

    gene_ids = list(dataset.examples[0].gene_expr.keys())
    real_gene_pathway_path = Path("data_real/gene_to_pathway_real.json")
    if real_gene_pathway_path.exists():
        pathway_to_genes = load_real_pathway_to_genes(real_gene_pathway_path)
        print(f"[train_stage2] using REAL gene->pathway mapping ({len(pathway_to_genes)} DeepSADR pathway "
              f"clusters, UniProt GO cross-referenced) from {real_gene_pathway_path}")
        if len(pathway_to_genes) != num_pathways:
            print(f"[train_stage2] configs num_pathways={num_pathways} != {len(pathway_to_genes)} real clusters; "
                  f"overriding num_pathways to match the real taxonomy.")
            num_pathways = len(pathway_to_genes)
    else:
        expr_matrix = np.array([[ex.gene_expr[g] for g in gene_ids] for ex in dataset.examples])
        pathway_to_genes = build_pathway_to_genes(gene_ids, num_pathways, expr_matrix)
        print(f"[train_stage2] {real_gene_pathway_path} not found -- using offline KMeans pseudo-clusters "
              f"(run scripts/build_gene_to_pathway_real.py for the real taxonomy)")

    tier1_model, bridge, bridge_bias, bridge_inputs = None, None, None, None
    evidence_gate = None
    evidence_fusion = None
    reliability_estimator = None
    isolated_residual = None
    transfer_operator = cfg.get("transfer_operator", "gate")
    evidence_coverage = None
    evidence_ablation = None
    conditioned_evidence = None
    lincs_conditioned_evidence = None
    fragment_embedder = None
    if variant in ("from_scratch", "evidence_gated_matched"):
        fragment_embedder = TrainableFragmentEmbedding(node_dim).to(device)
    if variant in ("bridge_attention", "bridge_mean", "evidence_gated", "evidence_gated_matched"):
        tier1_ckpt = cfg["node_init"]["tier1_checkpoint"]
        if not Path(tier1_ckpt).exists():
            raise FileNotFoundError(
                f"{tier1_ckpt} not found -- run train_stage1.py first, or switch node_init.variant to "
                f"'bridge_random'/'from_scratch' to train Tier 2 without a Tier-1 checkpoint."
            )
        tier1_model = load_tier1_model(tier1_ckpt, device)
        # BRIDGE(.) consumes Tier-1 embeddings directly, so node_dim MUST equal
        # Tier-1's shared_dim -- derive it from the checkpoint rather than
        # trusting the yaml to have been kept in sync (a stale node_dim here
        # would silently corrupt every downstream shape).
        tier1_dim = tier1_model.shared_dim
        if tier1_dim != node_dim:
            print(f"[train_stage2] configs/tier2.yaml node_dim={node_dim} != Tier-1 shared_dim={tier1_dim}; "
                  f"overriding node_dim to {tier1_dim} to match the Tier-1 checkpoint.")
            node_dim = tier1_dim
        bridge = make_bridge(node_dim, num_pathways, variant).to(device)
        real_protein_pool_path = Path("data_real/bridge_protein_pool_real.json")
        if real_protein_pool_path.exists():
            toy_protein_ids, toy_sequences, toy_domains, toy_protein_to_pathways, real_cluster_names = \
                load_real_bridge_protein_pool(real_protein_pool_path)
            print(f"[train_stage2] using REAL BRIDGE protein pool ({len(toy_protein_ids)} real BindingDB "
                  f"proteins, real GO-matched pathways) from {real_protein_pool_path}")
            if real_cluster_names != list(pathway_to_genes.keys()):
                print("[train_stage2] WARNING: protein-pool cluster order differs from gene-side pathway_to_genes "
                      "order -- BRIDGE(k) may not line up with the correct gene-side pathway node. Check "
                      "data_real/gene_to_pathway_real.json and bridge_protein_pool_real.json were built from the "
                      "same deepsadr_pathway_clusters.csv ordering.")
        else:
            print(f"[train_stage2] {real_protein_pool_path} not found -- using a toy 12-protein stub "
                  f"(run scripts/build_bridge_protein_pool_real.py for real BindingDB protein evidence)")
            toy_protein_ids = [f"P{i}" for i in range(12)]
            toy_sequences = {pid: _TOY_PROTEIN_AA[: 60 + 5 * i] for i, pid in enumerate(toy_protein_ids)}
            toy_domains = {pid: [(0, 20), (20, 40)] for pid in toy_protein_ids}
            toy_protein_to_pathways = {pid: [i % num_pathways] for i, pid in enumerate(toy_protein_ids)}
        if variant in ("evidence_gated", "evidence_gated_matched"):
            ablation_seed = int(cfg["node_init"].get("ablation_seed", cfg["train"]["seed"]))
            evidence_mode = cfg["node_init"].get("evidence_mode", "observed")
            conditioned_path = cfg["node_init"].get("drug_conditioned_evidence_path")
            if conditioned_path:
                pretrained_path = cfg["node_init"].get("pretrained_pair_evidence_path")
                if pretrained_path:
                    conditioned_evidence = load_pretrained_drug_conditioned_evidence(
                        pretrained_path, num_pathways, node_dim, device,
                        mode=evidence_mode, seed=ablation_seed,
                    )
                else:
                    conditioned_evidence = precompute_drug_conditioned_evidence(
                        tier1_model, toy_protein_ids, toy_sequences, toy_domains,
                        conditioned_path, num_pathways, mode=evidence_mode, seed=ablation_seed,
                    )
                bridge_bias = torch.zeros(num_pathways, node_dim, device=device)
                evidence_coverage = torch.zeros(num_pathways, device=device)
                supported = sum(bool(item.get("target_supported", False)) for item in conditioned_evidence.values())
                evidence_ablation = {
                    "kind": "drug_conditioned",
                    "mode": evidence_mode,
                    "seed": ablation_seed,
                    "path": str(pretrained_path or conditioned_path),
                }
                print(f"[train_stage2] DRUG-CONDITIONED evidence mode={evidence_mode}; "
                      f"supported drugs={supported}/{len(conditioned_evidence)}; "
                      f"ablation_seed={ablation_seed}")
                lincs_path = cfg["node_init"].get("lincs_evidence_path")
                if lincs_path:
                    lincs_mode = cfg["node_init"].get("lincs_evidence_mode", "observed")
                    lincs_conditioned_evidence = load_lincs_evidence(
                        lincs_path, num_pathways, device, mode=lincs_mode,
                    )
                    lincs_supported = sum(
                        bool(item.get("target_supported", False))
                        for item in lincs_conditioned_evidence.values()
                    )
                    print(f"[train_stage2] LINCS evidence mode={lincs_mode}; "
                          f"supported drugs={lincs_supported}/{len(lincs_conditioned_evidence)}")
                    lincs_fallback = torch.zeros(num_pathways, 1, device=device)
                else:
                    lincs_conditioned_evidence = None
                    lincs_fallback = None
            else:
                bridge_inputs = precompute_bridge_inputs(
                    tier1_model, toy_protein_ids, toy_sequences, toy_domains, toy_protein_to_pathways, num_pathways
                )
                observed_coverage = torch.tensor([float(len(ids) > 0) for ids in bridge_inputs[1]], device=device)
                coverage_mode = cfg["node_init"].get("evidence_coverage", "observed")
                evidence_coverage, coverage_state = prepare_coverage_ablation(
                    observed_coverage, coverage_mode, ablation_seed,
                    float(cfg["node_init"].get("coverage_severity", 1.0)),
                )
                print(f"[train_stage2] evidence coverage mode={coverage_mode}; "
                      f"observed pathways={int(observed_coverage.sum())}/{num_pathways}")
                # Global-evidence legacy path: recompute trainable BRIDGE each batch.
                raw_bridge_bias = bridge(bridge_inputs[0], bridge_inputs[1])
                evidence_state = prepare_evidence_ablation(
                    raw_bridge_bias, evidence_mode, ablation_seed + 1009,
                    float(cfg["node_init"].get("evidence_severity", 1.0)),
                )
                bridge_bias = apply_evidence_ablation(raw_bridge_bias, evidence_state).detach()
                evidence_ablation = {"coverage": coverage_state, "evidence": evidence_state}
                print(f"[train_stage2] evidence mode={evidence_mode}; "
                      f"severity={evidence_state['severity']}; ablation_seed={ablation_seed}")
            if transfer_operator == "gate":
                evidence_gate = EvidenceGatedBridge(
                    node_dim,
                    hidden=cfg.get("gate_hidden_dim", 128),
                    dropout=cfg["dropout"],
                    safe_residual=cfg.get("safe_residual", False),
                    transfer_scale_init=cfg.get("transfer_scale_init", 1.0),
                    density_normalization=cfg.get("evidence_density_normalization", "none"),
                    lincs_dim=1 if lincs_conditioned_evidence is not None else None,
                ).to(device)
                if cfg.get("evidence_reliability_mode", "none") == "corruption_classifier":
                    reliability_estimator = EvidenceReliabilityEstimator(
                        node_dim, num_pathways,
                        hidden=cfg.get("reliability_hidden_dim", 32), dropout=cfg["dropout"],
                    ).to(device)
            elif transfer_operator == "static":
                pass
            elif transfer_operator == "concat":
                evidence_fusion = EvidenceConcatBridge(
                    node_dim, hidden=cfg.get("fusion_hidden_dim", 128), dropout=cfg["dropout"],
                ).to(device)
            elif transfer_operator == "attention":
                evidence_fusion = EvidenceCrossAttentionBridge(
                    node_dim, num_heads=cfg.get("attention_heads", 4), dropout=cfg["dropout"],
                ).to(device)
            elif transfer_operator == "isolated_residual":
                # The evidence adapter is intentionally created only after the
                # zero-evidence base finishes training. This keeps stage one
                # free from both evidence gradients and adapter RNG effects.
                pass
            else:
                raise ValueError(f"unknown transfer_operator {transfer_operator!r}")
            print(f"[train_stage2] transfer operator={transfer_operator}")
            cfg["node_init"]["freeze_bridge_output"] = conditioned_evidence is not None
        else:
            bridge_bias = precompute_bridge_bias(
                tier1_model, bridge, toy_protein_ids, toy_sequences, toy_domains, toy_protein_to_pathways, num_pathways
            ).detach()

    gse = GeneSubExtractor(in_dim=1, dim=node_dim).to(device)
    if bridge_bias is None:
        bridge_bias = torch.zeros(num_pathways, node_dim, device=device)

    core = DeepSADRCore(
        node_dim=node_dim, hidden_dim=cfg["hidden_dim"], latent_dim=cfg["latent_dim"], threshold=cfg["threshold"],
        ar_encoder_layers=cfg["ar_encoder_layers"], ar_decoder_sabs=cfg["ar_decoder_sabs"], dropout=cfg["dropout"],
        readout_mode=cfg.get("readout_mode", "adaptive"),
    ).to(device)

    params = list(core.parameters()) + list(gse.parameters())
    if bridge is not None and conditioned_evidence is None and not cfg["node_init"]["freeze_bridge_output"]:
        params += list(bridge.parameters())
    if evidence_gate is not None:
        params += list(evidence_gate.parameters())
    if evidence_fusion is not None:
        params += list(evidence_fusion.parameters())
    if reliability_estimator is not None:
        params += list(reliability_estimator.parameters())
    if fragment_embedder is not None:
        params += list(fragment_embedder.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    batch_size = cfg["train"]["batch_size"]
    n = len(dataset)
    eval_frac = cfg["train"].get("eval_frac")
    if eval_frac is not None:
        split_protocol = cfg["train"].get("split_protocol", "stratified_random")
        split_seed = int(cfg["train"].get("split_seed", cfg["train"]["seed"]))
        heldout_drugs = []
        if split_protocol == "heldout_drug":
            supported_names = ({name for name, item in conditioned_evidence.items()
                                if bool(item.get("target_supported", False))}
                               if conditioned_evidence is not None else set())
            train_indices, test_indices, heldout_drugs = heldout_drug_train_test_indices(
                dataset, float(eval_frac), split_seed, supported_names,
            )
        elif split_protocol == "heldout_drug_cv":
            supported_names = ({name for name, item in conditioned_evidence.items()
                                if bool(item.get("target_supported", False))}
                               if conditioned_evidence is not None else set())
            train_indices, test_indices, heldout_drugs = heldout_drug_fold_indices(
                dataset,
                int(cfg["train"]["split_fold"]),
                int(cfg["train"]["n_folds"]),
                int(cfg["train"].get("fold_seed", 20260822)),
                supported_names,
            )
        elif split_protocol == "scaffold_group_cv":
            manifest_path = cfg["train"].get("scaffold_manifest")
            if not manifest_path:
                raise ValueError("scaffold_group_cv requires train.scaffold_manifest")
            if not cfg["data"].get("csv_path") or cfg["data"].get("max_rows") is not None:
                raise ValueError("scaffold_group_cv requires the full real data.csv_path with max_rows: null")
            train_indices, test_indices, heldout_drugs = scaffold_manifest_fold_indices(
                dataset,
                int(cfg["train"]["split_fold"]),
                manifest_path,
                cfg["data"]["csv_path"],
            )
        elif split_protocol == "stratified_random":
            train_indices, test_indices = stratified_train_test_indices(
                dataset, float(eval_frac), split_seed,
            )
        else:
            raise ValueError(f"unknown Tier-2 split_protocol {split_protocol!r}")
        print(f"[train_stage2] {split_protocol} held-out split: train={len(train_indices)}, "
              f"test={len(test_indices)}, eval_frac={eval_frac}, heldout_drugs={heldout_drugs}")
    else:
        train_indices, test_indices = list(range(n)), []

    # Provenance-weighted per-pathway confidence: a binary coverage flag
    # treats a pathway backed by one weak BindingDB target match the same as
    # one backed by nine strong matches. n_targets (preserved by
    # precompute_pretrained_pair_evidence.py, previously discarded after the
    # weighted-mean aggregation) restores this distinction. confidence[k] =
    # min(1, n_targets[k] / provenance_cap), so weakly-supported pathways are
    # down-weighted (not hard-zeroed) going into the gate's coverage input,
    # and the OOD-abstention density check below (when this mode is active)
    # sums confidence instead of the raw binary flag -- a smoother, richer
    # analog of the same train-support principle, not a learned classifier
    # (so it does not repeat the corruption-calibrated-gate generalization
    # failure from CORRUPTION_CALIBRATED_GATE_DEV_2026-08-22.md, which
    # learned per-drug weights on only 8 supported drugs).
    provenance_cap = None
    confidence_mode = cfg.get("evidence_confidence_mode")
    use_provenance = (
        conditioned_evidence is not None
        and confidence_mode in ("provenance_n_targets", "provenance_n_targets_unified")
    )
    # "unified" additionally makes the OOD-abstention density threshold
    # itself confidence-weighted (sum of soft confidence, not the raw binary
    # coverage count) -- a drug with many pathways but only weak single-
    # target support no longer counts as "dense" the same way a drug with
    # equally many strongly-supported pathways does. The plain
    # "provenance_n_targets" mode keeps the two mechanisms independent
    # (matches PROVENANCE_CONFIDENCE_REPORT_2026-08-24.md's already-reported
    # result); "unified" is a separate, newer variant.
    unify_density = confidence_mode == "provenance_n_targets_unified"
    if use_provenance:
        train_drugs_prov = {
            (dataset.examples[index].drug_name or dataset.examples[index].drug_smiles).strip().casefold()
            for index in train_indices
        }
        train_n_targets = [
            float(v) for name, item in conditioned_evidence.items()
            if name in train_drugs_prov and bool(item.get("target_supported", False))
            and "n_targets" in item
            for v in item["n_targets"][item["coverage"] > 0].tolist()
        ]
        if not train_n_targets:
            raise ValueError("provenance_n_targets confidence mode requires n_targets in the evidence artifact")
        # The 75th percentile, not the median: most pathway-observations are
        # only singly-supported (n_targets=1), so a median-based cap
        # degenerates to 1 and every confidence value saturates to 1.0,
        # erasing the exact distinction this mechanism exists to capture.
        # The 75th percentile still reflects "well-supported" without being
        # dictated by a single high-support outlier (max()).
        provenance_cap = max(1.0, float(torch.tensor(train_n_targets).quantile(0.75).item()))
        print(f"[train_stage2] provenance confidence cap (train p75 n_targets)="
              f"{provenance_cap:.2f}, from {len(train_n_targets)} covered pathway-observations")

    def apply_provenance_confidence(item, coverage_tensor):
        """Return confidence-weighted coverage for one drug's evidence, or
        the original coverage unchanged if provenance mode is inactive/
        unavailable for this item."""
        if not use_provenance or item is None or "n_targets" not in item:
            return coverage_tensor
        confidence = (item["n_targets"] / provenance_cap).clamp(max=1.0)
        return confidence * (coverage_tensor > 0).to(confidence)

    def effective_density(item):
        """Density used for the OOD-abstention threshold: confidence-
        weighted sum when unify_density is active, else the raw binary
        coverage count (original behavior)."""
        if unify_density and item is not None and "n_targets" in item:
            confidence = (item["n_targets"] / provenance_cap).clamp(max=1.0)
            return float((confidence * (item["coverage"] > 0).to(confidence)).sum())
        return float(item["coverage"].sum()) if item is not None else 0.0

    density_abstention_threshold = None
    _abst = str(cfg.get("evidence_density_abstention", "none"))
    random_reject_p = float(_abst.split(":", 1)[1]) if _abst.startswith("random:") else None
    _train_names = {
        (dataset.examples[i].drug_name or dataset.examples[i].drug_smiles).strip().casefold()
        for i in train_indices
    }
    if random_reject_p is not None:
        _base_density = effective_density
        def effective_density(item, _b=_base_density):
            # Control: reject a random supported TEST drug with probability p (seeded, label-blind).
            if item is not None and bool(item.get("target_supported", False)):
                key = str(item.get("source_drug", ""))
                name = key.strip().casefold()
                if name not in _train_names:
                    import hashlib
                    h = int(hashlib.sha256(f"{cfg['train']['seed']}:{name}".encode()).hexdigest(), 16) % 10000
                    if h < 10000 * random_reject_p:
                        return 1e9
            return _b(item)
    if (conditioned_evidence is not None
            and _abst.startswith("fixed:")):
        density_abstention_threshold = float(_abst.split(":", 1)[1])
        print(f"[train_stage2] fixed density threshold {density_abstention_threshold}")
    elif (conditioned_evidence is not None
            and _abst in ("train_max",) or (conditioned_evidence is not None and random_reject_p is not None)):
        train_drugs = {
            (dataset.examples[index].drug_name or dataset.examples[index].drug_smiles).strip().casefold()
            for index in train_indices
        }
        train_densities = [
            effective_density(item) for name, item in conditioned_evidence.items()
            if name in train_drugs and bool(item.get("target_supported", False))
        ]
        if not train_densities:
            raise ValueError("train_max density abstention requires supported training evidence")
        density_abstention_threshold = max(train_densities)
        print(f"[train_stage2] evidence-density abstention train_max="
              f"{density_abstention_threshold:.3f} "
              f"{'confidence-weighted' if unify_density else 'supported pathways'}")

    # SelectiveNet-style coverage-constrained gate training (Geifman &
    # El-Yaniv, 2019): an additional, purely training-time loss term, no new
    # module. See the note at the loss-assembly site in the training loop
    # for the exact justification and one-sided-penalty design.
    use_selective_coverage = cfg.get("selective_coverage_target") is not None
    selective_coverage_target = float(cfg.get("selective_coverage_target", 0.0))
    selective_coverage_weight = float(cfg.get("selective_coverage_weight", 32.0))
    if use_selective_coverage:
        print(f"[train_stage2] SelectiveNet-style coverage constraint active: "
              f"target={selective_coverage_target:.2f}, weight={selective_coverage_weight:.1f}")

    # LINCS-native abstention: unlike BindingDB, per-drug LINCS pathway
    # coverage barely varies (the L1000 assay measures ~the same gene panel
    # regardless of drug), so a coverage-density threshold would be
    # uninformative. The axis that does vary is replicate count (how many
    # LINCS signatures were averaged to build the drug's evidence) -- treated
    # here as a reliability proxy: a test drug supported by FEWER replicates
    # than the least-replicated LINCS-supported training drug abstains.
    lincs_replicate_threshold = None
    if (lincs_conditioned_evidence is not None
            and cfg["node_init"].get("lincs_density_abstention") == "train_min"):
        train_drugs = {
            (dataset.examples[index].drug_name or dataset.examples[index].drug_smiles).strip().casefold()
            for index in train_indices
        }
        train_n_sigs = [
            int(item["n_signatures_used"]) for name, item in lincs_conditioned_evidence.items()
            if name in train_drugs and bool(item.get("target_supported", False))
        ]
        if train_n_sigs:
            lincs_replicate_threshold = min(train_n_sigs)
            print(f"[train_stage2] LINCS replicate-count abstention: train_min="
                  f"{lincs_replicate_threshold} signatures (from {len(train_n_sigs)} "
                  f"LINCS-supported training drugs)")
        else:
            print("[train_stage2] LINCS replicate-count abstention requested but no "
                  "LINCS-supported training drug in this fold -- rule inactive")

    # Cache all non-trainable preprocessing.  The original implementation
    # repeated BRICS and pathway dictionary aggregation for every row in every
    # epoch, making full-data experiments needlessly CPU-bound.
    unique_smiles = sorted({ex.drug_smiles for ex in dataset.examples})
    fragment_cache = {s: (brics_decompose(s) or [s]) for s in unique_smiles}
    frozen_drug_cache = {}
    if tier1_model is not None:
        with torch.no_grad():
            frozen_drug_cache = {s: tier1_model.encode_drug_fragments(s).detach() for s in unique_smiles}
    raw_pathway = np.stack([pathway_cluster_features(ex.gene_expr, pathway_to_genes) for ex in dataset.examples])
    raw_pathway_t = torch.tensor(raw_pathway, dtype=torch.float32, device=device).unsqueeze(-1)
    print(f"[train_stage2] cached {len(unique_smiles)} unique drugs and pathway features for {n} samples")

    for epoch in range(cfg["train"]["epochs"]):
        perm = torch.randperm(len(train_indices)).tolist()
        shuffled_train = [train_indices[position] for position in perm]
        epoch_loss, n_batches = 0.0, 0
        for start in range(0, len(shuffled_train), batch_size):
            idx = shuffled_train[start : start + batch_size]
            drug_feats_list, gene_feats_list, targets = [], [], []
            reliability_logits, reliability_targets = [], []
            selective_batch_alphas = []
            if bridge_inputs is not None:
                raw_bridge_bias = bridge(bridge_inputs[0], bridge_inputs[1])
                bridge_bias = apply_evidence_ablation(raw_bridge_bias, evidence_ablation["evidence"])
            sample_terms = gse(raw_pathway_t[idx])  # (B,K,D), one batched GSE call
            for local_i, i in enumerate(idx):
                ex = dataset[i]
                if variant in ("from_scratch", "evidence_gated_matched"):
                    d = fragment_embedder(fragment_cache[ex.drug_smiles])
                elif variant == "bridge_random":
                    d = torch.randn(len(fragment_cache[ex.drug_smiles]), node_dim, device=device)
                else:
                    d = frozen_drug_cache[ex.drug_smiles]
                sample_term = sample_terms[local_i]
                coverage = evidence_coverage
                if conditioned_evidence is not None:
                    bias, coverage, _, _ = select_drug_conditioned_evidence(
                        conditioned_evidence, ex.drug_name, bridge_bias
                    )
                    drug_item = conditioned_evidence.get(str(ex.drug_name or "").strip().casefold())
                    if (density_abstention_threshold is not None
                            and effective_density(drug_item) > density_abstention_threshold):
                        bias, coverage = torch.zeros_like(bias), torch.zeros_like(coverage)
                    elif use_provenance:
                        coverage = apply_provenance_confidence(drug_item, coverage)
                else:
                    bias = bridge_bias.detach() if cfg["node_init"]["freeze_bridge_output"] else bridge_bias
                lincs_bias, lincs_cov = None, None
                if lincs_conditioned_evidence is not None:
                    lincs_bias, lincs_cov, _, _ = select_drug_conditioned_evidence(
                        lincs_conditioned_evidence, ex.drug_name, lincs_fallback
                    )
                    if lincs_replicate_threshold is not None:
                        lincs_item = lincs_conditioned_evidence.get(str(ex.drug_name or "").strip().casefold())
                        if (lincs_item is not None
                                and int(lincs_item["n_signatures_used"]) < lincs_replicate_threshold):
                            lincs_bias, lincs_cov = torch.zeros_like(lincs_bias), torch.zeros_like(lincs_cov)
                if transfer_operator == "isolated_residual":
                    g = sample_term
                elif variant == "from_scratch":
                    g = sample_term
                elif evidence_gate is not None and variant in ("evidence_gated", "evidence_gated_matched"):
                    reliability = None
                    if reliability_estimator is not None:
                        has_evidence = bool((coverage > 0).any())
                        is_clean = bool(torch.rand((), device=device) >=
                                        float(cfg.get("reliability_corruption_probability", 0.5)))
                        if has_evidence and not is_clean:
                            available = torch.where(coverage > 0)[0]
                            severities = cfg.get("reliability_corruption_severities", [0.25, 0.5, 0.75, 1.0])
                            severity = float(severities[int(torch.randint(
                                len(severities), (), device=device
                            ))])
                            count = min(len(available), max(1, int(math.ceil(severity * len(available)))))
                            chosen = available[torch.randperm(len(available), device=device)[:count]]
                            bias, coverage = bias.clone(), coverage.clone()
                            bias[chosen] = 0
                            coverage[chosen] = 0
                        if has_evidence:
                            logit, reliability = reliability_estimator(bias, coverage)
                            reliability_logits.append(logit)
                            reliability_targets.append(float(is_clean))
                    g, alpha = evidence_gate(sample_term, bias, d, coverage, reliability=reliability,
                                              lincs_evidence=lincs_bias, lincs_coverage=lincs_cov)
                    if use_selective_coverage and bool((coverage > 0).any()):
                        covered = coverage > 0
                        selective_batch_alphas.append(alpha[covered].mean())
                elif evidence_fusion is not None and variant in ("evidence_gated", "evidence_gated_matched"):
                    g, _ = evidence_fusion(sample_term, bias, d, coverage)
                else:
                    g = sample_term + bias
                drug_feats_list.append(d)
                gene_feats_list.append(g)
                targets.append(ex.response)
            targets_t = torch.tensor(targets, dtype=torch.float32, device=device)

            opt.zero_grad()
            pred, kl, _ = core.forward_batch(drug_feats_list, gene_feats_list)
            loss = tier2_loss(pred, targets_t, kl, response_loss=cfg["train"].get("response_loss", "mse"),
                              kl_weight=cfg["train"].get("kl_weight", 1.0))
            if reliability_logits:
                reliability_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    torch.stack(reliability_logits),
                    torch.tensor(reliability_targets, dtype=torch.float32, device=device),
                )
                loss = loss + float(cfg.get("reliability_loss_weight", 0.1)) * reliability_loss
            if use_selective_coverage and selective_batch_alphas:
                # SelectiveNet's (Geifman & El-Yaniv, 2019) coverage constraint,
                # transplanted from sample-rejection to evidence-gating: penalize
                # the gate only for transferring evidence LESS than the target
                # coverage on average across supported samples in the batch,
                # never for transferring more. This is a one-sided hinge, exactly
                # as in the original paper -- the task loss is left to penalize
                # bad evidence use (pushing alpha down where harmful); this term
                # only exists to stop alpha collapsing to the trivial always-zero
                # solution diagnosed in CORRUPTION_CALIBRATED_GATE_DEV_2026-08-22.md.
                mean_alpha = torch.stack(selective_batch_alphas).mean()
                coverage_gap = torch.clamp(selective_coverage_target - mean_alpha, min=0.0)
                loss = loss + selective_coverage_weight * coverage_gap.pow(2)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.detach())
            n_batches += 1
        print(f"[epoch {epoch+1}/{cfg['train']['epochs']}] L_T2={epoch_loss / max(n_batches,1):.4f}")

    residual_train_indices: list[int] = []
    base_parameters_exactly_frozen = None
    if transfer_operator == "isolated_residual":
        if conditioned_evidence is None:
            raise ValueError("isolated_residual requires drug-conditioned evidence")
        for parameter in params:
            parameter.requires_grad_(False)
        frozen_base_snapshot = [parameter.detach().clone() for parameter in params]
        core.eval()
        gse.eval()
        if fragment_embedder is not None:
            fragment_embedder.eval()

        isolated_residual = IsolatedEvidenceResidual(
            node_dim,
            hidden=int(cfg.get("isolated_residual_hidden_dim", 64)),
            dropout=float(cfg.get("isolated_residual_dropout", cfg["dropout"])),
        ).to(device)
        for i in train_indices:
            ex = dataset[i]
            _, coverage, _, target_supported = select_drug_conditioned_evidence(
                conditioned_evidence, ex.drug_name, bridge_bias
            )
            active = bool(target_supported and (coverage > 0).any())
            if (active and density_abstention_threshold is not None
                    and float(coverage.sum()) > density_abstention_threshold):
                active = False
            if active:
                residual_train_indices.append(i)
        if not residual_train_indices:
            raise ValueError("isolated_residual has no supported in-distribution training samples")
        residual_drugs = sorted({
            (dataset.examples[i].drug_name or dataset.examples[i].drug_smiles).strip().casefold()
            for i in residual_train_indices
        })
        print(
            f"[train_stage2] isolated residual stage: frozen base; "
            f"train={len(residual_train_indices)} supported rows across {len(residual_drugs)} drugs; "
            f"drugs={residual_drugs}", flush=True,
        )
        residual_opt = torch.optim.AdamW(
            isolated_residual.parameters(),
            lr=float(cfg["train"].get("residual_lr", cfg["train"]["lr"])),
            weight_decay=float(cfg["train"].get(
                "residual_weight_decay", cfg["train"]["weight_decay"]
            )),
        )
        residual_epochs = int(cfg["train"].get("residual_epochs", cfg["train"]["epochs"]))
        for residual_epoch in range(residual_epochs):
            isolated_residual.train()
            perm = torch.randperm(len(residual_train_indices)).tolist()
            shuffled_supported = [residual_train_indices[position] for position in perm]
            epoch_loss, n_batches = 0.0, 0
            for start in range(0, len(shuffled_supported), batch_size):
                idx = shuffled_supported[start:start + batch_size]
                with torch.no_grad():
                    sample_terms = gse(raw_pathway_t[idx])
                    drug_feats_list = []
                    for i in idx:
                        ex = dataset[i]
                        if variant in ("from_scratch", "evidence_gated_matched"):
                            d = fragment_embedder(fragment_cache[ex.drug_smiles])
                        else:
                            d = frozen_drug_cache[ex.drug_smiles]
                        drug_feats_list.append(d)
                    base_logits, _, _ = core.forward_batch(
                        drug_feats_list, [sample_terms[j] for j in range(len(idx))]
                    )
                residual_logits = []
                for local_i, i in enumerate(idx):
                    ex = dataset[i]
                    bias, coverage, _, target_supported = select_drug_conditioned_evidence(
                        conditioned_evidence, ex.drug_name, bridge_bias
                    )
                    if not target_supported or not bool((coverage > 0).any()):
                        raise RuntimeError("unsupported row entered isolated residual training")
                    residual_logits.append(isolated_residual(
                        sample_terms[local_i], bias, drug_feats_list[local_i], coverage
                    ))
                residual_logits_t = torch.stack(residual_logits)
                targets_t = torch.tensor(
                    [dataset[i].response for i in idx], dtype=torch.float32, device=device
                )
                final_logits = base_logits.detach() + residual_logits_t
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    final_logits, targets_t
                )
                residual_l2 = float(cfg["train"].get("residual_l2_weight", 0.0))
                if residual_l2:
                    loss = loss + residual_l2 * residual_logits_t.square().mean()
                residual_opt.zero_grad()
                loss.backward()
                residual_opt.step()
                epoch_loss += float(loss.detach())
                n_batches += 1
            print(
                f"[residual epoch {residual_epoch+1}/{residual_epochs}] "
                f"BCE={epoch_loss / max(n_batches, 1):.4f}", flush=True,
            )
        base_parameters_exactly_frozen = all(
            torch.equal(parameter.detach(), before)
            for parameter, before in zip(params, frozen_base_snapshot)
        )
        if not base_parameters_exactly_frozen:
            raise RuntimeError("isolated residual stage mutated a frozen base parameter")
        isolated_residual.eval()

    tier2_eval = None
    if test_indices:
        core.eval()
        gse.eval()
        if evidence_gate is not None:
            evidence_gate.eval()
        if evidence_fusion is not None:
            evidence_fusion.eval()
        if reliability_estimator is not None:
            reliability_estimator.eval()
        if fragment_embedder is not None:
            fragment_embedder.eval()
        predictions, base_predictions, labels, drug_names, cell_line_ids = [], [], [], [], []
        supported_flags, gate_values = [], []
        evidence_active_flags, applied_residuals = [], []
        with torch.no_grad():
            for start in range(0, len(test_indices), batch_size):
                idx = test_indices[start : start + batch_size]
                sample_terms = gse(raw_pathway_t[idx])
                drug_feats_list, gene_feats_list = [], []
                residual_biases, residual_coverages, batch_active = [], [], []
                for local_i, i in enumerate(idx):
                    ex = dataset[i]
                    if variant in ("from_scratch", "evidence_gated_matched"):
                        d = fragment_embedder(fragment_cache[ex.drug_smiles])
                    elif variant == "bridge_random":
                        raise ValueError("held-out evaluation does not support stochastic bridge_random features")
                    else:
                        d = frozen_drug_cache[ex.drug_smiles]
                    sample_term = sample_terms[local_i]
                    coverage = evidence_coverage
                    target_supported = False
                    if conditioned_evidence is not None:
                        bias, coverage, _, target_supported = select_drug_conditioned_evidence(
                            conditioned_evidence, ex.drug_name, bridge_bias
                        )
                        drug_item = conditioned_evidence.get(str(ex.drug_name or "").strip().casefold())
                        if (density_abstention_threshold is not None
                                and effective_density(drug_item) > density_abstention_threshold):
                            bias, coverage = torch.zeros_like(bias), torch.zeros_like(coverage)
                        elif use_provenance:
                            coverage = apply_provenance_confidence(drug_item, coverage)
                    else:
                        bias = bridge_bias.detach()
                    lincs_bias, lincs_cov = None, None
                    if lincs_conditioned_evidence is not None:
                        lincs_bias, lincs_cov, _, _ = select_drug_conditioned_evidence(
                            lincs_conditioned_evidence, ex.drug_name, lincs_fallback
                        )
                        if lincs_replicate_threshold is not None:
                            lincs_item = lincs_conditioned_evidence.get(str(ex.drug_name or "").strip().casefold())
                            if (lincs_item is not None
                                    and int(lincs_item["n_signatures_used"]) < lincs_replicate_threshold):
                                lincs_bias, lincs_cov = torch.zeros_like(lincs_bias), torch.zeros_like(lincs_cov)
                    evidence_active = bool(target_supported and (coverage > 0).any())
                    if transfer_operator == "isolated_residual":
                        g, alpha = sample_term, None
                    elif variant == "from_scratch":
                        g, alpha = sample_term, None
                    elif evidence_gate is not None and variant in ("evidence_gated", "evidence_gated_matched"):
                        reliability = (reliability_estimator(bias, coverage)[1]
                                       if reliability_estimator is not None else None)
                        g, alpha = evidence_gate(sample_term, bias, d, coverage, reliability=reliability,
                                                  lincs_evidence=lincs_bias, lincs_coverage=lincs_cov)
                    elif evidence_fusion is not None and variant in ("evidence_gated", "evidence_gated_matched"):
                        g, alpha = evidence_fusion(sample_term, bias, d, coverage)
                    else:
                        g, alpha = sample_term + bias, None
                    drug_feats_list.append(d)
                    gene_feats_list.append(g)
                    labels.append(ex.response)
                    drug_names.append(ex.drug_name or ex.drug_smiles)
                    cell_line_ids.append(ex.cell_line_id)
                    supported_flags.append(target_supported)
                    evidence_active_flags.append(evidence_active)
                    gate_values.append(alpha.detach().cpu().tolist() if alpha is not None else None)
                    residual_biases.append(bias)
                    residual_coverages.append(coverage)
                    batch_active.append(evidence_active)
                base_logits, _, _ = core.forward_batch(drug_feats_list, gene_feats_list)
                base_probabilities = torch.sigmoid(base_logits)
                if isolated_residual is not None:
                    raw_residuals = torch.stack([
                        isolated_residual(
                            sample_terms[j], residual_biases[j], drug_feats_list[j],
                            residual_coverages[j],
                        )
                        for j in range(len(idx))
                    ])
                    logits, applied = apply_isolated_residual(
                        base_logits, raw_residuals,
                        torch.tensor(batch_active, dtype=torch.bool, device=device),
                    )
                else:
                    logits = base_logits
                    applied = torch.zeros_like(base_logits)
                base_predictions.extend(base_probabilities.detach().cpu().tolist())
                predictions.extend(torch.sigmoid(logits).detach().cpu().tolist())
                applied_residuals.extend(applied.detach().cpu().tolist())
        overall = auc_aupr(labels, predictions)
        overall["bce"] = float(torch.nn.functional.binary_cross_entropy(
            torch.tensor(predictions), torch.tensor(labels)
        ))
        per_drug = {}
        for drug in sorted(set(drug_names)):
            ids = [i for i, value in enumerate(drug_names) if value == drug]
            values = auc_aupr([labels[i] for i in ids], [predictions[i] for i in ids])
            values.update({
                "n": len(ids),
                "positives": int(sum(labels[i] for i in ids)),
                "negatives": int(len(ids) - sum(labels[i] for i in ids)),
                "evidence_supported": bool(any(supported_flags[i] for i in ids)),
            })
            valid_gates = [gate_values[i] for i in ids if gate_values[i] is not None]
            if valid_gates:
                values["mean_gate"] = float(torch.tensor(valid_gates).mean())
            if isolated_residual is not None:
                values["mean_applied_logit_residual"] = float(np.mean([
                    applied_residuals[i] for i in ids
                ]))
                values["mean_abs_applied_logit_residual"] = float(np.mean([
                    abs(applied_residuals[i]) for i in ids
                ]))
            per_drug[drug] = values
        supported_aucs = [value["auc"] for value in per_drug.values()
                          if value["evidence_supported"] and math.isfinite(value["auc"])]
        unsupported_aucs = [value["auc"] for value in per_drug.values()
                            if not value["evidence_supported"] and math.isfinite(value["auc"])]
        all_aucs = supported_aucs + unsupported_aucs
        isolated_diagnostics = None
        if isolated_residual is not None:
            inactive = [i for i, active in enumerate(evidence_active_flags) if not active]
            active = [i for i, flag in enumerate(evidence_active_flags) if flag]
            inactive_probability_deltas = [
                abs(predictions[i] - base_predictions[i]) for i in inactive
            ]
            base_per_drug_auc = {}
            for drug in sorted(set(drug_names)):
                ids = [i for i, value in enumerate(drug_names) if value == drug]
                base_per_drug_auc[drug] = auc_aupr(
                    [labels[i] for i in ids], [base_predictions[i] for i in ids]
                )["auc"]
            base_supported = [
                base_per_drug_auc[drug] for drug, value in per_drug.items()
                if value["evidence_supported"] and math.isfinite(base_per_drug_auc[drug])
            ]
            base_unsupported = [
                base_per_drug_auc[drug] for drug, value in per_drug.items()
                if not value["evidence_supported"] and math.isfinite(base_per_drug_auc[drug])
            ]
            isolated_diagnostics = {
                "protocol": "frozen_base_supported_only_logit_residual",
                "residual_train_rows": len(residual_train_indices),
                "active_test_rows": len(active),
                "inactive_test_rows": len(inactive),
                "inactive_max_abs_probability_delta": (
                    max(inactive_probability_deltas) if inactive_probability_deltas else 0.0
                ),
                "inactive_predictions_exactly_equal": all(
                    predictions[i] == base_predictions[i] for i in inactive
                ),
                "base_parameters_exactly_frozen": base_parameters_exactly_frozen,
                "base_macro_auc": float(np.mean(base_supported + base_unsupported)),
                "base_supported_macro_auc": float(np.mean(base_supported)),
                "base_unsupported_macro_auc": float(np.mean(base_unsupported)),
                "base_per_drug_auc": base_per_drug_auc,
            }
        tier2_eval = {
            **overall,
            "macro_auc": float(np.mean(all_aucs)),
            "supported_macro_auc": float(np.mean(supported_aucs)) if supported_aucs else float("nan"),
            "unsupported_macro_auc": float(np.mean(unsupported_aucs)) if unsupported_aucs else float("nan"),
            "per_drug": per_drug,
            "predictions": predictions,
            "base_predictions": base_predictions if isolated_residual is not None else None,
            "applied_logit_residuals": applied_residuals if isolated_residual is not None else None,
            "labels": labels,
            "drug_names": drug_names,
            "cell_line_ids": cell_line_ids,
            "evidence_supported": supported_flags,
            "evidence_active": evidence_active_flags,
            "train_indices": train_indices,
            "test_indices": test_indices,
            "split_protocol": cfg["train"].get("split_protocol", "stratified_random"),
            "heldout_drugs": heldout_drugs if eval_frac is not None else [],
            "density_abstention_threshold": density_abstention_threshold,
            "isolated_residual": isolated_diagnostics,
        }
        print(f"[train_stage2] held-out macro_AUC={tier2_eval['macro_auc']:.4f}; "
              f"supported={tier2_eval['supported_macro_auc']:.4f}; "
              f"unsupported={tier2_eval['unsupported_macro_auc']:.4f}")
        if isolated_diagnostics is not None:
            print(
                f"[train_stage2] frozen-base macro_AUC="
                f"{isolated_diagnostics['base_macro_auc']:.4f}; supported="
                f"{isolated_diagnostics['base_supported_macro_auc']:.4f}; unsupported="
                f"{isolated_diagnostics['base_unsupported_macro_auc']:.4f}; "
                f"inactive_exact={isolated_diagnostics['inactive_predictions_exactly_equal']}; "
                f"inactive_max_delta="
                f"{isolated_diagnostics['inactive_max_abs_probability_delta']:.3g}",
                flush=True,
            )

    # The batch loop computes BRIDGE before opt.step(). Recompute once after
    # the final update so the saved evidence exactly matches bridge_state.
    if bridge_inputs is not None:
        with torch.no_grad():
            raw_bridge_bias = bridge(bridge_inputs[0], bridge_inputs[1])
            bridge_bias = apply_evidence_ablation(raw_bridge_bias, evidence_ablation["evidence"])

    # Persist the *resolved* node_dim (may have been overridden above to match
    # the Tier-1 checkpoint) so train_stage3.py rebuilds modules with the
    # right shapes instead of re-reading a possibly-stale yaml value.
    cfg["node_dim"] = node_dim

    out_path = Path(cfg["train"]["checkpoint_out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "core_state": core.state_dict(),
        "gse_state": gse.state_dict(),
        "bridge_state": bridge.state_dict() if bridge is not None else None,
        "bridge_bias": bridge_bias.detach(),
        "evidence_gate_state": evidence_gate.state_dict() if evidence_gate is not None else None,
        "evidence_fusion_state": evidence_fusion.state_dict() if evidence_fusion is not None else None,
        "reliability_estimator_state": reliability_estimator.state_dict() if reliability_estimator is not None else None,
        "isolated_residual_state": isolated_residual.state_dict() if isolated_residual is not None else None,
        "transfer_operator": transfer_operator,
        "evidence_coverage": evidence_coverage.detach() if evidence_coverage is not None else None,
        "drug_conditioned_evidence": conditioned_evidence,
        "lincs_conditioned_evidence": lincs_conditioned_evidence,
        "provenance_cap": provenance_cap,
        "evidence_ablation": evidence_ablation,
        "pathway_to_genes": pathway_to_genes,
        "fragment_embedder_state": fragment_embedder.state_dict() if fragment_embedder is not None else None,
        "config": cfg,
        "tier2_eval": tier2_eval,
    }, out_path)
    print(f"[train_stage2] saved checkpoint to {out_path}")
    if tier2_eval is not None:
        eval_path = out_path.with_suffix(".eval.json")
        eval_path.write_text(json.dumps(tier2_eval, indent=2), encoding="utf-8")
        print(f"[train_stage2] saved held-out evaluation to {eval_path}")


if __name__ == "__main__":
    main()
