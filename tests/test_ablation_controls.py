import hashlib
import json
from pathlib import Path

import torch

from b2bnet.ablation import (
    apply_evidence_ablation,
    prepare_coverage_ablation,
    prepare_evidence_ablation,
)
from b2bnet.modules.evidence_gate import EvidenceGatedBridge
from b2bnet.modules.isolated_residual import (
    IsolatedEvidenceResidual, apply_isolated_residual,
)
from b2bnet.data.tier2_dataset import (
    CellLineDataset, Tier2Example, scaffold_manifest_fold_indices,
)
from b2bnet.data.tier3_dataset import PatientDataset, Tier3Example


def test_coverage_controls_are_deterministic_and_shape_preserving():
    observed = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
    for mode in ("observed", "ones", "shuffled", "random"):
        first, _ = prepare_coverage_ablation(observed, mode, seed=17)
        second, _ = prepare_coverage_ablation(observed, mode, seed=17)
        assert first.shape == observed.shape
        assert torch.equal(first, second)
    shuffled, _ = prepare_coverage_ablation(observed, "shuffled", seed=17)
    assert sorted(shuffled.tolist()) == sorted(observed.tolist())


def test_evidence_controls_are_deterministic_and_have_expected_semantics():
    evidence = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    for mode in ("observed", "zero", "pathway_shuffle", "gaussian_noise"):
        state1 = prepare_evidence_ablation(evidence, mode, seed=23)
        state2 = prepare_evidence_ablation(evidence, mode, seed=23)
        out1 = apply_evidence_ablation(evidence, state1)
        out2 = apply_evidence_ablation(evidence, state2)
        assert out1.shape == evidence.shape
        assert torch.equal(out1, out2)
    zero = apply_evidence_ablation(evidence, prepare_evidence_ablation(evidence, "zero", 23))
    assert torch.count_nonzero(zero) == 0
    shuffled = apply_evidence_ablation(
        evidence, prepare_evidence_ablation(evidence, "pathway_shuffle", 23)
    )
    assert sorted(map(tuple, shuffled.tolist())) == sorted(map(tuple, evidence.tolist()))


def test_corruption_severity_has_correct_endpoints_and_midpoint():
    evidence = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    observed = apply_evidence_ablation(
        evidence, prepare_evidence_ablation(evidence, "gaussian_noise", 5, severity=0.0)
    )
    full = apply_evidence_ablation(
        evidence, prepare_evidence_ablation(evidence, "gaussian_noise", 5, severity=1.0)
    )
    half = apply_evidence_ablation(
        evidence, prepare_evidence_ablation(evidence, "gaussian_noise", 5, severity=0.5)
    )
    assert torch.equal(observed, evidence)
    assert torch.allclose(half, 0.5 * evidence + 0.5 * full)

    dropped_none = apply_evidence_ablation(
        evidence, prepare_evidence_ablation(evidence, "dropout", 5, severity=0.0)
    )
    dropped_all = apply_evidence_ablation(
        evidence, prepare_evidence_ablation(evidence, "dropout", 5, severity=1.0)
    )
    assert torch.equal(dropped_none, evidence)
    assert torch.count_nonzero(dropped_all) == 0

    coverage = torch.tensor([1.0, 0.0, 1.0, 0.0])
    coverage_half, _ = prepare_coverage_ablation(coverage, "ones", 5, severity=0.5)
    assert torch.equal(coverage_half, torch.tensor([1.0, 0.5, 1.0, 0.5]))


def test_invalid_corruption_severity_is_rejected():
    evidence = torch.ones(3, 2)
    for severity in (-0.01, 1.01):
        try:
            prepare_evidence_ablation(evidence, "gaussian_noise", 1, severity)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid severity should raise ValueError")


def test_true_held_out_drug_split_and_tier2_exclusion():
    tier2 = CellLineDataset(
        examples=[
            Tier2Example("A", {"G": 0.0}, 0.0, drug_name="DrugA"),
            Tier2Example("B", {"G": 1.0}, 1.0, drug_name="DrugB"),
        ],
        exclude_drugs=["druga"],
    )
    assert len(tier2) == 1
    assert tier2[0].drug_name == "DrugB"

    tier3 = PatientDataset(examples=[
        Tier3Example("A", {"G": 0.0}, 0.0, drug_name="DrugA", patient_id="p1"),
        Tier3Example("A", {"G": 1.0}, 1.0, drug_name="DrugA", patient_id="p2"),
        Tier3Example("B", {"G": 0.0}, 0.0, drug_name="DrugB", patient_id="p3"),
    ])
    train, test = tier3.split_train_test(protocol="held_out_drug", held_out_drug="druga")
    assert {x.drug_name for x in train.examples} == {"DrugB"}
    assert {x.drug_name for x in test.examples} == {"DrugA"}


def test_scaffold_manifest_split_checks_hash_membership_and_rows(tmp_path):
    source = tmp_path / "tier2.csv"
    source.write_text("frozen source snapshot\n", encoding="utf-8")
    dataset = CellLineDataset(examples=[
        Tier2Example("A", {"G": 0.0}, 0.0, drug_name="DrugA"),
        Tier2Example("A", {"G": 1.0}, 1.0, drug_name="DrugA"),
        Tier2Example("B", {"G": 0.0}, 0.0, drug_name="DrugB"),
        Tier2Example("C", {"G": 1.0}, 1.0, drug_name="DrugC"),
    ])
    manifest = {
        "format": "tier2_scaffold_group_cv_v1",
        "source_tier2_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "folds": [
            {
                "fold": 0, "test_drugs": ["druga"], "test_rows": 2,
                "scaffold_overlap": [], "valid": True,
            },
            {
                "fold": 1, "test_drugs": ["drugb", "drugc"], "test_rows": 2,
                "scaffold_overlap": [], "valid": True,
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    train, test, heldout = scaffold_manifest_fold_indices(dataset, 0, manifest_path, source)
    assert heldout == ["druga"]
    assert train == [2, 3]
    assert test == [0, 1]

    source.write_text("tampered source\n", encoding="utf-8")
    try:
        scaffold_manifest_fold_indices(dataset, 0, manifest_path, source)
    except ValueError as exc:
        assert "hash mismatch" in str(exc)
    else:
        raise AssertionError("a changed Tier-2 source must invalidate the scaffold manifest")


def test_real_scaffold_manifest_reproduces_all_audited_folds():
    project_root = Path(__file__).resolve().parents[1]
    source = project_root / "data_real" / "tier2_cell_line.csv"
    manifest_path = (
        project_root / "checkpoints" / "pretrained_pair_scaffold_cv" /
        "fold_manifest.json"
    )
    dataset = CellLineDataset(csv_path=str(source))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_rows = {int(item["fold"]): int(item["test_rows"]) for item in manifest["folds"]}
    all_test_indices = set()
    all_test_drugs = set()
    for fold in range(4):
        train, test, heldout = scaffold_manifest_fold_indices(
            dataset, fold, manifest_path, source
        )
        assert len(test) == expected_rows[fold]
        assert set(train).isdisjoint(test)
        assert all_test_indices.isdisjoint(test)
        assert all_test_drugs.isdisjoint(heldout)
        all_test_indices.update(test)
        all_test_drugs.update(heldout)
    assert all_test_indices == set(range(len(dataset)))
    assert len(all_test_drugs) == 22


def test_isolated_residual_has_exact_inactive_fallback_and_zero_initialization():
    torch.manual_seed(11)
    adapter = IsolatedEvidenceResidual(dim=8, hidden=12, dropout=0.0)
    sample = torch.randn(5, 8)
    evidence = torch.randn(5, 8)
    drug = torch.randn(3, 8)
    coverage = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
    initial = adapter(sample, evidence, drug, coverage)
    assert torch.equal(initial, torch.zeros_like(initial))

    base = torch.tensor([-2.0, -0.1, 0.0, 0.8])
    proposed = torch.tensor([10.0, -4.0, 3.0, 2.0], requires_grad=True)
    active = torch.tensor([True, False, False, True])
    final, applied = apply_isolated_residual(base, proposed, active)
    assert torch.equal(applied[~active], torch.zeros_like(applied[~active]))
    assert torch.equal(final[~active], base[~active])
    assert torch.equal(final[active], base[active] + proposed[active])
    final.sum().backward()
    assert torch.equal(proposed.grad[~active], torch.zeros_like(proposed.grad[~active]))


def test_held_out_cancer_fails_without_annotation():
    dataset = PatientDataset(examples=[
        Tier3Example("A", {"G": 0.0}, 0.0, drug_name="DrugA", patient_id="p1"),
        Tier3Example("B", {"G": 1.0}, 1.0, drug_name="DrugB", patient_id="p2"),
    ])
    try:
        dataset.split_train_test(protocol="held_out_cancer", held_out_cancer="BRCA")
    except ValueError as exc:
        assert "no cancer_type" in str(exc)
    else:
        raise AssertionError("missing cancer annotation should fail loudly")


def test_csv_nan_is_not_treated_as_a_cancer_label(tmp_path):
    csv_path = tmp_path / "patients.csv"
    csv_path.write_text(
        "patient_id,drug_name,drug_smiles,response,cancer_type,gene_G\n"
        "p1,DrugA,A,0,,0.1\n"
        "p2,DrugB,B,1,,0.2\n",
        encoding="utf-8",
    )
    dataset = PatientDataset(csv_path=str(csv_path))
    assert [example.cancer_type for example in dataset.examples] == ["", ""]
    try:
        dataset.split_train_test(protocol="held_out_cancer", held_out_cancer="nan")
    except ValueError as exc:
        assert "no cancer_type" in str(exc)
    else:
        raise AssertionError("CSV NaN must not become a synthetic cancer label")


def test_safe_residual_starts_exactly_at_baseline_and_beta_receives_gradient():
    torch.manual_seed(7)
    sample = torch.randn(5, 8)
    evidence = torch.randn(5, 8)
    drug = torch.randn(3, 8)
    coverage = torch.ones(5)
    gate = EvidenceGatedBridge(
        8, hidden=16, dropout=0.0, safe_residual=True, transfer_scale_init=0.0
    )
    output, _ = gate(sample, evidence, drug, coverage)
    assert torch.equal(output, sample)
    output.square().mean().backward()
    assert gate.transfer_scale.grad is not None
    assert gate.transfer_scale.grad.abs().item() > 0
