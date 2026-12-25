# Selective Evidence Transfer

Code and derived data for the paper *When Biological Evidence Misleads:
Disentangling Support, Utility, and Negative Transfer in Drug Response
Prediction*.

The paper is a diagnostic study, not a new method. It audits whether adding
external drug--protein binding evidence to a cell-line drug-response model
helps or harms under drug-level distribution shift, and it argues that
**evidence availability, support in the training data, and realized utility
are three distinct quantities**, each needing its own per-drug test.

## What this repository contains

| Path | Contents |
|---|---|
| `b2bnet/` | Model package: encoders, evidence gate, support rule, response backbone |
| `configs/` | YAML configs for every reported run |
| `scripts/` | Dataset construction from public sources |
| `tests/` | Unit tests, including synthetic end-to-end checks |
| `paper_analysis/` | Scripts that turn saved runs into the paper's tables and figures |
| `results/` | Saved per-drug and summary results (also copied into `paper_analysis/`, where the scripts read them) |
| `tables/` | Generated LaTeX tables |
| `data/derived/` | Small derived mappings (pathway clusters, gene-to-pathway, protein pool) |

## What this repository does NOT contain, and why

- **No patient-level data.** The study mentions a TCGA-linked patient resource.
  Per-patient rows (barcodes, expression, response) are governed by the TCGA
  data use agreement and are not redistributed here. The paper draws no
  patient-level conclusion from that resource.
- **No raw third-party datasets.** DepMap expression, the DeepSADR release and
  BindingDB are public but large and separately licensed. Rebuild them with the
  scripts in `scripts/` (see below).
- **No trained checkpoints.** They exceed sensible repository size. Every run
  can be reproduced from the configs.

## Requirements

```
pip install -r requirements.txt
```

Core dependencies: PyTorch, Transformers (MolFormer-XL, ESM-2), RDKit,
scikit-learn, pandas, PyYAML.

## Reproducing the paper

### Without retraining (works immediately)

The saved per-drug results are in `paper_analysis/`, so the paper's tables can
be regenerated with no GPU and no raw data:

```bash
cd paper_analysis
python drug_table.py          # per-drug table: rule vs learned gate
python harm_table.py          # harm counts H_delta
python paired_vs_gate.py      # paired comparison
python coverage_decisions.py  # coverage q(d) and admission decisions
```

These write LaTeX into `tables/`. Verified: `drug_table.py` reproduces the
reported sorafenib row (-0.0756 / +0.0198 held-out, -0.2099 / +0.0001
scaffold-disjoint).

`threshold_controls.py` additionally needs the raw run directories and takes
their parent as an argument:

```bash
python threshold_controls.py /path/to/checkpoints_parent
```

### Running the tests

```bash
python -m pytest tests/ -q
```

22 of 23 tests pass without any data. The one failure,
`test_real_scaffold_manifest_reproduces_all_audited_folds`, needs
`data_real/tier2_cell_line.csv`, which is not redistributed here (see above).

### Full retraining

Obtain the public source data first:

- DepMap expression profiles
- the DeepSADR cell-line release (response labels and pathway clusters)
- BindingDB interaction records (for the frozen pair encoder)

Then:

```bash
# 1. build the cell-line and binding tables from the public sources
python scripts/build_real_tier2_csv.py
python scripts/build_tier1_quadruplets.py

# 2. pretrain the frozen drug-protein pair encoder on BindingDB IC50
python cache_pretrained_embeddings.py
python train_pretrained_pair_encoder.py

# 3. precompute the frozen pathway evidence and coverage
python precompute_pretrained_pair_evidence.py

# 4. the cross-method comparison reported in the paper
#    (4 folds x 3 repeats, train seeds 50-52)
python run_tier2_cv_repeats.py --suite configs/pretrained_pair_cv_repeats.yaml

#    scaffold-disjoint protocol
python run_tier2_cv_repeats.py --suite configs/pretrained_pair_scaffold_cv.yaml

#    held-out-drug suite across frozen architectures
python run_shift_suite.py --suite configs/pretrained_pair_heldout_drug_suite.yaml

#    inference-time corruption controls
python run_ablation_suite.py --suite configs/ablation_suite.yaml
```

Each runner accepts `--device`, `--force` to recompute, and (where supported)
`--smoke` for a fast pipeline check. Note that `run_comparison.py` is an older
three-way architecture comparison on synthetic data and is **not** the
evidence-fusion experiment reported in the paper.

## Experimental setup, as reported

- 13,282 response rows over 22 drugs; 8 drugs have mapped positive evidence.
- Held-out-drug: four drug-disjoint folds, each testing two supported drugs.
- Scaffold-disjoint: drugs grouped by Bemis--Murcko scaffold.
- Cross-method tables use seeds 50--52; the zero-vs-rule comparison extends to
  seeds 50--57.
- Evidence construction: Morgan fingerprint (radius 2, 2048 bits), Tanimoto
  similarity at least 0.9, IC50 below 1605 nM counted as positive, mapped onto
  13 pathway clusters.

The 1605 nM cutoff is the lower tertile of the BindingDB pretraining table and
was inherited from its discretization; it is not a pharmacological standard.

## Caveats worth reading before reusing this

- The headline benefit of the support rule is **carried by a single drug**
  (sorafenib). On the other seven supported drugs the rule and a learned gate
  behave identically.
- The mean gain **does not survive** extending from three seeds to eight.
- The support rule is one-sided and is **not** an out-of-distribution detector.
- Mahalanobis, energy-based OOD, MC-dropout/ensemble uncertainty, quality-aware
  fusion and TUGDA were **not run**; the paper states this and makes no claim
  relative to them.

## License

MIT, see `LICENSE`. This covers the code in this repository only, not the
third-party datasets it consumes, which carry their own terms.

## The 84-drug scale-up

The paper's cohort is 22 drugs, eight with pathway evidence. That cohort is the
overlap of DeepSADR's cell-line and patient drug lists, not a limit of the
evidence: at the paper's thresholds (effective IC50 < 1605 nM, Tanimoto >= 0.9)
84 drugs in the 386-drug cell-line release carry evidence.

`paper_analysis/support_rule_scale.py` re-evaluates the support rule over that
larger cohort, using the same four drug-disjoint folds:

```bash
python paper_analysis/support_rule_scale.py
```

Two of the 84 drugs (ponatinib, staurosporine) are mapped to ten pathways, so
every training split reaches tau = 10, no drug exceeds it, and the rule fires
for all 84 test drugs instead of abstaining for any. The abstention the paper
reports for sorafenib is a property of the 22-drug cohort, not of the rule.

### Rebuilding the 84-drug response table

The materialized table is ~1.3 GB (each cell line's 1421-gene expression vector
repeats once per drug), so it is not in this repository. It is rebuilt from
three smaller inputs:

```bash
python scripts/build_tier2_80drug.py --ic50-nm 1605
```

This needs:

- `data_real/cell_expression_matrix.csv` -- 676 cell lines x 1421 genes, one row
  per cell line. Not redistributed here: it is derived from DepMap 24Q4 Public
  (`OmicsExpressionProteinCodingGenesTPMLogp1.csv`), whose terms are DepMap's.
  Build it by deduplicating the cell-line rows of `data_real/tier2_cell_line.csv`,
  or from the DepMap release directly as `scripts/build_real_tier2_csv.py` does.
- `deepsadr_repo/data/Cell/DC_response.csv` and `drugs_Smiles.csv` from
  DeepSADR. Note that `drugs_Smiles.csv` is `Name,iupac,Csmiles,Ismiles`:
  column 1 is a chemical name, and the structures the pipeline keys on are in
  `Csmiles`.
- `paper_analysis/evidence_scaleup.csv`, included here, which lists per-drug
  coverage at each threshold.

### Training on it

The 84-drug training runs are not reported in the paper. Running them needs a
GPU: locally one fit takes hours, and MolFormer-XL's current remote code needs
`transformers>=4.46`. `modal_app.py` has a `cv_repeats_80drug` target that
prepares the cohort once and then runs nine methods x four folds x three seeds:

```bash
modal run modal_app.py --target cv_repeats_80drug
```

This is roughly 100 A10G-hours and is billed to whoever runs it. Nothing in the
paper depends on its output; the support-rule result above is computed from the
evidence audit alone.

### Per-drug utility at 84-drug scale

`results_80drug_summary/` holds the per-drug metrics from retraining the
no-evidence control and ungated fusion on the 84-drug cohort (four folds,
three seeds each). Per-sample predictions are dropped; everything the paper
reports is recomputed from what is here:

```bash
python paper_analysis/utility_at_scale.py --root results_80drug_summary
```

Over the 81 drugs that carry evidence the mean utility is +0.0010 and the
median -0.0006, but the range is -0.0409 to +0.1014: eight drugs lose more
than .01 AUC, eight gain more, and 65 move less. Coverage does not predict
which drugs are harmed (Spearman rho = -0.160, p = 0.153, n = 81).

### The support rule at 84-drug scale

`results_80drug_summary/{adaptive_zero,ood_abstention}/` runs the support rule
itself end-to-end on the larger cohort. It leaves all 143,967 evidence-carrying
rows active and changes none of the 149,442 predictions, so its scores match
ungated fusion to every digit. `adaptive_zero` loses 0.0034 supported AUC
against the no-evidence control (1/4 fold wins, worst-drug regret -0.0658).

```bash
python analyze_cv_repeats.py --root results_80drug_summary \
  --methods zero unnormalized adaptive_zero ood_abstention
```
