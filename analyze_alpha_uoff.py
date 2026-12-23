"""Per-drug alpha vs U_off (fixed-checkpoint, same-weights) alongside U_train.

Reads the already-saved held-out-drug fixed-checkpoint corruption artifacts
(4 folds x 3 seeds, seeds 50-52, same OOD-abstention checkpoints used
elsewhere in the paper) and computes, per supported drug:
  - mean applied alpha under the observed condition
  - U_off(d) = AUC[observed] - AUC[zero]  (same checkpoint, evidence off)
and merges it with the already-computed U_train(d) from
paper_artifacts/advisor_revision_20260922/per_drug.csv (heldout3 column,
independently trained no-evidence baseline). No retraining; reads stored
artifacts only.
"""
from pathlib import Path
import hashlib
import json
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent
CORRUPTION_DIR = BASE / "checkpoints" / "pretrained_pair_fixed_corruption" / "full_4fold_3seed"
PER_DRUG_CSV = BASE / "paper_artifacts" / "advisor_revision_20260922" / "per_drug.csv"
OUT_DIR = BASE / "paper_artifacts" / "advisor_revision_20260922"


def main() -> None:
    global BASE, CORRUPTION_DIR, PER_DRUG_CSV, OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=BASE)
    parser.add_argument('--utility-csv', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    BASE = args.project_root.resolve()
    CORRUPTION_DIR = BASE / 'checkpoints/pretrained_pair_fixed_corruption/full_4fold_3seed'
    PER_DRUG_CSV = args.utility_csv or BASE / 'paper_artifacts/advisor_revision_20260922/per_drug.csv'
    OUT_DIR = args.output or BASE / 'paper_artifacts/advisor_revision_20260922'
    manifest = {}
    rows = []
    for fold in range(4):
        p = CORRUPTION_DIR / f"fold_{fold}.results.json"
        manifest[str(p.relative_to(BASE))] = hashlib.sha256(p.read_bytes()).hexdigest()
        payload = json.loads(p.read_text())
        seeds = [r['seed'] for r in payload['runs']]
        if sorted(seeds) != [50, 51, 52]:
            raise ValueError(f'{p}: expected exactly seeds 50, 51, 52; got {seeds}')
        for run in payload["runs"]:
            seed = run["seed"]
            result = run["result"]
            obs = result["conditions"]["observed"]["per_drug"]
            zero = result["conditions"]["zero"]["per_drug"]
            if set(obs) != set(zero):
                raise ValueError(f'{p}: observed/zero drug membership differs')
            for drug, v in obs.items():
                if not v.get("evidence_supported"):
                    continue
                rows.append(
                    dict(
                        fold=fold,
                        seed=seed,
                        drug=drug,
                        alpha=v["mean_alpha"],
                        auc_observed=v["auc"],
                        auc_zero=zero[drug]["auc"],
                        u_off=v["auc"] - zero[drug]["auc"],
                    )
                )
    df = pd.DataFrame(rows)
    assert df.groupby("drug")["fold"].nunique().eq(1).all(), "a supported drug spans >1 fold"
    per_drug = df.groupby("drug", as_index=False).agg(
        alpha=("alpha", "mean"), u_off=("u_off", "mean")
    )

    train_df = pd.read_csv(PER_DRUG_CSV)
    u_train = train_df[train_df.method == "ood_abstention"].pivot(
        index="drug", columns="protocol", values="utility"
    )["heldout3"]
    if len(per_drug) != 8 or set(per_drug.drug) != set(u_train.index):
        raise ValueError('Expected the same eight supported drugs in both comparisons')
    per_drug = per_drug.merge(u_train.rename("u_train"), left_on="drug", right_index=True)
    per_drug = per_drug.sort_values("drug").reset_index(drop=True)

    rho_off, p_off = spearmanr(per_drug["alpha"], per_drug["u_off"])
    rho_train, p_train = spearmanr(per_drug["alpha"], per_drug["u_train"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_drug.to_csv(OUT_DIR / "alpha_uoff_per_drug.csv", index=False)
    (OUT_DIR / "alpha_uoff_hashes.json").write_text(json.dumps(manifest, indent=2))

    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Drug & Mean $\alpha$ & $U_{\mathrm{off}}$ & $U_{\mathrm{train}}$\\",
        r"\midrule",
    ]
    for _, r in per_drug.iterrows():
        lines.append(
            f"{r['drug'].capitalize()} & {r['alpha']:.4f} & {r['u_off']:+.4f} & {r['u_train']:+.4f}"
            + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "alpha_uoff_table.tex").write_text("\n".join(lines))

    print(per_drug.round(4).to_string(index=False))
    print(f"Spearman(alpha, U_off): rho={rho_off:.3f}, p={p_off:.3f}, n={len(per_drug)}")
    print(f"Spearman(alpha, U_train): rho={rho_train:.3f}, p={p_train:.3f}, n={len(per_drug)}")


if __name__ == "__main__":
    main()
