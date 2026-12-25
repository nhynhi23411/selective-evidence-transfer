# Repeated held-out-drug fusion benchmark (4 folds x 3 training seeds)

All 22 Tier-2 drugs occur in exactly one test fold; each fold contains two of the eight evidence-supported drugs. Fold metrics are first averaged over three matched training seeds, then compared across four folds.

| Method | Macro-AUC | Supported macro-AUC | Unsupported macro-AUC | Worst supported-drug regret |
|---|---:|---:|---:|---:|
| zero | 0.5989 | 0.5994 | 0.5839 | +0.0000 |
| unnormalized | 0.5987 | 0.6003 | 0.5542 | -0.0409 |
| adaptive_zero | 0.5942 | 0.5959 | 0.5460 | -0.0658 |
| ood_abstention | 0.5987 | 0.6003 | 0.5542 | -0.0409 |

| Method vs zero | Supported delta (95% fold-bootstrap CI) | Fold wins | Wilcoxon p |
|---|---:|---:|---:|
| unnormalized | +0.0010 [+0.0001, +0.0023] | 4/4 | 0.1250 |
| adaptive_zero | -0.0034 [-0.0077, -0.0003] | 1/4 | 0.2500 |
| ood_abstention | +0.0010 [+0.0001, +0.0023] | 4/4 | 0.1250 |

Across all test drugs, OOD abstention changes macro-AUC by -0.0001 [-0.0028, +0.0020]. On unsupported drugs the delta is +nan [+nan, +nan]. The worst matched run-level overall delta is -0.0078; run-level values are diagnostic only because folds, not seeds, are the independent comparison units.

| Supported drug | OOD minus zero AUC |
|---|---:|
| at7867 | +0.0012 |
| axitinib | +0.0072 |
| azd1480 | -0.0004 |
| bi-2536 | +0.0018 |
| cabozantinib | -0.0061 |
| crizotinib | -0.0024 |
| dactolisib | -0.0007 |
| erlotinib | -0.0011 |
| lapatinib | -0.0011 |
| linifanib | +0.0009 |
| masitinib | -0.0037 |
| mk-2206 | -0.0052 |
| niraparib | +0.0001 |
| pd173074 | +0.0009 |
| pf-00299804 | -0.0047 |
| refametinib | +0.0362 |
| rucaparib | -0.0013 |
| savolitinib | -0.0016 |
| selumetinib | +0.0027 |
| sorafenib | -0.0125 |
| ulixertinib | -0.0065 |
| azd8055 | -0.0022 |
| azd8186 | -0.0060 |
| cudc-101 | +0.1014 |
| doramapimod | -0.0006 |
| entinostat | +0.0016 |
| entospletinib | +0.0001 |
| gsk690693 | +0.0025 |
| ic-87114 | +0.0001 |
| palbociclib | +0.0055 |
| pd0325901 | -0.0280 |
| pemetrexed | +0.0009 |
| pilaralisib | -0.0038 |
| ponatinib | -0.0051 |
| saracatinib | +0.0058 |
| seliciclib | +0.0001 |
| tamoxifen | -0.0170 |
| torin 2 | +0.0002 |
| trametinib | +0.0386 |
| vorinostat | -0.0409 |
| zm447439 | +0.0064 |
| (5z)-7-oxozeaenol | -0.0090 |
| apitolisib | -0.0026 |
| azd4547 | +0.0051 |
| bms-754807 | -0.0041 |
| bosutinib | -0.0065 |
| dabrafenib | -0.0077 |
| dasatinib | +0.0749 |
| gefitinib | +0.0181 |
| gsk1059615 | +0.0037 |
| omipalisib | -0.0033 |
| osimertinib | -0.0172 |
| pazopanib | -0.0000 |
| pha-665752 | +0.0021 |
| pi-103 | +0.0017 |
| quizartinib | -0.0082 |
| ruxolitinib | -0.0286 |
| sch772984 | -0.0138 |
| sunitinib | +0.0060 |
| taselisib | +0.0105 |
| zstk474 | -0.0196 |
| afatinib | -0.0033 |
| alectinib | -0.0024 |
| at13148 | -0.0068 |
| azd3759 | +0.0014 |
| azd8835 | -0.0006 |
| belinostat | +0.0009 |
| buparlisib | +0.0024 |
| capivasertib | -0.0002 |
| flavopiridol | -0.0001 |
| ibrutinib | -0.0017 |
| idelalisib | -0.0017 |
| mitoxantrone | -0.0070 |
| mk-8776 | +0.0018 |
| nilotinib | -0.0055 |
| pictilisib | -0.0016 |
| plx-4720 | -0.0001 |
| sapitinib | +0.0282 |
| staurosporine | +0.0148 |
| uprosertib | -0.0016 |
| xmd8-92 | -0.0051 |

OOD-abstention gate-versus-utility across eight supported drugs: Spearman rho=-0.152, p=0.175.

Interpretation: zero is the matched no-evidence baseline; OOD abstention suppresses evidence density outside training support. The positive supported-drug delta together with a negative unsupported-drug delta indicates a training-level spillover: unsupported test drugs receive no evidence at inference, but their shared predictor was trained jointly with evidence-supported drugs. Thus the current result supports selective evidence utility and residual negative transfer, not an overall performance claim or complete safety. Four folds are sufficient for a directional mechanism result, not a definitive population-level significance claim. The per-drug table and worst-case regret are therefore primary alongside the mean.
