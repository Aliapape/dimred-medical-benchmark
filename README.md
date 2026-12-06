# Feature Selection or Feature Extraction? A Leakage-Free Benchmark on High-Dimensional Medical Data

Code and complete fold-level results for the study *"Feature Selection or Feature Extraction? A Leakage-Free Comparison of Dimensionality Reduction Methods for High-Dimensional Medical Data"* (Ali Sahib Radhi, manuscript in preparation).

## What the study does

- **Datasets (6, public, OpenML):** WDBC (1510), Arrhythmia (1017), Colon (45087), Leukemia (1104), Prostate (45099), OVA_Breast (1128), with 30 to 12,600 features and 62 to 1,545 samples.
- **Conditions (9):** all features (no reduction); feature selection with the ANOVA filter, mutual information, L1 (lasso) and random-forest importance, plus binary particle swarm optimisation (BPSO); and feature extraction with PCA, FastICA and kernel PCA.
- **Classifiers (3):** linear SVM, RBF SVM and random forest.
- **Protocol:** 5 × 5 repeated stratified cross-validation. Every step (imputation, constant-feature removal, scaling, reduction, classification) is fitted on the training folds only.
- **Leakage experiment:** ANOVA selection performed once on all samples before cross-validation, on the true labels and on five random label permutations.

## Files

| File | Content |
|---|---|
| `dr_lib.py` | Dataset loading (downloaded from OpenML and cached in `data/`), reduction methods (including BPSO), classifiers |
| `run_all.py` | Resumable runner. Writes one JSON file per (dataset, method) to `runs/`, plus the leakage experiment |
| `analyse.py` | Aggregates `runs/` into the result tables below and runs the Friedman, Wilcoxon and Holm tests |
| `runs/*.json` | Raw per-fold results (54 method files and 6 leakage files) |
| `fold_results.csv` | AUC, balanced accuracy, number of dimensions and fit time for every fold |
| `summary.csv`, `auc_table.csv` | Mean AUC and balanced accuracy with bootstrap 95% CIs |
| `rank_tests.csv` | Mean ranks and Wilcoxon / Holm comparisons with all features |
| `stability.csv` | Nogueira stability of the selected feature subsets |
| `leakage.csv` | Proper vs. leaky selection on true and permuted labels |
| `fit_time.csv` | Median pipeline fit time per training fold |
| `dr_results.png` | Figure 1 of the manuscript |
| `run_log_*.txt` | Console logs of the original runs |

## Reproducing

```bash
pip install -r requirements.txt
python run_all.py            # all datasets; or e.g. python run_all.py Colon Leukemia
python analyse.py            # regenerates the CSV tables from runs/
```

`run_all.py` skips any (dataset, method) whose JSON file already exists in `runs/`. Delete `runs/` to rerun from scratch. The datasets are downloaded from OpenML on first use.

## Licence

MIT. See `LICENSE`.
