# explanation-privacy-stability

A small preliminary experiment on how feature attributions and predictive performance change under lightweight data perturbations on tabular data.

> **Scope:** none of the transformations here provides differential privacy or a formal privacy guarantee for a released dataset. This project does not measure privacy risk (for example, no re-identification or membership-inference attack).

## Research Question

How stable are global feature attributions, and how much predictive performance is retained, when a small tabular dataset is perturbed by Gaussian noise, binning, k-anonymity-style age generalisation, or removal of a subgroup from training? Are the changes larger than those caused by resampling the training data alone?

## Dataset

UCI Heart Disease, processed Cleveland subset (13 features; target `num > 0`). The notebook tries, in order:

1. `data/heart_cleveland.csv`: header row with `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, num`; missing values empty or `?`.
2. Download of `processed.cleveland.data` from the UCI archive.
3. **Offline fallback:** a deterministic synthetic table (303 rows, seed 42) with the same schema.

The synthetic table only checks that the code runs. Its results say nothing about heart disease or real patients. The source and a data hash are printed, and the source appears in the figure title.

## Methodology

**Leakage-free pipeline**

- Stratified 75/25 train/test split (`random_state=42`) before any fitting.
- Imputers, scaler, one-hot encoder, noise scale, bin edges and age bands are fitted on train only.
- No hyperparameter tuning. Test labels are used only for evaluation and permutation importance.

**Models:** logistic regression and random forest.

**Perturbation regimes**

| Regime | Levels | Applied to |
|---|---|---|
| Gaussian noise on 5 numeric features | 0.1, 0.25, 0.5 × train std; 5 seeds (42–46) | train and test |
| Quantile binning of numeric features | 16, 8, 4 bins | train and test |
| Age generalisation, quasi-identifiers (`age`, `sex`) | target k = 5, 10, 20 (enforced on train; test k reported) | train and test |
| Subgroup drop | female; age < 45; age ≥ 60 | train only |
| Bootstrap reference (not a perturbation of values) | 5 resamples | train only |

**Metrics**

- Utility: test accuracy and ROC-AUC (plus per-subgroup values for the drop checks).
- Stability against the unperturbed baseline: top-5 Jaccard overlap and Spearman rank correlation.
- Attributions: permutation importance, and native importance (linear contributions or impurity).

## Preliminary Results

| Regime (strongest level) | Model | Accuracy | ROC-AUC | Top-5 Jaccard (permutation) | Spearman (permutation) |
|---|---|---|---|---|---|
| Baseline | LogReg | [TBD — run notebook] | [TBD — run notebook] | 1 by definition | 1 by definition |
| Baseline | RF | [TBD — run notebook] | [TBD — run notebook] | 1 by definition | 1 by definition |
| Noise 0.5 | LogReg | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] |
| Noise 0.5 | RF | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] |
| 4 bins | LogReg | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] |
| 4 bins | RF | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] |
| k = 20 | LogReg | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] |
| k = 20 | RF | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] |
| Bootstrap reference | LogReg | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] |
| Bootstrap reference | RF | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] | [TBD — run notebook] |

Data source used: [TBD — run notebook]. Subgroup-drop findings: [TBD — run notebook].

The notebook saves `figures/stability_vs_utility.png`.

## Limitations

- **Small sample.** One dataset and one split with a small test set; estimates have high variance, especially for subgroups.
- **Not formal privacy.** Added noise is not calibrated to any sensitivity or privacy budget. k-anonymity here covers only `age` and `sex` on the training split, and does not address attribute disclosure or linkage through other columns.
- **Narrow uncertainty estimates.** Seeds capture noise-draw and resampling variation, not split-to-split variation. Binning, k and subgroup regimes are single runs.
- **Attribution caveats.** Permutation importance is unreliable with correlated features, and near-zero importances can reorder by chance. Stability is not faithfulness or correctness.
- **Confounded subgroup checks.** Dropping a subgroup also changes training size and class balance.
- **Preliminary scope.** Findings are exploratory and not suitable for clinical or compliance decisions.

## How to reproduce

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace explanation_privacy_stability.ipynb
```

Or open the notebook with `jupyter lab` and run all cells. Python 3.10 or later is assumed. Numbers may differ slightly across library versions and platforms.
