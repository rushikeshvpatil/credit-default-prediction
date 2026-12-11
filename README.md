# Credit Card Default Prediction

Probability-calibrated default risk prediction, cost-optimal thresholding, SHAP attribution, and subgroup error analysis on the UCI Default of Credit Card Clients dataset.

## Problem & Data

Predicting next-month credit card default allows lenders to weigh the cost of missed defaults against unnecessary customer friction. This project uses the **UCI Default of Credit Card Clients** dataset (`30,000` clients, `22.1%` default rate; majority-class `"nobody defaults"` test accuracy = `0.779`). Undocumented categorical codes (`EDUCATION` in `{0, 5, 6}` and `MARRIAGE = 0`) are folded into their respective `"other"` categories (`4` and `3`).

- **Citation:** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.

## Method

- **Stratified split & CV:** Data is split `80/20` (`24,000` train / `6,000` test) stratified by default status, and models are evaluated with 5-fold `StratifiedKFold` cross-validation on the training set.
- **No class weights:** Models are trained without `class_weight="balanced"` or sample reweighting so output probabilities stay calibrated to the true ~`22.1%` base rate; class imbalance is handled afterward through a cost-optimal probability threshold.
- **Feature engineering:** Six domain features are derived from repayment status (`PAY_0`–`PAY_6`), bill statements (`BILL_AMT1`–`BILL_AMT6`), and payment amounts (`PAY_AMT1`–`PAY_AMT6`): `avg_delay`, `max_delay`, `n_late`, `util`, `avg_util`, and `pay_ratio`. On 5-fold stratified CV, adding these features yielded only a marginal improvement for LightGBM (`0.5621` vs. `0.5611` PR-AUC; `0.7866` vs. `0.7850` ROC-AUC), indicating that most predictive signal is already captured by raw payment status and billing history.

## Results

| Model | CV PR-AUC | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LogReg** | `0.5101` | `0.7575` | `0.7429` | `0.5044` | `0.1426` |
| **RandomForest** | `0.5595` | `0.7859` | `0.7775` | `0.5568` | `0.1351` |
| **LightGBM** | **`0.5621`** | **`0.7866`** | **`0.7825`** | **`0.5631`** | **`0.1343`** |

LightGBM achieves the best scores across all metrics (`0.7825` ROC-AUC, `0.5631` PR-AUC, `0.1343` Brier vs. `0.1723` constant base-rate Brier), beating Logistic Regression substantially while only narrowly outperforming Random Forest (`+0.0050` ROC-AUC, `+0.0063` PR-AUC).

## Cost Analysis

To convert calibrated LightGBM probabilities into binary decisions without threshold leakage, a 5:1 cost ratio is assumed (**missed default `C_FN = 5`, false alarm `C_FP = 1`**). Sweeping thresholds on 5-fold out-of-fold CV probabilities chooses **`T* = 0.150`**, which is then applied once to the held-out test set:

- **Flag nobody (trivial baseline):** `1.106` per client
- **Flag everyone (trivial baseline):** `0.779` per client
- **Default `0.500` threshold:** `0.744` per client (barely better than flagging everyone)
- **Tuned `T* = 0.150` threshold:** **`0.556` per client** (`25.3%` reduction vs. `0.500`; `28.6%` reduction vs. flagging everyone)
- **Test operating point at `T* = 0.150`:** recall **`0.79`**, precision **`0.35`**

## Plots

### Calibration

![Calibration Curve](plots/calibration.png)

LightGBM predicted probabilities closely track the observed default rate across all 10 quantile bins (consistent with its `0.1343` test Brier score).

### Cost vs. Threshold

![CV Cost vs Threshold](plots/cost_vs_threshold.png)

### SHAP Feature Attribution

![SHAP Summary Plot](plots/shap_summary.png)

Top predictors by mean `|SHAP|` across 1,000 sampled test clients are `max_delay` (`0.3465`), `PAY_0` (`0.3155`), `BILL_AMT1` (`0.1323`), `LIMIT_BAL` (`0.1061`), `util` (`0.0963`), `avg_util` (`0.0942`), `PAY_AMT2` (`0.0893`), and `PAY_AMT1` (`0.0858`). Higher `max_delay`, `PAY_0`, and credit utilization (`util`, `avg_util`) are associated with higher predicted default risk, while higher credit limits (`LIMIT_BAL`) and recent payments (`PAY_AMT1`, `PAY_AMT2`) are associated with lower predicted risk. (SHAP reflects model associations, not causation.)

## Subgroup Error Analysis (`T* = 0.150`)

| Group | `n` | Recall | FPR |
| :--- | :---: | :---: | :---: |
| **Male** | `2,402` | `0.818` | `0.448` |
| **Female** | `3,598` | `0.761` | `0.385` |
| **Age < 30** | `1,912` | `0.801` | `0.419` |
| **Age 30–45** | `3,002` | `0.762` | `0.389` |
| **Age 45+** | `1,086` | `0.816` | `0.451` |

Clear performance gaps appear across demographic slices at the shared threshold `T* = 0.150`: Male clients have higher recall (`0.818` vs. `0.761`, a `5.7` percentage-point gap) and higher FPR (`0.448` vs. `0.385`, a `6.3` percentage-point gap) than Female clients, and clients aged `30–45` have lower recall (`0.762`) and lower FPR (`0.389`) than both younger (`Age < 30`: `0.801` / `0.419`) and older (`Age 45+`: `0.816` / `0.451`) clients. Because error rates differ materially across groups (and protected attributes `SEX` and `AGE` remain in the feature set), these numbers do not establish fairness.

## Limitations

- **Assumed cost ratio:** The `5:1` cost ratio is assumed rather than real lender loss data; `T*` changes directly with this ratio.
- **Temporal and geographic scope:** The data covers 2005 Taiwan across a single time window, limiting generalization to modern credit portfolios and other regions.
- **Low precision at `T*`:** Precision at `T* = 0.150` is only `0.35`, so the policy flags many good clients (`65%` of flagged clients do not default).
- **Dataset signal ceiling:** Tabular models on this dataset plateau around `0.78` ROC-AUC (`0.7825` achieved here).
- **Protected attributes (`SEX`, `AGE`, `MARRIAGE`):** `SEX` is included as a model input here; a real lender usually cannot use sex in credit decisions, so `SEX` would be dropped (and `AGE` and `MARRIAGE` audited against fair-lending requirements) in production.

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/credit_default.ipynb
```
