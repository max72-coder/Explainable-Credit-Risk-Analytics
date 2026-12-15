# Executive research report

Independent educational case study | UCI Taiwan credit-card dataset (2005).

## Objective
Evaluate next-month default-score ranking using historical financial behaviour, not make lending decisions.

## Method
30,000 records; 25 financial features, including six engineered features. Demographic fields and ID excluded. Stratified 60/20/20 training, validation and test split with fixed seed. Model selected by validation ROC-AUC and threshold tuned for validation F1. No test-based threshold tuning.

## Findings
- Observed overall default rate: 22.12%.
- Selected model: Random Forest; test ROC-AUC 0.778, average precision 0.556, F1 0.542, recall 56.82%, precision 51.89%, Brier score 0.135.
- Validation-selected threshold: 0.28; test false negatives 573, false positives 699.
- Highest validation permutation importance: PAY_0 (ROC-AUC decrease 0.0313); not a causal claim.
- Test group observed default rates: Lower: 7.42% (n=2009), Middle: 16.02% (n=1991), Higher: 42.95% (n=2000).

## Interpretation and limitations
Historical Taiwan cohort, not Bank of Baroda data; random split is not out-of-time validation. Scores may be miscalibrated. The flag is an analytical threshold, not a lending action. Demographic audit is descriptive and does not prove fairness. Credit limits and other variables can encode indirect demographic information. Repayment-status codes 0 and -2 are retained without assigning undocumented meanings. Feature importance is not causality. No capital, LGD, EAD or expected-loss model is claimed.

## Source
Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. CC BY 4.0. Raw data downloaded from https://archive.ics.uci.edu/static/public/350/data.csv; columns renamed and derived financial features added.
