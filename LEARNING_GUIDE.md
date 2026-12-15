# Understand the project before putting it on a resume

- **Default:** the target is whether a customer defaulted in the next month; 1 = yes, 0 = no. The historical dataset is from Taiwan, not a real Bank of Baroda portfolio.
- **Feature engineering:** turn financial records into indicators like number of months with positive repayment-delay codes and balance-to-credit-limit ratios. The latest bill divided by credit limit is a statement-based utilization proxy, not an exact balance exposure.
- **Logistic Regression:** learns a weighted combination of inputs and maps it to a 0-1 score. Standardization puts the features on comparable scales. Coefficients reflect conditional model associations, not causality.
- **Random Forest:** combines many decision trees to learn nonlinear patterns. Depth and leaf limits constrain complexity.
- **Train/validation/test:** learn on training data, select the model and threshold on validation data, report final metrics on the independent test data.
- **ROC-AUC:** ability to rank positive cases above negatives; 0.5 corresponds to random ranking. Average precision summarizes precision-recall performance, useful for imbalance.
- **Precision:** among flagged test records, what fraction actually defaulted? **Recall:** of actual defaults, what fraction was flagged? **F1:** harmonic mean of precision and recall. **Brier score:** mean squared error of the predicted probability; lower is better.
- **Threshold:** a score boundary chosen on validation data to maximize F1, an educational objective. It is not a bank policy.
- **Permutation importance:** shuffle a feature in validation data and see how much ROC-AUC decreases. Correlation can distort individual feature importance.
- **Risk groups:** score tertiles defined on validation and applied to test. They are relative analytical groups, not real lending categories.
- **Fairness:** age and sex are not used as model inputs; group metrics are diagnostic only. Exclusion does not establish fairness.

After running the code, open the dashboard and executive report. Explain the selected model, its actual measured ROC-AUC, recall, the most important feature and the project's limitations in your own words. Execute the SQL queries independently. Do not claim you built components you have not run or cannot explain.
