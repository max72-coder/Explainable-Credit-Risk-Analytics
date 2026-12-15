-- 1. Portfolio-level observed default rate
SELECT COUNT(*) AS customers, SUM(default_flag) AS defaults,
       ROUND(100.0 * AVG(default_flag), 2) AS default_rate_pct
FROM customers;
-- 2. Repayment-delay segments and observed default rates
SELECT delay_group, COUNT(*) AS customers, SUM(default_flag) AS defaults,
       ROUND(100.0 * AVG(default_flag), 2) AS default_rate_pct
FROM customers GROUP BY delay_group ORDER BY default_rate_pct DESC;
-- 3. Held-out risk groups and observed outcomes
SELECT risk_group, COUNT(*) AS customers, ROUND(100.0 * AVG(default_flag), 2) AS default_rate_pct,
       ROUND(AVG(risk_score), 4) AS mean_model_score
FROM test_predictions GROUP BY risk_group ORDER BY mean_model_score DESC;
-- 4. Descriptive credit-limit bands
WITH bands AS (
  SELECT CASE WHEN LIMIT_BAL < 50000 THEN 'Under 50k'
              WHEN LIMIT_BAL < 150000 THEN '50k-149k'
              WHEN LIMIT_BAL < 300000 THEN '150k-299k'
              ELSE '300k+' END AS limit_band, default_flag
  FROM customers
) SELECT limit_band, COUNT(*) AS customers, ROUND(100.0*AVG(default_flag),2) AS default_rate_pct
FROM bands GROUP BY limit_band ORDER BY customers DESC;
-- 5. Compare model evaluation statistics
SELECT model, ROUND(roc_auc,4) AS roc_auc, ROUND(average_precision,4) AS average_precision,
       ROUND(recall,4) AS recall, ROUND(precision,4) AS precision, ROUND(f1,4) AS f1
FROM model_metrics ORDER BY roc_auc DESC;
