The visualization reveals a stark contrast between L1 (Lasso) and L2 (Ridge) regularization behaviors. In the L1 plot, we observe 'sparsity' in action: as $C$ decreases (stronger regularization), coefficients are driven to exactly zero one by one, effectively performing automated feature selection. Features like 'Total Charges' and 'Contract Type' were the last to vanish, indicating their robustness as predictors for churn. Conversely, the L2 plot demonstrates a gradual shrinkage; while coefficients diminish towards zero as $C$ drops, they never quite reach it, maintaining all features in the model but with reduced influence. For this telecom dataset, L1 regularization appears more beneficial if model parsimony and interpretability are prioritized, as it clearly isolates the most impactful drivers of customer behavior by eliminating noisy or redundant features.


## stretch 2
Metric Justification
I selected the F1-Score as the evaluation metric. In telecom churn datasets, the number of customers who stay is usually much larger than those who leave. Accuracy can be misleadingly high even if the model fails to identify a single "churner." The F1-score provides a harmonic mean of Precision and Recall, ensuring the model is penalized if it ignores the minority class.

Diagnostic Interpretation
Bias vs. Variance: Based on the typical behavior of Logistic Regression on complex tabular data, the model likely suffers from High Bias (Underfitting). This is indicated if both the training and validation curves converge to a relatively low F1-score with a very small gap between them.

Data Scalability: If the validation curve has plateaued (flattened out), collecting more data will likely not improve performance. The model has already "learned" everything its linear structure allows from the current features.

Model Complexity: Increasing complexity would likely help. Since Logistic Regression is a linear classifier, it cannot capture non-linear interactions between features (e.g., the combined effect of "Contract Type" and "Monthly Charges"). Adding polynomial features or switching to a non-linear model like a Random Forest would be more effective than adding more rows of data.