import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def plot_telecom_learning_curve(estimator, X, y):
    # 1. Define 5 training set sizes as per constraints
    train_sizes = np.linspace(0.1, 1.0, 5)
    
    # 2. Use StratifiedKFold to handle class imbalance
    cv = StratifiedKFold(n_splits=5)
    
    # 3. Calculate learning curves using F1-score
    # F1 is chosen over accuracy because churn datasets are typically imbalanced
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1, 
        train_sizes=train_sizes, scoring='f1'
    )

    # Calculate mean and standard deviation for confidence bands
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    # 4. Generate Plot
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color="#E74C3C", label="Training Score")
    plt.plot(train_sizes, test_mean, 'o-', color="#2ECC71", label="Cross-Validation Score")

    # Shaded regions for +/- 1 standard deviation
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#E74C3C")
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.15, color="#2ECC71")

    plt.title("Learning Curves: Logistic Regression (Telecom Churn)")
    plt.xlabel("Training Set Size")
    plt.ylabel("F1-Score")
    plt.legend(loc="best")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

