```python
"""Owner: Member 7 (Evaluation).
Every modeler calls evaluate_model() so results are comparable.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    balanced_accuracy_score,
)

# Support direct import and module import
try:
    from config import CV_FOLDS, SEED, RESULTS_DIR
except ImportError:
    from src.config import CV_FOLDS, SEED, RESULTS_DIR


def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test):
    """
    Cross-validate on training data.
    Fit final model on training data.
    Evaluate on held-out test data.

    Recall is the priority metric for dengue screening.
    """

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    # Cross-validation only on training data
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=["recall", "roc_auc"],
        n_jobs=-1
    )

    # Fit final model using all training data
    pipeline.fit(X_train, y_train)

    # Probability of dengue-positive class
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Standard threshold
    threshold = 0.50

    predictions = (probabilities >= threshold).astype(int)

    # Confusion matrix: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    result = {
        "name": name,

        "cv_recall": cv_results["test_recall"].mean(),

        "cv_roc_auc": cv_results["test_roc_auc"].mean(),

        "cv_roc_auc_std": cv_results["test_roc_auc"].std(),

        "test_accuracy": accuracy_score(
            y_test, predictions
        ),

        "test_precision": precision_score(
            y_test, predictions, zero_division=0
        ),

        "test_recall": recall_score(
            y_test, predictions, zero_division=0
        ),

        "test_f1": f1_score(
            y_test, predictions, zero_division=0
        ),

        "test_roc_auc": roc_auc_score(
            y_test, probabilities
        ),

        "test_specificity": specificity,

        "test_balanced_acc": balanced_accuracy_score(
            y_test, predictions
        ),

        "threshold": threshold,

        "confusion_matrix": cm.tolist()
    }

    return result


def save_result(result):
    """
    Append or replace one model's row in the shared
    results/model_results.csv table.
    """

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = RESULTS_DIR / "model_results.csv"

    new_row = pd.DataFrame([result])

    # Read existing results if available
    if output_file.exists():

        existing = pd.read_csv(output_file)

        # Replace old row for same model
        existing = existing[
            existing["name"] != result["name"]
        ]

        updated = pd.concat(
            [existing, new_row],
            ignore_index=True
        )

    else:

        updated = new_row

    updated.to_csv(
        output_file,
        index=False
    )

    print("Saved evaluation results:", output_file)


def plot_roc(results_or_models, X_test, y_test):
    """
    Plot ROC curves for all supplied fitted models.

    results_or_models should be a dictionary:
    {
        "Logistic Regression": fitted_pipeline,
        "KNN": fitted_pipeline,
        "Naive Bayes": fitted_pipeline
    }
    """

    plt.figure(figsize=(8, 6))

    for name, model in results_or_models.items():

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        fpr, tpr, thresholds = roc_curve(
            y_test,
            probabilities
        )

        auc_score = roc_auc_score(
            y_test,
            probabilities
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} (AUC = {auc_score:.3f})"
        )

    # Random classifier reference
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate (Recall)")

    plt.title("ROC Curve - Dengue Model Comparison")

    plt.legend(loc="lower right")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.show()
```
