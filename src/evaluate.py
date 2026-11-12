"""Owner: Member 7 (Evaluation). Every modeler calls evaluate_model() so results are comparable."""
from config import CV_FOLDS, SEED, RESULTS_DIR


def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test) -> dict:
    """Cross-validate on the training set and score on the test set.
    Return a dict with: name, cv_recall, cv_roc_auc, test_accuracy, test_precision,
    test_recall, test_f1, test_roc_auc, confusion_matrix.
    Recall (sensitivity) is the priority metric for dengue screening."""
    # TODO
    raise NotImplementedError


def save_result(result: dict) -> None:
    """Append/replace this model's row in results/model_results.csv."""
    # TODO
    raise NotImplementedError


def plot_roc(results_or_models, X_test, y_test):
    """ROC curves of all models on one figure."""
    # TODO
    raise NotImplementedError
