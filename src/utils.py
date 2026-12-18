import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

PLOTS_DIR = os.path.join("outputs", "plots")
MODELS_DIR = os.path.join("outputs", "saved_models")
RESULTS_CSV = os.path.join("outputs", "model_comparison.csv")


def evaluate_and_save(
    model_name: str,
    best_estimator,
    best_cv_f1: float,
    best_params: dict,
    X_test,
    y_test,
    threshold: float = 0.50
) -> dict:
    """Evaluates a tuned pipeline on the test set, saves model & confusion matrix, and updates CSV."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    y_prob = best_estimator.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "Model": model_name,
        "Threshold": threshold,
        "Best_CV_F1": round(best_cv_f1, 4),
        "Test_Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Dropout_Precision": round(precision_score(y_test, y_pred), 4),
        "Dropout_Recall": round(recall_score(y_test, y_pred), 4),
        "Dropout_F1": round(f1_score(y_test, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Best_Params": str(best_params)
    }

    # Save trained pipeline
    safe_name = model_name.lower().replace(" ", "_")
    joblib.dump(best_estimator, os.path.join(MODELS_DIR, f"{safe_name}.joblib"))

    # Save individual Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Dropout"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{model_name} Confusion Matrix\n(F1: {metrics['Dropout_F1']:.3f} | Recall: {metrics['Dropout_Recall']:.3f})")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"cm_{safe_name}.png"), dpi=300)
    plt.close()

    # Upsert row into master comparison CSV
    if os.path.exists(RESULTS_CSV):
        df_res = pd.read_csv(RESULTS_CSV)
        df_res = df_res[df_res["Model"] != model_name]
        df_res = pd.concat([df_res, pd.DataFrame([metrics])], ignore_index=True)
    else:
        df_res = pd.DataFrame([metrics])

    df_res = df_res.sort_values(by="Dropout_F1", ascending=False)
    df_res.to_csv(RESULTS_CSV, index=False)

    print(f"\n[{model_name}] Results:")
    for k, v in metrics.items():
        if k != "Best_Params":
            print(f"  {k}: {v}")

    return metrics