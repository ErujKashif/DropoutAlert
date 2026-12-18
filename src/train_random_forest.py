import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from src.preprocessing import get_train_test_data, build_preprocessor
from src.utils import evaluate_and_save, PLOTS_DIR


def train():
    X_train, X_test, y_train, y_test = get_train_test_data()
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))
    ])

    param_grid = {
        "clf__n_estimators": [200, 300],
        "clf__max_depth": [8, 12, None],
        "clf__min_samples_leaf": [5, 10],
        "clf__class_weight": ["balanced", "balanced_subsample"]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    metrics = evaluate_and_save(
        "Random Forest", best_model,
        grid.best_score_, grid.best_params_, X_test, y_test
    )

    # Save Top-12 Feature Importance Plot (Proposal Section 7)
    feat_names = best_model.named_steps["prep"].get_feature_names_out()
    importances = best_model.named_steps["clf"].feature_importances_
    fi_df = pd.DataFrame({"Feature": feat_names, "Importance": importances}).sort_values(
        by="Importance", ascending=False
    ).head(12)

    plt.figure(figsize=(9, 5.5))
    sns.barplot(data=fi_df, x="Importance", y="Feature", palette="magma")
    plt.title("Top 12 Most Predictive Features (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "4_feature_importance.png"), dpi=300)
    plt.close()

    return metrics


if __name__ == "__main__":
    train()