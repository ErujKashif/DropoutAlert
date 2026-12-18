import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from src.preprocessing import get_train_test_data, build_preprocessor
from src.utils import evaluate_and_save


def train():
    X_train, X_test, y_train, y_test = get_train_test_data()
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", KNeighborsClassifier(n_jobs=-1))
    ])

    param_grid = {
        "clf__n_neighbors": [11, 15, 21],
        "clf__weights": ["uniform", "distance"],
        "clf__metric": ["euclidean", "manhattan"]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=True)
    grid.fit(X_train, y_train)

    # Threshold=0.35 compensates for KNN lacking class_weight='balanced'
    return evaluate_and_save(
        "KNN", grid.best_estimator_,
        grid.best_score_, grid.best_params_, X_test, y_test,
        threshold=0.35
    )


if __name__ == "__main__":
    train()