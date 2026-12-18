import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from src.preprocessing import get_train_test_data, build_preprocessor
from src.utils import evaluate_and_save


def train():
    X_train, X_test, y_train, y_test = get_train_test_data()
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", DecisionTreeClassifier(random_state=42))
    ])

    param_grid = {
        "clf__max_depth": [4, 6, 8, 12],
        "clf__min_samples_leaf": [10, 25, 50],
        "clf__class_weight": [None, "balanced"]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
    grid.fit(X_train, y_train)

    return evaluate_and_save(
        "Decision Tree", grid.best_estimator_,
        grid.best_score_, grid.best_params_, X_test, y_test
    )


if __name__ == "__main__":
    train()