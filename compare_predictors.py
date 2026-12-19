from pathlib import Path
import json
import numpy as np
import sklearn
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def regression_experiment():
    # Synthetic fictional delivery data: distance (km), traffic index (0-10),
    # package weight (kg) -> delivery time (minutes).
    X = np.array([
        [1, 2, 1], [2, 3, 2], [3, 1, 1], [4, 5, 3], [5, 4, 2],
        [6, 7, 4], [7, 3, 3], [8, 8, 5], [9, 6, 4], [10, 9, 6],
        [11, 5, 5], [12, 7, 7], [13, 4, 6], [14, 9, 8], [15, 8, 7],
        [16, 6, 9], [17, 10, 8], [18, 7, 10], [19, 9, 9], [20, 8, 10]
    ], dtype=float)
    y = np.array([18, 22, 24, 29, 31, 39, 38, 47, 49, 58,
                  57, 65, 64, 76, 78, 80, 91, 89, 99, 103], dtype=float)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "PolynomialRegression_degree_2": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False), LinearRegression()
        ),
    }

    lines = []
    lines.append("REGRESSION: fictional delivery-time estimation")
    lines.append(f"Features: distance_km, traffic_index_0_to_10, package_weight_kg")
    lines.append("Target: delivery_time_minutes (numeric)")
    lines.append(f"Rows: total={len(X)}, development={len(X_dev)}, held_out={len(X_test)}")
    lines.append("Validation: 4-fold CV on development rows; lower MAE is better.")
    scores = {}
    for name, model in models.items():
        cv_mae = -cross_val_score(model, X_dev, y_dev, cv=cv,
                                  scoring="neg_mean_absolute_error")
        scores[name] = float(cv_mae.mean())
        lines.append(f"{name}: CV MAE={cv_mae.mean():.3f} +/- {cv_mae.std():.3f}")

    selected_name = min(scores, key=scores.get)
    selected = models[selected_name]
    selected.fit(X_dev, y_dev)
    pred = selected.predict(X_test)
    lines.append(f"Selected model: {selected_name}")
    lines.append(f"Held-out MAE={mean_absolute_error(y_test, pred):.3f}")
    lines.append(f"Held-out RMSE={mean_squared_error(y_test, pred) ** 0.5:.3f}")
    lines.append(f"Held-out R2={r2_score(y_test, pred):.3f}")
    lines.append("Held-out examples (actual -> predicted minutes):")
    for actual, estimate in zip(y_test, pred):
        lines.append(f"  {actual:.1f} -> {estimate:.1f}")
    lines.append(f"Prediction shape check: {pred.shape} (expected ({len(y_test)},))")
    return lines, selected_name


def classification_experiment():
    data = load_wine()
    X, y = data.data, data.target
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
        ),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }
    lines = []
    lines.append("CLASSIFICATION: built-in scikit-learn wine dataset")
    lines.append(f"Features: {X.shape[1]} numeric wine measurements; target: wine class (0, 1, 2)")
    lines.append(f"Rows: total={len(X)}, development={len(X_dev)}, held_out={len(X_test)}")
    lines.append("Validation: 5-fold CV accuracy on development rows; higher is better.")
    scores = {}
    for name, model in models.items():
        cv_acc = cross_val_score(model, X_dev, y_dev, cv=cv, scoring="accuracy")
        scores[name] = float(cv_acc.mean())
        lines.append(f"{name}: CV accuracy={cv_acc.mean():.3f} +/- {cv_acc.std():.3f}")

    selected_name = max(scores, key=scores.get)
    selected = models[selected_name]
    selected.fit(X_dev, y_dev)
    pred = selected.predict(X_test)
    lines.append(f"Selected model: {selected_name}")
    lines.append(f"Held-out accuracy={accuracy_score(y_test, pred):.3f}")
    lines.append(f"Prediction shape check: {pred.shape} (expected ({len(y_test)},))")
    lines.append(f"Allowed predicted classes: {sorted(set(pred.tolist()))}")
    lines.append("First 10 held-out examples (actual -> predicted class):")
    for actual, estimate in list(zip(y_test, pred))[:10]:
        lines.append(f"  {int(actual)} -> {int(estimate)}")
    return lines, selected_name


def main():
    reg_lines, reg_selected = regression_experiment()
    cls_lines, cls_selected = classification_experiment()
    report = [
        "SUPERVISED PREDICTION COMPARISON — ACTUAL RUN",
        f"Python package: scikit-learn {sklearn.__version__}",
        "",
        *reg_lines,
        "",
        *cls_lines,
        "",
        "OBSERVATIONS",
        "- Regression predicts a numeric delivery-time estimate in minutes.",
        "- Classification predicts one of the wine dataset's discrete class labels.",
        "- Validation scores are used for model choice; held-out rows are evaluated only after selection.",
        "- These small teaching experiments do not establish real delivery or wine-lab performance.",
        "",
        "BOUNDARY / FAILURE CHECKS",
        "- Empty feature input: a fitted scikit-learn estimator cannot make a meaningful prediction from zero feature rows; callers should reject empty batches before prediction.",
        "- Single-row prediction: reshape one example to (1, n_features); expected prediction shape is (1,).",
        "- Input feature count mismatch: scikit-learn raises a ValueError; the caller must supply the same feature columns used during fitting.",
    ]
    output = "\n".join(report) + "\n"
    (OUT / "actual_output.txt").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
