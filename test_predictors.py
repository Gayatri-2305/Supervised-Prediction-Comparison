import unittest
import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


class PredictionBehaviorTests(unittest.TestCase):
    def test_single_regression_prediction_has_one_value(self):
        X = np.array([[1.0], [2.0], [3.0], [4.0]])
        y = np.array([10.0, 20.0, 30.0, 40.0])
        model = LinearRegression().fit(X, y)
        prediction = model.predict(np.array([[2.5]]))
        self.assertEqual(prediction.shape, (1,))
        self.assertAlmostEqual(float(prediction[0]), 25.0, places=6)

    def test_wine_classifier_outputs_allowed_labels(self):
        wine = load_wine()
        X_train, X_test, y_train, y_test = train_test_split(
            wine.data, wine.target, test_size=0.2, random_state=42, stratify=wine.target
        )
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
        model.fit(X_train, y_train)
        prediction = model.predict(X_test[:3])
        self.assertEqual(prediction.shape, (3,))
        self.assertTrue(set(prediction).issubset(set(wine.target)))

    def test_empty_batch_is_not_silently_accepted_by_estimator(self):
        wine = load_wine()
        model = LinearRegression().fit(wine.data, wine.target)
        with self.assertRaises(ValueError):
            model.predict(np.empty((0, wine.data.shape[1])))


if __name__ == "__main__":
    unittest.main()
