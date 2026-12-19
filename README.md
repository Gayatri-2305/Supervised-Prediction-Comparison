# Supervised Prediction Comparison

## Purpose and limitations
This beginner project compares regression models for a fictional store's delivery-time estimate and classification models for the built-in wine dataset. It demonstrates model selection with development-set cross-validation and a final evaluation on held-out rows. The synthetic delivery data is deliberately small and invented for learning; neither experiment establishes performance in a real store, logistics system, or laboratory.

## Input and target definitions
- **Regression features:** delivery distance in kilometres, traffic index (0–10), and package weight in kilograms.
- **Regression target:** delivery time in minutes (a continuous numeric value).
- **Classification features:** the 13 numeric measurements in scikit-learn's built-in wine dataset.
- **Classification target:** wine class label (0, 1, or 2), a category rather than a measured quantity.

Regression returns a number because the question is “how many minutes?”. Classification returns a class because the question is “which group?”.

## Algorithms and selection
- Regression: `DummyRegressor`, `LinearRegression`, and a degree-2 polynomial-features + linear-regression pipeline. All use the same development split and 4-fold cross-validation; lowest mean validation MAE is selected.
- Classification: scaled `LogisticRegression`, scaled `KNN (k=5)`, and scaled RBF `SVM`. Scaling is inside each pipeline to avoid leaking validation-fold information. The models use the same stratified development split and 5-fold cross-validation; highest mean validation accuracy is selected.
- The selected model in each task is fitted on all development rows and evaluated once on held-out rows.

## Data provenance
- Regression: 20 self-created synthetic rows in `compare_predictors.py`; no external file or download is required.
- Classification: `load_wine()` from scikit-learn's built-in teaching datasets.

## Dependencies
Python 3.10 or newer is recommended. Dependencies actually used: NumPy and scikit-learn. No internet connection or model download is required when dependencies are installed.

## Folder contents
- `compare_predictors.py` — complete experiment and report generator.
- `test_predictors.py` — behavioral and boundary tests.
- `requirements.txt` — Python dependencies.
- `outputs/actual_output.txt` — actual output from a successful run.
- `outputs/test_report.txt` — actual unit-test report.

## Setup and execution (Windows PowerShell)
Open a terminal in this folder and run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python compare_predictors.py
python -m unittest -v test_predictors.py
```

If PowerShell blocks activation, use Command Prompt and run `.venv\Scripts\activate.bat`, or run the environment's Python executable directly. On macOS/Linux, activate with `source .venv/bin/activate`.

## Expected successful behavior
The script prints and saves the actual validation scores, selected algorithms, held-out metrics/predictions, split sizes, and prediction-shape checks. The exact decimal values can vary slightly across scikit-learn versions. Re-running with the fixed random seed should keep the split reproducible. The tests should finish with `OK`.

## Observations and test cases
1. Compare regression MAE values: the dummy model is a simple mean baseline; linear and polynomial models test whether feature relationships improve on it.
2. Compare classifier validation accuracies before reading the held-out accuracy. Do not choose a model using the held-out labels.
3. A single example must be passed as a 2-D row with shape `(1, number_of_features)` and should produce one prediction.
4. An empty prediction batch is not a meaningful input and is rejected by the estimator; validate non-empty batches in a production wrapper.
5. A wrong number of feature columns causes scikit-learn to raise `ValueError`. Supply the same feature schema used for training.

## Reproducing the supplied walkthrough
The Sheet 3 walkthrough code/input was not included in the message. This folder completes the independent Sheet 5 task using the supplied clarifications (local synthetic data and scikit-learn's built-in wine data). Add the exact Sheet 3 walkthrough as a separate source file if your instructor requires that additional reproduction.
