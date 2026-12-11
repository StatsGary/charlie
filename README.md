# CHARLIE (Combined Alpha-weighted Random Forest Layered Inference Ensemble)

![CHARLIE logo](fig/CHARLIE_logo.png)

[![GitHub Actions](https://github.com/StatsGary/charlie/actions/workflows/python-package.yml/badge.svg)](https://github.com/StatsGary/charlie/actions/workflows/python-package.yml)
[![codecov](https://codecov.io/gh/StatsGary/charlie/branch/main/graph/badge.svg)](https://codecov.io/gh/StatsGary/charlie)

[![PyPI version](https://badge.fury.io/py/charliepy.svg)](https://pypi.org/project/charliepy/)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/release/python-3140/)

CHARLIE is an acronym that encapsulates the core process of this model. Standing for:

- Combined: blending two modeling techniques (Random Forest & Neural Networks)
- Alpha-weighted: the learnable parameter that controls the blending $a$
- Random Forest: used for feature extraction
- Layered: the structure of the neural network contains multiple layers
- Inference Ensemble: Final predictive ensemble combining RF and NN outputs.

Why it is really called CHARLIE? I am sure only my son knows that ❤️.


## Installation

CHARLIE requires Python 3.10 or later. Install it from [PyPI](https://pypi.org/project/charliepy/):

```bash
pip install charliepy
```

The PyPI package is called `charliepy`, but you import it as `charlie`:

```python
from charlie.models.ensemble import CHARLIE
```

Optional extras:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `viz` | `seaborn` | Forecast plots from `charlie.charlie_foresight.forecast_runner` |
| `dev` | `pytest`, `pytest-cov`, `black`, `ruff` | Running the test suite and contributing |

```bash
pip install "charliepy[viz]"
```

## Overview

The CHARLIE class implements a hybrid ML model that combines: 
- **Random Forest (RF)** for feature importance ranking and initial predictions
- **Feedforward Neural Network (NN)** for learning non-linear relationships on selected top features
- **Learnable weighting parameter** that blends predictions from both models


## Model architecture

Consists of two models: 

- Random Forest trained on the entire feature set and outputs either class probs or continuous predictions. 
- Neural Network - built after using a reduced features set based on RF feature importance


## Training Process

1. **Random Forest Training**:

    * Trained on full feature set (all our $X$ features)
    * Outputs the importance $I$ of each feature i.e. how much each feature affects the prediction
2. Feature Selection:

    * Select top `selected_features` based on their importance $I$
3. Neural Network Building:
    * NN input dimension is those `selected features`
    * These are configured according to the number of `hidden_layers` passed as a Tuple to the Neural Network
4. Neural Network Training:

* Loss Function:
    
    - **Classification**: Cross Entropy Loss (https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

    - **Regression**: Mean Squared Error Loss (https://pytorch.org/docs/stable/generated/torch.nn.MSELoss.html)

* Optimiser: ADAM (https://pytorch.org/docs/stable/generated/torch.optim.Adam.html)

* Training updates both:

    - NN weights $\theta{}_{NN}$ 
    - Blending parameter $\alpha$


## Mathematical Formulation Summary

$$\hat{\mathbf{y}} = \alpha\cdot f_\text{RF}(\mathbf{X})+(1-\alpha) \cdot f_\text{NN}(\mathbf{X}_\text{top})$$

where:
- $\alpha$ is trained alongside $\text{NN}$ parameters
- $f_\text{RF}$ is trained first

## How to use CHARLIE? 

The first step, we will gather the imports that we need:

```python
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from charlie.models.ensemble import CHARLIE
```
### Preprocess data

The next stage is to preprocess the heart disease classification data we are going to need to use:

```python
# Load and preprocess data
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]
df = pd.read_csv(url, names=columns)
df.replace('?', np.nan, inplace=True)
df.dropna(inplace=True)
df['ca'] = df['ca'].astype(float)
df['thal'] = df['thal'].astype(float)
df["target"] = (df["target"].astype(int) > 0).astype(int)
X = df.drop(columns=['target']).astype(float).values
y = df['target'].values
```

### Split and scale 

We will now split the data into training and testing splits, ready to be used:
```python
# Split our data into train and test splits
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, test_size=0.2
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

### Evaluation step

In this step, we will create an evaluation function for the project:

```python
def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    """
    Function to use accuracy and F1 score as our measures
    """
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    print(f"{name} - Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
    return {"Model": name, "Accuracy": acc, "F1-score": f1}
```

## Modelling with our baseline models

We will use a Logistic Regression, Random Forest and Boosted Forest (XGBoost) to prepare our comparisons:

```python
results = []
print("=== Traditional Models ===")
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss")
}

for name, model in models.items():
    res = evaluate_model(name, model, X_train, y_train, X_test, y_test)
    results.append(res)
```

The loop at the end iterates through the models and appends each model's evaluation results to the `results` list.

### Using CHARLIE

In this step, we will use CHARLIE to do the training:

```python
charlie = CHARLIE(
    input_dim=X_train.shape[1],
    selected_features=6, 
    rf_trees=100,
    hidden_layers=(128, 64, 32),
    classification=True
)
charlie.train_model(X_train, y_train, epochs=50, lr=0.001)
```

The model will train, do the feature selection and then train the network, as outlined in the training section above. 

Once trained, call `predict` on the test set. For classification it returns one blended score per class, so take the `argmax` to get class labels:

```python
charlie_preds = charlie.predict(X_test)
charlie_preds_binary = np.argmax(charlie_preds, axis=1)
```
Now we have the predictions, we will use the same metrics and append our results from the CHARLIE model and then do a model comparison:

```python
acc = accuracy_score(y_test, charlie_preds_binary)
f1 = f1_score(y_test, charlie_preds_binary)
print(f"CHARLIE - Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
results.append({"Model": "CHARLIE", "Accuracy": acc, "F1-score": f1})

# Store results in DataFrame
results_df = pd.DataFrame(results)
print(results_df.sort_values(by="F1-score", ascending=False).to_string(index=False))
```

### Compare CHARLIE to baseline models

The following visualisation will compare the CHARLIE model to the baseline models we chose:

```python
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.bar(results_df['Model'], 
        results_df['Accuracy'], 
        alpha=0.6, label='Accuracy')
plt.plot(results_df['Model'], 
         results_df['F1-score'], 
         color='red', 
         marker='o', 
         label='F1-score')
plt.title('Model Performance Comparison')
plt.xlabel('Model')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
```

This produces the visualisation illustrated below:

![Model performance comparison](fig/CHARLIE.png)

In this run, combining the Random Forest feature selector with a neural network beat both the standalone Random Forest and XGBoost, with `accuracy=0.9` and `F1-score=0.869`. Exact scores vary between runs because neural network training is stochastic. Pass `random_state` to `CHARLIE` and set `torch.manual_seed` for repeatable results.


## Cross-Validation with MultiModelCrossValidator

The `MultiModelCrossValidator` is a utility for performing cross-validation on multiple models with custom hyperparameters. It supports various metrics, robust error handling, and flexible progress modes.

### Usage Example

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from charlie.models.cross_validation import MultiModelCrossValidator

data = load_breast_cancer()
X, y = data.data, data.target

models = [
    ("RandomForest", RandomForestClassifier, {"n_estimators": 100}),
    ("GradientBoosting", GradientBoostingClassifier, {"n_estimators": 200})
]

validator = MultiModelCrossValidator(
    models=models,
    score_fn=roc_auc_score,
    higher_is_better=True,
    cv_splits=5,
    use_tqdm=True,
    progress_mode="model",
    threshold=0.4   # custom threshold for label-based metrics
)

results = validator.cross_validate(X, y)
print("Best model:", validator.best_model_info)
predictions = validator.predict_proba(X[:5])
```
## Ensembling Methods in CHARLIE

The CHARLIE package provides several ensembling methods to combine predictions from multiple models. These methods can improve the robustness and accuracy of predictions by leveraging the strengths of different models.

### Example Usage

Below are examples of how to use the ensembling methods available in `charlie.utils`.

#### Weighted Ensemble

```python
import numpy as np
from charlie.utils import weighted_ensemble

probs1 = np.array([[0.7, 0.3], [0.4, 0.6]])
probs2 = np.array([[0.6, 0.4], [0.5, 0.5]])
ensemble_probs = weighted_ensemble([probs1, probs2], weights=[0.8, 0.2])
print(ensemble_probs)
```

#### Mean Ensemble

```python
from charlie.utils import mean_ensemble

probs1 = np.array([[0.7, 0.3], [0.4, 0.6]])
probs2 = np.array([[0.6, 0.4], [0.5, 0.5]])
ensemble_probs = mean_ensemble([probs1, probs2])
print(ensemble_probs)
```

#### Median Ensemble

```python
from charlie.utils import median_ensemble

probs1 = np.array([[0.7, 0.3], [0.4, 0.6]])
probs2 = np.array([[0.6, 0.4], [0.5, 0.5]])
probs3 = np.array([[0.9, 0.1], [0.2, 0.8]])
ensemble_probs = median_ensemble([probs1, probs2, probs3])
print(ensemble_probs)
```

#### Max Ensemble

```python
from charlie.utils import max_ensemble

probs1 = np.array([[0.7, 0.3], [0.4, 0.6]])
probs2 = np.array([[0.6, 0.4], [0.5, 0.5]])
ensemble_probs = max_ensemble([probs1, probs2])
print(ensemble_probs)
```

#### Rank Ensemble

```python
from charlie.utils import rank_ensemble

probs1 = np.array([[0.7, 0.3], [0.4, 0.6]])
probs2 = np.array([[0.6, 0.4], [0.5, 0.5]])
ensemble_probs = rank_ensemble([probs1, probs2])
print(ensemble_probs)
```

These examples demonstrate how to use the ensembling functions provided by CHARLIE to combine model predictions effectively.

## Feature Selection with CharlieRFECV

The `CharlieRFECV` class can be used to perform recursive feature elimination with cross-validation to select the most important features for your model.

The default `scoring` is `roc_auc_score` on the positive-class probability, so it expects a **binary** target. For multiclass problems, pass your own `scoring` function.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from charlie.feature_selection.rfecv import CharlieRFECV

# Load dataset
data = load_breast_cancer()
X, y = data.data, data.target

# Initialize the estimator
estimator = RandomForestClassifier(n_estimators=100, random_state=42)

# Initialize CharlieRFECV
rfecv = CharlieRFECV(estimator=estimator, step=5, cv=5, scoring=None, min_features_to_select=1, verbose=1)

# Fit the model
rfecv.fit(X, y)

# Transform the dataset
X_transformed = rfecv.transform(X)

# Print the best score and selected features
print(f"Best CV Score: {rfecv.best_score_}")
print(f"Selected Features: {np.where(rfecv.best_support_)[0]}")
```

## Performance on regression credit modelling 

This was contributed by https://www.linkedin.com/in/venkateshwari-narayanan-668661176/. 

🚀 Credit Score Prediction Framework: We recently tested the CHARLIE Model (Combined Alpha-weighted Random Forest Layered Inference Ensemble) on a credit score prediction task and compared its performance against several traditional models. The results were remarkable, demonstrating CHARLIE’s ability to balance accuracy and robustness.

### 📈 Visualizing Performance Metrics

To further highlight CHARLIE's performance, the following visual comparisons showcase results for key metrics across models chosen for regression:

![](fig/credit_risk_regression.jpg)

### ⚡️ Key Insights:

- 🎯 The CHARLIE Model (Linear) matched the performance of Linear Regression with near-perfect accuracy (R² = 0.9999) while maintaining low error values across MSE, RMSE, and MAE.

- 🎯It demonstrated high stability in cross-validation, with a mean cross-validated MSE of 0.0804 and a minimal standard deviation of 0.0021.

- 🎯 Compared to traditional models like Ridge, Lasso, and Decision Trees, CHARLIE exhibited superior generalization and significantly lower variance.

- 🎯Gradient Boosting also showed strong performance but was slightly outperformed by the CHARLIE Model.

### 🎯 Potential Applications:
The CHARLIE Model’s exceptional performance makes it well-suited for:

- Financial risk analysis and credit score prediction.

- Regression tasks involving structured, tabular data with complex relationships.

- Datasets where high accuracy and consistency are critical.

## Forecasting with `charlie_foresight`
CHARLIE Foresight is a robust, end-to-end time-series forecasting framework designed for real-world production use.

Most forecasting libraries stop at model fitting.

CHARLIE Foresight goes further by providing:

- automated model comparison
- statistically sound ensemble weighting
- a clear separation between training, production inference, and exploratory forecasting
- strong defaults that prevent silent forecasting errors

It is designed for:

- supply-chain and demand forecasting
- operational planning
- finance and capacity modelling
- regulated or risk-sensitive environments

It has an easy wrapper that ensembles the best-fitting models available. Let's use the airline passengers dataset to get started.

Forecast plots need `seaborn`, so install the `viz` extra first: `pip install "charliepy[viz]"`.

### Load and prepare flight passenger data

We will prepare the data for the forecast model using the well-known airline passengers dataset:

```python
import pandas as pd
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
# Create the data frame
df = pd.read_csv(url)
df["Month"] = pd.to_datetime(df["Month"])
df.set_index("Month", inplace=True)
# Convert to series
series = df["Passengers"]
series.name = "y"
series = series.asfreq("MS") 
```

The next step is to use the forecast ensembler to train a forecast model:

### Train the forecast ensembler

In this step, we will train the forecast ensembler:

```python
from charlie.charlie_foresight.forecast_runner import run_forecast

result = run_forecast(
    series=series,
    horizon=12,   
)

print("Selected models:", list(result["models"].keys()))
print("Ensemble weights:", result["ensemble_weights"])

```
Here we only set the forecast `horizon`. `run_forecast` takes many other options, including the seasonal period, per-model keyword arguments, cross-validation settings and a custom model selector. Run `help(run_forecast)` to see them all.

Once the forecast has run, `result` contains the fitted models, ensemble weights, preprocessor and a plotting function. To plot the forecast:

```python
result["plot"]()
```

This generates a plot similar to the one below:

![Forecast plot](fig/forecast.png)

### Forecast on unseen data in production

To then forecast on unseen data, you would take a future time series to make your estimates, for the sake of example, we are using the same series as before:

```python
from charlie.charlie_foresight.inference import forecast_unseen

direct = forecast_unseen(
    series=series,
    horizon=12,
    models=result["models"],
    weights=result["ensemble_weights"],
    preprocessor=result["preprocessor"],
)

direct_series = pd.Series(
    direct["forecast"],
    index=direct["future_index"],
    name="direct_forecast",
)

```

This uses the models from the fitted model, the ensemble weights and the preprocessors used, to fit this to new unseen data. 

### Recursive forecasting for 'what if' and scenario analysis

To estimate what would happen way into the future, you can create scenario blocks: 

```python 
from charlie.charlie_foresight.inference import forecast_recursive

recursive_series = forecast_recursive(
    series=series,
    steps=24,     
    block=12,      
    models=result["models"],
    weights=result["ensemble_weights"],
    preprocessor=result["preprocessor"],
)
```

To visualise the block, you can create a similar plot to the one exposed in the fitting method:

```python
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 6))
plt.plot(series, label="Historical")
plt.plot(direct_series, "--", label="Direct (12-step)")
plt.plot(recursive_series, "--", label="Recursive (24-step)")
plt.legend()
plt.grid(True)
plt.show()

```

This produces a longer-range estimate to help with planning:

![Recursive forecast plot](fig/recursive.png)

### Custom model selection using relative CV error

You can plug in the built-in selector to keep only models whose mean CV error is within a threshold of the best model.

```python
from charlie.charlie_foresight.forecast_runner import (
    run_forecast,
    select_models_by_relative_error,
)

result = run_forecast(
    series=series,
    horizon=12,
    model_selector=lambda cv_results: select_models_by_relative_error(
        cv_results,
        max_relative_error=1.25,
    ),
)

print("Final models:", list(result["ensemble_weights"].keys()))
```

### Time index helpers

Use time-index utilities directly when building custom pipelines.

```python
from charlie.charlie_foresight.time_index import infer_seasonal_period, make_future_index

seasonal_period = infer_seasonal_period(series.index)
future_index = make_future_index(series.index, horizon=6)

print("Seasonal period:", seasonal_period)
print(future_index)
```

### Series transforms and preprocessing

The preprocessor supports interpolation, imputation, scaling, and optional series transforms.

```python
from charlie.charlie_foresight.transforms import SeriesTransformer
from charlie.charlie_foresight.preprocessors import TimePreprocessor

df_target = series.to_frame("target")

transformer = SeriesTransformer(
    transform="log",
    force_series_type="multiplicative",
)

preprocessor = TimePreprocessor(
    scaler_type="robust",
    transformer=transformer,
)

df_scaled = preprocessor.fit_transform(df_target)
df_rescaled = preprocessor.inverse_transform(df_scaled["target"])

print(df_scaled.head())
print(df_rescaled[:5])
```

### Manual cross-validation and ensembling

If you need full control, you can evaluate models and fit weights manually.

```python
from charlie.charlie_foresight.cv import CrossValidator
from charlie.charlie_foresight.ensemble import Ensembler
from charlie.charlie_foresight.forecast_models.sarimax import SeasonalARIMAModel
from charlie.charlie_foresight.forecast_models.ets import ETSModel

df_target = series.to_frame("target")

models = {
    "sarimax": SeasonalARIMAModel(seasonal_period=12),
    "ets": ETSModel(seasonal_periods=12),
}

cv = CrossValidator(n_splits=3)
cv_results = cv.evaluate(df_target, models)

ensembler = Ensembler()
ensembler.fit(cv_results)

print("Learned weights:", ensembler.weights)
```

### Evaluate CV metrics and ensemble metrics

```python
from charlie.charlie_foresight.evaluation import (
    summarise_cv_metrics,
    compute_ensemble_cv_metrics,
)

model_metrics = summarise_cv_metrics(cv_results)
ensemble_metrics = compute_ensemble_cv_metrics(cv_results, ensembler.weights)

print(model_metrics)
print(ensemble_metrics)
```

### Forecast model classes directly

You can use each model class independently outside the wrapper.

```python
import pandas as pd

from charlie.charlie_foresight.time_index import make_future_index
from charlie.charlie_foresight.forecast_models.sarimax import SeasonalARIMAModel
from charlie.charlie_foresight.forecast_models.ets import ETSModel

train_df = series.to_frame("target")
future_df = pd.DataFrame(index=make_future_index(series.index, horizon=6))

sarimax_model = SeasonalARIMAModel(
    seasonal_period=12,
    optuna_kwargs={"n_trials": 5},
)
sarimax_model.fit(train_df)
sarimax_pred, sarimax_lo, sarimax_hi = sarimax_model.predict(future_df)

ets_model = ETSModel(seasonal_periods=12)
ets_model.fit(train_df)
ets_pred, ets_lo, ets_hi = ets_model.predict(future_df)

print(sarimax_pred[:3])
print(ets_pred[:3])
```

### Prophet model example

`prophet` is installed with `charliepy`, so you can use `ProphetModel` directly.

```python
from charlie.charlie_foresight.forecast_models.prophet import ProphetModel

prophet_model = ProphetModel(
    prophet_kwargs={"seasonality_mode": "additive"},
)
prophet_model.fit(train_df)
prophet_pred, prophet_lo, prophet_hi = prophet_model.predict(future_df)

print(prophet_pred[:3])
```

### Prophet dataframe utility

```python
from charlie.charlie_foresight.utils import to_prophet_df

prophet_ready = to_prophet_df(train_df)
print(prophet_ready.head())
```

### Forecast metric helpers

```python
from charlie.charlie_foresight.metrics import mse, rmse, mae, mape, mase

y_true = [100, 102, 99, 104]
y_pred = [101, 101, 100, 103]

print("MSE:", mse(y_true, y_pred))
print("RMSE:", rmse(y_true, y_pred))
print("MAE:", mae(y_true, y_pred))
print("MAPE:", mape(y_true, y_pred))
print("MASE:", mase(y_true, y_pred))
```

## Development

Clone the repository and install it in editable mode with the development and visualisation extras:

```bash
git clone https://github.com/StatsGary/charlie.git
cd charlie
pip install -e ".[dev,viz]"
```

Run the test suite with coverage:

```bash
pytest --cov=charlie --cov-report=term-missing
```

CI runs on every push and pull request to `main`. It tests Python 3.10–3.14 and runs `flake8` (syntax errors and undefined names), a `bandit` security scan (medium severity and above), and `pytest` with coverage uploaded to Codecov. See [`.github/workflows/python-package.yml`](.github/workflows/python-package.yml).

## License

CHARLIE is released under the [MIT License](LICENSE).
