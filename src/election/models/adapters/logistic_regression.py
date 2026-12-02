"""Train multinomial logistic regression; nothing runs on import."""

import numpy as np
import pandas as pd

import election.models.custom_model as custom_model_module
import election.models.pipeline_model as pipeline_model_module
import election.models.missing_data as missing_data_module

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Baseline inputs shared with the neural adapters.
FEATURE_COLUMNS = [
    "country/region",
    "previous_winning_party_last_election_vote_share",
    "previous_winner",
    "con_polling",
    "lab_polling",
    "lib_polling",
    "incumbent",
    "previous_con_share",
    "previous_lib_share",
    "previous_lab_share",
    "previous_natSW_share",
    "projected_con_share",
    "projected_lib_share",
    "projected_lab_share",
]
CATEGORICAL_COLUMNS = ["country/region", "previous_winner", "incumbent"]
NUMERIC_COLUMNS = [
    column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS
]


# Convert inputs to consistent numeric and text types and mark infinite numbers as
# missing. The logistic regression pipeline does this before filling missing values.
def normalise_predictors(data: pd.DataFrame) -> pd.DataFrame:
    """Normalise SQL/CSV dtypes before fitting or applying missing-value fills."""
    result = data.copy()
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(result[column], errors="raise").astype(float)
        result[column] = values.replace([np.inf, -np.inf], np.nan)
    for column in CATEGORICAL_COLUMNS:
        values = result[column].astype(object)
        result[column] = values.where(values.notna(), np.nan)
    return result


# Keep labelled rows where neither the winner nor previous winner is Other. This
# helper is for older notebooks. The current evaluation uses all labelled parties.
def filter_logistic_regression_data(data: pd.DataFrame) -> pd.DataFrame:
    """Legacy notebook helper; the shared evaluator does not apply this filter."""
    # Modelling rationale: 'oth' observations are highly influential, so remove
    # rows where either the current winner or previous winner is 'oth'.
    eligible = data.loc[~data[["winner", "previous_winner"]].eq("oth").any(axis=1)]
    return eligible.dropna(subset=["winner"]).copy()


# Build and fit a logistic classifier with scaled numeric inputs. This adapter's
# fit_pipeline method calls it with the requested settings.
def train_logistic_regression(data: pd.DataFrame, configuration=None) -> Pipeline:
    """Fit one configuration on all labelled rows, including the oth class."""
    training = data.dropna(subset=['winner']).copy()
    parameters = {**LOGISTIC_DEFAULTS, **(configuration or {})}
    estimator_parameters = parameters.copy()
    api_parameters = LogisticRegression().get_params()
    # sklearn >= 1.8 expresses L2 through l1_ratio; older versions use penalty.
    if estimator_parameters.get('penalty') == 'l2' and (
            'penalty' not in api_parameters or api_parameters['penalty'] == 'deprecated'):
        estimator_parameters.pop('penalty')
        estimator_parameters['l1_ratio'] = 0.0
    # Encode categories as indicators and put median-filled numeric inputs on comparable scales.
    preprocessing = ColumnTransformer([
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_COLUMNS),
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC_COLUMNS),
    ])
    # Store preprocessing with the classifier so predictions reuse the fitted transformations.
    model = Pipeline([
        ("normalise", FunctionTransformer(normalise_predictors, validate=False)),
        ("missing_data", missing_data_module.ElectionImputer()),
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(**estimator_parameters)),
    ])
    # A one-class history is a declared constant-probability fallback.
    if training.winner.nunique() == 1:
        from sklearn.dummy import DummyClassifier
        model.set_params(classifier=DummyClassifier(strategy='prior'))
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(training[FEATURE_COLUMNS + ["election"]], training["winner"])
    return model


# Starting classifier settings used when the evaluator has supplied no override.
LOGISTIC_DEFAULTS = dict(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000,
                         tol=0.0001, class_weight=None)


# Connect this model's inputs and settings to the shared PipelineModel. The scoring
# helper creates one instance per fit.
class LogisticRegressionModel(pipeline_model_module.PipelineModel):
    feature_columns = FEATURE_COLUMNS
    defaults = LOGISTIC_DEFAULTS

    # Set the display name when the scoring helper creates a fresh model.
    def __init__(self):
        super().__init__('Logistic Regression')

    # Call this adapter's fitting helper. PipelineModel.train uses the returned
    # pipeline for later predictions.
    def fit_pipeline(self, data, parameters):
        return train_logistic_regression(data, parameters)


# The evaluator samples these candidate values. Metadata describes the fit for recording.
logreghyperparameters = {'C': [0.01, 0.1, 1, 10]}
TRAINING_METADATA = {
    'model_id': 'logistic_regression',
    'architecture_id': 'logistic_regression-v1',
    'training_protocol': 'full-history-v1',
    'fixed_settings': dict(LOGISTIC_DEFAULTS),
    'features': list(FEATURE_COLUMNS),
    'supported_hyperparameters': sorted(set(LOGISTIC_DEFAULTS) | set(logreghyperparameters)),
}


# Fit and score this model for the supplied election split. The evaluator calls this
# entry point for each set of settings it needs to score.
def LogReg(train_data, test_data, hyperparameters, *, fit_records=None,
           cache=None, return_details=False, output_dir=None, return_model=False):
    """Fit one configuration and score known winners; no MLflow operations."""
    # Use the shared entry point for fitting, scoring and optional prediction exports.
    from election.models.model_function import evaluate_fit
    return evaluate_fit(LogisticRegressionModel, train_data, test_data, hyperparameters,
                        metadata=TRAINING_METADATA,
                        context=custom_model_module.fit_context(cache=cache),
                        return_details=return_details, output_dir=output_dir, return_model=return_model)
