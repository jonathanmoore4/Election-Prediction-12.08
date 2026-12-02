"""XGBoost: one configuration per fit; tuning is owned by the evaluator."""
import election.models.custom_model as custom_model_module
import election.models.pipeline_model as pipeline_model_module
import election.models.boosting as boosting_module

# Baseline inputs used by the direct winner classifier.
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



# Build and fit boosted trees using the baseline features. This adapter's
# fit_pipeline method calls it with the requested settings.
def train_xgboost(data, configuration=None):
    return boosting_module.fit_boosting_pipeline(data, FEATURE_COLUMNS, CATEGORICAL_COLUMNS,
                                 {**boosting_module.BOOST_DEFAULTS, **(configuration or {})})


# Connect this model's inputs and settings to the shared PipelineModel. The scoring
# helper creates one instance per fit.
class XGBoostModel(pipeline_model_module.PipelineModel):
    feature_columns = FEATURE_COLUMNS
    defaults = boosting_module.BOOST_DEFAULTS

    # Set the display name when the scoring helper creates a fresh model.
    def __init__(self):
        super().__init__('XGBoost')

    # Call this adapter's fitting helper. PipelineModel.train uses the returned
    # pipeline for later predictions.
    def fit_pipeline(self, data, parameters):
        return train_xgboost(data, parameters)


# The evaluator samples these candidate values. Metadata describes the fit for recording.
xgboosthyperparameters = {'n_estimators': [20, 35, 50, 100], 'max_depth': [2, 3, 4, 5]}
TRAINING_METADATA = {
    'model_id': 'xgboost',
    'architecture_id': 'xgboost_model-v1',
    'training_protocol': 'full-history-v1',
    'fixed_settings': dict(boosting_module.BOOST_DEFAULTS),
    'features': list(FEATURE_COLUMNS),
    'supported_hyperparameters': sorted(set(boosting_module.BOOST_DEFAULTS) | set(xgboosthyperparameters)),
}


# Fit and score this model for the supplied election split. The evaluator calls this
# entry point for each set of settings it needs to score.
def XGBoost(train_data, test_data, hyperparameters, *, fit_records=None,
           cache=None, return_details=False, output_dir=None, return_model=False):
    """Fit one configuration and score known winners; no MLflow operations."""
    # Use the shared entry point for fitting, scoring and optional prediction exports.
    from election.models.model_function import evaluate_fit
    return evaluate_fit(XGBoostModel, train_data, test_data, hyperparameters,
                        metadata=TRAINING_METADATA,
                        context=custom_model_module.fit_context(cache=cache),
                        return_details=return_details, output_dir=output_dir, return_model=return_model)
