"""Common probability adapter for ordinary sklearn-style pipelines."""
import election.models.custom_model as custom_model_module


# Share the fitting and prediction steps used by the logistic regression, random
# forest and direct XGBoost adapters. Each supplies its own sklearn pipeline.
class PipelineModel(custom_model_module.custom_model):
    feature_columns = ()
    defaults = {}

    # Start with a named model and an empty place for its fitted pipeline. The
    # adapter constructors call this.
    def __init__(self, name):
        super().__init__(name)
        self.pipeline = None

    # Combine default settings with the requested ones, fit the pipeline and record
    # the details. The shared scoring function calls this.
    def train(self, data, configuration=None, fit_context=None):
        context = fit_context or custom_model_module.fit_context()
        custom_model_module.validate_fit(data, context)
        parameters = {**self.defaults, **(configuration or {})}
        self.pipeline = self.fit_pipeline(data, parameters)
        return self._record(data, parameters, context)

    # Give each subclass a place to build and train its own preprocessing and
    # classifier. The shared train method calls the subclass's version.
    def fit_pipeline(self, data, parameters):
        raise NotImplementedError

    # Send prediction inputs through the fitted pipeline and put the result in the
    # common party order. The winner prediction method calls this.
    def predict_proba(self, data):
        if self.pipeline is None:
            raise RuntimeError('Call train() before predicting.')
        import numpy as np
        if data.empty:
            return np.empty((0, len(self.classes_)))
        probabilities = self.pipeline.predict_proba(data[list(self.feature_columns) + ['election']])
        return self._align_probabilities(probabilities, self.pipeline.classes_)
