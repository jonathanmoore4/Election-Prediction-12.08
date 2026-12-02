"""Common contract: one model instance represents one fit, never a search."""
from abc import ABC, abstractmethod
from copy import deepcopy

import numpy as np
import pandas as pd

from election.models.config import PARTIES


# Bundle the optional information a single fit needs, including validation rows,
# fixed training lengths and saved work for the same split. Adapters pass this into
# their training methods.
def fit_context(*, validation=None, classes=PARTIES, durations=None, cache=None):
    """Small transient fit settings; never an experiment/result object."""
    return dict(validation=validation, classes=tuple(classes),
                durations={} if durations is None else durations,
                cache={} if cache is None else cache)


# Check the training labels and election years and make sure any validation election
# is later. Model training and record keeping both call this check.
def validate_fit(data, context):
    if data.empty or data['winner'].isna().any():
        raise ValueError('Fitting requires nonempty labelled training data.')
    years = pd.to_numeric(data.election, errors='raise')
    if not np.isfinite(years).all() or not (years == years.astype(int)).all():
        raise ValueError('Election years must be finite integers.')
    unknown = set(data.winner) - set(context['classes'])
    if unknown:
        raise ValueError(f'Unknown training party classes: {sorted(unknown)}')
    validation_year = None
    if context['validation'] is not None:
        validation = context['validation']
        vy = pd.to_numeric(validation.election, errors='raise')
        if validation.empty or vy.nunique() != 1 or not np.isfinite(vy).all():
            raise ValueError('Validation must contain one whole election.')
        validation_year = int(vy.iloc[0])
        if years.max() >= validation_year:
            raise ValueError('All training elections must precede validation.')
        if validation.winner.isna().any() or set(validation.winner) - set(context['classes']):
            raise ValueError('Validation requires known labels in the declared classes.')
    return tuple(int(y) for y in sorted(years.unique())), validation_year


# Define the methods and shared behaviour for one fitted model. The pipeline, neural
# and conditional adapters build on this class.
class custom_model(ABC):
    # Set up the model name, party labels and empty fit records. Adapter
    # constructors call this when creating a model for one fit.
    def __init__(self, name: str):
        self.name = name
        self.hyperparameters: dict = {}
        self.classes_ = np.asarray(PARTIES)
        self.training_records: list[dict] = []
        self.fit_record: dict | None = None

    # Define the training method each adapter must supply. The shared scoring
    # function calls it to fit the given settings on the training data.
    @abstractmethod
    def train(self, data, configuration=None, fit_context=None) -> dict:
        """Fit one supplied configuration and store fitted state on this object."""

    # Define the probability method each adapter must supply. The shared scorer
    # and winner prediction method use it to get one probability per party per seat.
    @abstractmethod
    def predict_proba(self, data) -> np.ndarray:
        """Return probabilities with columns in self.classes_ order."""

    # Choose the party with the highest probability for each seat. The saved
    # MLflow model calls this to get winner labels.
    def predict(self, data) -> np.ndarray:
        return self.classes_[self.predict_proba(data).argmax(axis=1)]

    # Provide a place for an ensemble to expose predictions from its individual
    # networks. Neural adapters override this for diagnostics.
    def member_probabilities(self, data):
        """Optional ensemble diagnostics, keyed by seed; ordinary models return none."""
        return {}

    # Save training years, settings and any per-network notes after a fit. Adapter
    # training methods call this so the evaluator can use those details later.
    def _record(self, data, configuration, context, runs=None):
        years, validation_year = validate_fit(data, context)
        self.hyperparameters = deepcopy(configuration)
        self.classes_ = np.asarray(context['classes'])
        self.training_records = deepcopy(runs or [])
        self.fit_record = dict(training_years=years, configuration=deepcopy(configuration),
                               validation_year=validation_year, runs=deepcopy(self.training_records))
        return deepcopy(self.fit_record)

    # Put probability columns into the shared party order and fill absent parties
    # with zero. Adapter prediction methods use this before returning probabilities.
    def _align_probabilities(self, probabilities, fitted_classes):
        result = np.zeros((len(probabilities), len(self.classes_)), dtype=float)
        for index, party in enumerate(fitted_classes):
            matches = np.flatnonzero(self.classes_ == party)
            if not len(matches):
                raise ValueError(f'Undeclared fitted class: {party}')
            result[:, matches[0]] = probabilities[:, index]
        return result
