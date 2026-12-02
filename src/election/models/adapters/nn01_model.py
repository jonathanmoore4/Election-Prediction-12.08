"""Neural ensemble adapter: one rate per fit, explicit validation or refit durations.

Election splitting and rate selection belong to the election evaluation functions. Inner fits
restore each seed's best checkpoint; refits train fresh networks on all history.
"""

from typing import Any, NotRequired, TypedDict
from numpy.typing import NDArray
import election.models.custom_model as custom_model_module
import election.models.missing_data as missing_data_module

import copy

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Use the same predictors and numeric/categorical groupings as logistic regression.
import election.models.adapters.logistic_regression as logistic_regression_module


# Use ten reproducible seeds and the notebook's learning-rate candidates.
SEEDS = tuple(range(101223, 101233))
BATCH_SIZE = 64
MAX_EPOCHS = 1000
PATIENCE = 20  # Any strictly lower validation loss resets patience.
LEARNING_RATES = (0.1, 0.2, 0.3, 0.5)
HIDDEN_SIZES = (32, 16)  # Number of neurons in the two hidden layers.


# Build the steps that fill missing inputs, scale numbers and encode categories.
# Each network's training function fits its own copy.
def make_preprocessor() -> Pipeline:
    """Create preprocessing to fit on training rows and reuse for prediction."""
    return Pipeline([("missing_data", missing_data_module.ElectionImputer()), ("features", ColumnTransformer([
        # Fill missing numbers with training medians, then centre and scale them.
        # Keep even entirely missing columns so the feature layout stays stable.
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), logistic_regression_module.NUMERIC_COLUMNS),
        ("categorical", Pipeline([
            # Treat missing categories as a named category. One-hot encoding makes
            # a separate indicator column for each category seen during fitting;
            # unseen categories at prediction time get all-zero indicators.
            ("impute", SimpleImputer(
                strategy="constant", fill_value="__MISSING__", keep_empty_features=True
            )),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), logistic_regression_module.CATEGORICAL_COLUMNS),
    ]))])


# Convert prepared inputs into a table of numbers PyTorch can read. The network
# training and prediction helpers both use this.
def as_features(matrix: NDArray[Any] | sparse.spmatrix) -> torch.Tensor:
    """Convert sklearn's feature matrix into a dense float32 PyTorch tensor."""
    # One-hot encoding can produce sparse matrices; these linear layers need dense input.
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    array = np.asarray(matrix, dtype=np.float32)
    # Fail early if preprocessing leaves NaN or infinite values in the predictors.
    if not np.isfinite(array).all():
        raise ValueError("Preprocessed predictors contain non-finite values.")
    return torch.from_numpy(array)


# Define the layers for a single network. The shared training function builds one
# network per seed for NN01, NN02 and NN03.
class NeuralNetwork(nn.Module):
    """CPU classifier trained with cross-entropy on raw logits."""

    # Create the requested hidden layers and one output per party when the training
    # function starts a new network.
    def __init__(self, input_dim: int, num_classes: int,
                 hidden_sizes: tuple[int, ...] | None = None) -> None:
        super().__init__()
        layers = []
        # Each linear layer learns weighted combinations of its inputs. ReLU sets
        # negative outputs to zero, letting the network learn nonlinear patterns.
        for width in (HIDDEN_SIZES if hidden_sizes is None else hidden_sizes):
            layers.extend([nn.Linear(input_dim, width), nn.ReLU()])
            input_dim = width
        # Output raw logits for cross-entropy, which applies log-softmax internally.
        # Convert logits to probabilities with softmax only for evaluation.
        layers.append(nn.Linear(input_dim, num_classes))
        self.layers = nn.Sequential(*layers)

    # Pass the inputs through the layers to produce raw party scores. PyTorch calls
    # this during training and prediction.
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # Calling network(X) passes the rows through every layer in sequence.
        return self.layers(X)


# Describe the dictionary returned by training one network. The evaluator uses these
# records to choose later training lengths.
class TrainingRecord(TypedDict):
    """Diagnostics for one seeded training run."""

    seed: int
    learning_rate: float
    best_epoch: int | None
    stopping_epoch: int
    best_validation_loss: float | None
    validation_year: NotRequired[int]
    train_through: NotRequired[int]
    hit_epoch_cap: NotRequired[bool]
    duration: NotRequired[int]


# Hold the group of independently trained networks and their preprocessing. The
# shared scorer uses this class, and NN02 and NN03 extend it.
class NeuralNetworkModel(custom_model_module.custom_model):
    """Own only this fit's ten networks, preprocessing and training records."""

    # Set the layer sizes, learning rates and party labels when the scorer creates a
    # fresh ensemble.
    def __init__(self, *, hidden_sizes=None, learning_rates=None,
                 name='NN01: 32/16 validation-selected rate', class_labels=None):
        super().__init__(name)
        self.hidden_sizes = tuple(HIDDEN_SIZES if hidden_sizes is None else hidden_sizes)
        self.learning_rates = tuple(LEARNING_RATES if learning_rates is None else learning_rates)
        self.class_labels = tuple(class_labels or custom_model_module.PARTIES)
        self.networks = []
        self.preprocessors = []
        self.label_encoder = None

    # Train one network per seed using either a validation election or a fixed
    # training length. The shared scorer calls this before making predictions.
    def train(self, data, configuration=None, fit_context=None):
        # Each fit uses either a validation election or a fixed duration for every seed.
        context = fit_context or custom_model_module.fit_context(classes=self.class_labels)
        custom_model_module.validate_fit(data, context)
        parameters = dict(hidden_sizes=self.hidden_sizes, learning_rate=self.learning_rates[0],
                          seeds=SEEDS, batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS,
                          patience=PATIENCE, min_delta=0.0, momentum=0.0, weight_decay=0.0)
        parameters.update(configuration or {})
        seeds = tuple(parameters['seeds'])
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError('Neural seeds must be nonempty and unique.')
        if context['validation'] is None and set(context['durations']) != set(seeds):
            raise ValueError('A neural refit requires a derived duration for every seed.')
        if context['validation'] is not None and context['durations']:
            raise ValueError('Supply validation OR refit durations, not both.')
        # Build an ensemble of independently trained networks with a common label encoding.
        encoder = LabelEncoder().fit(list(context['classes']))
        networks, preprocessors, runs = [], [], []
        for seed in seeds:
            epochs = (parameters['max_epochs'] if context['validation'] is not None
                      else context['durations'][seed])
            if not isinstance(epochs, (int, np.integer)) or epochs < 1:
                raise ValueError('Training duration must be a positive integer.')
            network, preprocessor, run = _train_network(
                data, context['validation'], encoder, seed, epochs, parameters['learning_rate'],
                hidden_sizes=tuple(parameters['hidden_sizes']),
                batch_size=parameters['batch_size'], patience=parameters['patience'],
                min_delta=parameters['min_delta'], momentum=parameters['momentum'],
                weight_decay=parameters['weight_decay'])
            if context['validation'] is None:
                run['duration'] = epochs
            networks.append(network)
            preprocessors.append(preprocessor)
            runs.append(run)
        # Keep each network paired with the preprocessing learned for that seed.
        self.networks, self.preprocessors = networks, preprocessors
        self.label_encoder = encoder
        self.selected_learning_rate = parameters['learning_rate']
        self.hidden_sizes = tuple(parameters['hidden_sizes'])
        return self._record(data, parameters, context, runs)

    # Average the party probabilities across the networks. The inherited winner
    # prediction method uses this average.
    def predict_proba(self, data):
        if self.label_encoder is None:
            raise RuntimeError('Call train() before predicting.')
        if data.empty:
            return np.empty((0, len(self.classes_)))
        # Average the aligned party probabilities across all ensemble members.
        return np.mean(list(self.member_probabilities(data).values()), axis=0)

    # Return each network's probabilities separately. The ensemble uses them to
    # compute its average, and callers can inspect them individually.
    def member_probabilities(self, data):
        if self.label_encoder is None:
            raise RuntimeError('Call train() before predicting.')
        if data.empty:
            return {run['seed']: np.empty((0, len(self.classes_))) for run in self.training_records}
        return {
            run['seed']: self._align_probabilities(
                _probabilities(network, preprocessor, data), self.label_encoder.classes_)
            for run, network, preprocessor in zip(self.training_records, self.networks, self.preprocessors)
        }


# Prepare the inputs and convert one network's raw scores into probabilities.
# member_probabilities calls this for each network.
def _probabilities(network, preprocessor, data):
    """Evaluate a checkpoint with its training-only preprocessing."""
    features = as_features(preprocessor.transform(data))
    network.eval()
    with torch.inference_mode():
        return torch.softmax(network(features), dim=1).numpy()


# Train a single seeded network. The ensemble calls this to restore its best
# validation checkpoint or train for a fixed number of passes through the data.
def _train_network(
    training: pd.DataFrame, validation: pd.DataFrame | None,
    label_encoder: LabelEncoder, seed: int, epochs: int, learning_rate: float,
    *, hidden_sizes: tuple[int, ...] | None = None,
    batch_size=64, patience=20, min_delta=0.0, momentum=0.0, weight_decay=0.0,
) -> tuple[NeuralNetwork, Pipeline, TrainingRecord]:
    """Restore the best checkpoint with validation; otherwise run exactly epochs."""
    preprocessor = make_preprocessor()
    # Learn preprocessing only from training rows to avoid leaking validation data.
    x_train = as_features(preprocessor.fit_transform(training))
    # Cross-entropy expects integer class indices and raw network logits.
    y_train = torch.tensor(
        label_encoder.transform(training["winner"]), dtype=torch.long,
    )
    if validation is not None:
        x_validation = as_features(preprocessor.transform(validation))
        y_validation = torch.tensor(
            label_encoder.transform(validation["winner"]), dtype=torch.long,
        )

    # Keep initialisation reproducible without changing the caller's RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = NeuralNetwork(x_train.shape[1], len(label_encoder.classes_), hidden_sizes)
        # Shuffle paired features and labels into batches with a separately seeded
        # generator, making the batch order reproducible for this run.
        loader = DataLoader(
            TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(seed), num_workers=0,
        )
        optimizer = torch.optim.SGD(network.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
        # Average negative log probability of the winning class over rows.
        criterion = nn.CrossEntropyLoss()
        best_loss = float("inf")
        best_epoch = 0
        best_state = None
        stale_epochs = 0
        for epoch in range(1, epochs + 1):
            network.train()
            for x_batch, y_batch in loader:
                # Clear old gradients, measure this batch's error, differentiate
                # it with respect to the weights, then apply an SGD update.
                optimizer.zero_grad()
                loss = criterion(network(x_batch), y_batch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite training loss for seed {seed}, epoch {epoch}")
                loss.backward()
                optimizer.step()
            if validation is None:
                # Refitting uses a fixed duration, with no early-stopping check.
                continue
            # Evaluate held-out rows after each epoch without updating the weights.
            network.eval()
            with torch.inference_mode():
                validation_loss = criterion(
                    network(x_validation), y_validation
                ).item()
            if not np.isfinite(validation_loss):
                raise RuntimeError(f"Non-finite validation loss for seed {seed}, epoch {epoch}")
            if validation_loss < best_loss - min_delta:
                best_loss = validation_loss
                best_epoch = epoch
                # Copy the weights so later updates cannot change this checkpoint.
                best_state = copy.deepcopy(network.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= patience:
                break
        if validation is not None:
            # Use the best qualifying checkpoint, which can precede the stopping epoch.
            network.load_state_dict(best_state)
        network.eval()
    # Keep diagnostics for inspecting duration selection and subsequent refits.
    record: TrainingRecord = {"seed": seed, "learning_rate": learning_rate, "best_epoch": best_epoch if validation is not None else None,
              "stopping_epoch": epoch,
              "best_validation_loss": best_loss if validation is not None else None}
    return network, preprocessor, record


# Find the middle best training length across earlier elections for each seed.
# evaluate_neural uses these lengths to train fresh networks for a held-out
# election.
def median_refit_durations(records):
    """Original per-seed median best epoch, rounded halves up (minimum one)."""
    import math
    import statistics
    if not records:
        raise ValueError('Neural refitting requires inner checkpoint records.')
    seed_sets = [{run['seed'] for run in record['runs']} for record in records]
    if not seed_sets[0] or any(seeds != seed_sets[0] for seeds in seed_sets):
        raise ValueError('Every inner election must have the same neural seeds.')
    # Summarise the best epoch across earlier validation elections separately for each seed.
    durations = {}
    for seed in sorted(seed_sets[0]):
        epochs = []
        for record in records:
            runs = [run for run in record['runs'] if run['seed'] == seed]
            if len(runs) != 1 or not runs[0]['best_epoch'] or runs[0]['best_epoch'] < 1:
                raise ValueError('Expected one positive best epoch per fold and seed.')
            epochs.append(runs[0]['best_epoch'])
        durations[seed] = max(1, math.floor(statistics.median(epochs) + 0.5))
    return durations


# Describe the network architecture, training rules and allowed settings. All three
# neural adapters use this for evaluation and tracking.
def training_metadata(model_id, hidden_sizes):
    """Fixed existing ensemble/checkpoint protocol, shared by the three NNs."""
    settings = dict(hidden_sizes=hidden_sizes, seeds=SEEDS, batch_size=BATCH_SIZE,
                    max_epochs=MAX_EPOCHS, patience=PATIENCE, min_delta=0.0,
                    momentum=0.0, weight_decay=0.0)
    return dict(model_id=model_id, architecture_id=f'{model_id}-v1',
                training_protocol='per-seed-median-best-epoch-v1',
                fixed_settings=settings,
                features=list(logistic_regression_module.FEATURE_COLUMNS),
                supported_hyperparameters=sorted(set(settings) | {'learning_rate'}),
                early_stopping=dict(validation='inner scoring election',
                    monitor='validation cross entropy', restore_best_weights=True,
                    patience=PATIENCE, max_epochs=MAX_EPOCHS,
                    refit='all history; per-seed median best inner epoch rounded halves up'))


# Choose whether to use a validation election or previously learned training
# lengths, then call the shared scorer. NN01, NN02 and NN03 all use this helper.
def evaluate_neural(factory, metadata, train_data, test_data, hyperparameters, *,
                    fit_records=None, cache=None, return_details=False, output_dir=None, return_model=False):
    """Inner test selects checkpoints; outer/final test never enters training."""
    from election.models.model_function import evaluate_fit
    if fit_records is None:
        context = custom_model_module.fit_context(validation=test_data, cache=cache)
    else:
        context = custom_model_module.fit_context(
            durations=median_refit_durations(fit_records), cache=cache)
    return evaluate_fit(factory, train_data, test_data, hyperparameters,
                        metadata=metadata, context=context,
                        return_details=return_details, output_dir=output_dir, return_model=return_model)


# Expose the candidate learning rates and record the architecture and training protocol.
nn01hyperparameters = {'learning_rate': list(LEARNING_RATES)}
TRAINING_METADATA = training_metadata('nn01', HIDDEN_SIZES)


# Evaluate the 32/16 network variant on a supplied split. The evaluator calls this
# entry point when it runs NN01.
def NN01(train_data, test_data, hyperparameters, *, fit_records=None,
          cache=None, return_details=False, output_dir=None, return_model=False):
    """Preserve inner checkpoint selection and full-history median-duration refits."""
    return evaluate_neural(
        NeuralNetworkModel, TRAINING_METADATA, train_data, test_data, hyperparameters,
        fit_records=fit_records, cache=cache,
        return_details=return_details, output_dir=output_dir, return_model=return_model)
