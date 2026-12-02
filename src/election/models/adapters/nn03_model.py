"""NN03: 16 units fixed rate 0.3. Ten seeds; evaluator-supplied validation; patience 20.

Uses the shared implementation in nn01_model without changing its configuration.
See analysis/05_nn_first_development/.
"""
import election.models.adapters.nn01_model as nn01_model_module

# Set the network widths, learning rate options and output party order for this variant.
HIDDEN_SIZES = (16,)
LEARNING_RATES = (0.3,)
CLASS_LABELS = ('con', 'lab', 'lib', 'natSW', 'oth')


# Reuse the NN01 training and prediction code with one hidden layer of 16 units and
# a fixed learning rate. The scoring helper creates this variant for each fit.
class NeuralNetworkModel(nn01_model_module.NeuralNetworkModel):
    # Pass this variant's architecture, rate options and labels to the shared neural
    # model when it is created.
    def __init__(self):
        super().__init__(hidden_sizes=HIDDEN_SIZES, learning_rates=LEARNING_RATES,
                         name='NN03: 16 units fixed rate 0.3', class_labels=CLASS_LABELS)


# Expose the learning rate options and training metadata to the evaluator.
nn03hyperparameters = {'learning_rate': list(LEARNING_RATES)}
TRAINING_METADATA = nn01_model_module.training_metadata('nn03', HIDDEN_SIZES)


# Send this variant and the supplied election split to the shared neural scorer. The
# evaluator calls this entry point when running NN03.
def NN03(train_data, test_data, hyperparameters, *, fit_records=None,
          cache=None, return_details=False, output_dir=None, return_model=False):
    """Preserve inner checkpoint selection and full-history median-duration refits."""
    # The shared entry point selects validation or fixed-duration training for this fit.
    return nn01_model_module.evaluate_neural(
        NeuralNetworkModel, TRAINING_METADATA, train_data, test_data, hyperparameters,
        fit_records=fit_records, cache=cache,
        return_details=return_details, output_dir=output_dir, return_model=return_model)
