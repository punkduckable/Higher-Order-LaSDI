# -------------------------------------------------------------------------------------------------
# Imports and Setup
# -------------------------------------------------------------------------------------------------

import  logging;
import  time;

import  numpy;

from    HLaSDI.Enums                       import  NextStep;
from    HLaSDI.Trainer                     import  Trainer;
from    HLaSDI.Schemas                     import  RandomSamplerConfig;
from    HLaSDI.Sample.Sampler              import  Sampler;

LOGGER : logging.Logger = logging.getLogger(__name__);


# -------------------------------------------------------------------------------------------------
# Random class
# -------------------------------------------------------------------------------------------------

class Random(Sampler):
    """Uniformly sample testing parameters without replacement as a control sampler.

    The required ``Random.seed`` setting defines a random ordering of the testing rows.
    Each call selects the first row in that order which is not in the training set.
    Selection uses only parameter arrays, not trajectories or the learned model. It does
    not change NumPy's global random state and does not require stochastic latent dynamics.

    For an unchanged testing grid and seed, the training set determines the next point.
    Reconstructing the sampler after a restart therefore preserves the selection sequence
    without saving random-generator state. Uniform sampling assumes that the initial training
    set is selected independently of this random ordering.
    """

    def __init__(self, config : RandomSamplerConfig) -> None:
        """Initialize from the validated ``sampler`` section of an experiment config.

        ``config.type`` must be ``Random``. The ``config.Random`` settings block must
        contain a nonnegative integer ``seed``; no default seed is supplied.


        -------------------------------------------------------------------------------------------
        Arguments:
        -------------------------------------------------------------------------------------------

        config : RandomSamplerConfig
            The validated 'sampler' portion of the .yml configuration file. Its 'type'
            attribute must be "Random", and its 'Random' settings object must contain
            the required nonnegative integer 'seed'.
        """

        if not isinstance(config, RandomSamplerConfig):
            raise TypeError("Random requires a RandomSamplerConfig, got %s" % str(type(config)));
        super().__init__(requires_stochastic_LD = False, config = config);
        self.seed : int = config.Random.seed;


    def Sample(self, trainer : Trainer) -> NextStep:
        """Append one untrained testing point to ``trainer.param_space.train_space``.


        -----------------------------------------------------------------------------------------------
        Arguments
        -----------------------------------------------------------------------------------------------

        trainer : Trainer
            Use its parameter space to select and append a testing point, and its metric
            hooks to record sampling statistics. No trajectories or model predictions are used.



        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        Return ``NextStep.RunSample`` to generate training data for the selected point.
        If every testing point is already trained, leave the parameter space unchanged
        and return ``NextStep.Train`` to continue the current training budget.
        """

        # ---------------------------------------------------------------------------------------------
        # Setup

        new_sample_timer : float = time.perf_counter();
        n_test           : int   = trainer.param_space.n_test();
        n_train          : int   = trainer.param_space.n_train();
        LOGGER.info('\n~~~~~~~ Finding New Point ~~~~~~~');

        # ---------------------------------------------------------------------------------------------
        # Find the candidate parameters ({test set} - {train set}).

        # Build a Boolean mask whose i'th entry is True if the i'th testing point is not in
        # the training set, and False if it is.
        candidate_mask : numpy.ndarray = numpy.ones(n_test, dtype = bool);
        train_param    : numpy.ndarray;

        # Cycle through the training parameters.
        for train_param in trainer.param_space.train_space:
            # A testing point matches if all its coordinates are close to this training point.
            # The inverted match mask is False for a match and True otherwise. Logical AND
            # excludes matching points and preserves the exclusions from earlier iterations.
            candidate_mask &= ~numpy.all(numpy.isclose(
                train_param, trainer.param_space.test_space, rtol = 1e-12, atol = 1e-14), axis = 1);

        # Count the number of candidates.
        n_candidates : int = int(numpy.count_nonzero(candidate_mask));
        LOGGER.info("There are %d candidate testing parameters (%d in the testing space, %d in the training set)" % (
            n_candidates, n_test, n_train));

        # With no candidates left, continue training the current set.
        if n_candidates == 0:
            LOGGER.info("The testing grid is fully trained; continuing without a new sample.");
            return NextStep.Train;


        # ---------------------------------------------------------------------------------------------
        # Randomly select a candidate.

        # Rebuild the same random ordering, then skip rows already in the training set.
        # Re-seeding a draw from the shrinking candidate list would bias later selections.
        # Initialize a local random number generator with the configured seed.
        rng             : numpy.random.Generator = numpy.random.default_rng(self.seed);

        # Permute the testing-row indices.
        test_order      : numpy.ndarray          = rng.permutation(n_test);

        # Keep only candidate indices, in the seeded random order.
        candidate_order : numpy.ndarray          = test_order[candidate_mask[test_order]];

        # Select the next candidate index.
        selected_index  : int                    = int(candidate_order[0]);

        # Add the corresponding sample to the train space.
        new_sample      : numpy.ndarray          = trainer.param_space.test_space[selected_index:selected_index + 1, :].copy();
        trainer.param_space.appendTrainSpace(new_sample);


        # ---------------------------------------------------------------------------------------------
        # Wrap up.

        LOGGER.info('New param: ' + str(numpy.round(new_sample, 4)) + '\n');
        trainer._cache_metric("time/new_sample",      time.perf_counter() - new_sample_timer);
        trainer._cache_metric("sampler/n_candidates", n_candidates);
        trainer._flush_metrics_cache(trainer.restart_iter);
        return NextStep.RunSample;
