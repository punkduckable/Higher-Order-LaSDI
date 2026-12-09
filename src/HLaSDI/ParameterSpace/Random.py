# -------------------------------------------------------------------------------------------------
# Imports
# -------------------------------------------------------------------------------------------------

import  numpy;

from    HLaSDI.Schemas              import  RandomParameterSpaceConfig;
from    .ParameterSpace             import  ParameterSpace;


# -------------------------------------------------------------------------------------------------
# RandomParameterSpace class
# -------------------------------------------------------------------------------------------------

class RandomParameterSpace(ParameterSpace):
    """Select an initial random subset of the Cartesian testing grid without replacement.

    ``random.n_points`` specifies the number of rows and ``random.seed`` specifies the local
    NumPy generator's seed. Both settings are required. Selection preserves draw order and
    does not change NumPy's global random state. Boundary coverage is not guaranteed.
    """

    config_type : type[RandomParameterSpaceConfig] = RandomParameterSpaceConfig;
    config      : RandomParameterSpaceConfig;

    def initial_train_space(self) -> numpy.ndarray:
        """Return independent copies of the selected testing rows, in random draw order.

        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        train_space : numpy.ndarray, shape = (n_points, n_p)
            Distinct initial training points with dtype float64, sampled uniformly without
            replacement from the testing grid. Rows preserve draw order and do not share
            storage with ``test_space``. NumPy's global random state does not change.
        """

        n_points    : int                       = self.config.random.n_points;
        if n_points > self.n_test():
            raise ValueError("random.n_points must not exceed the number of testing points.");

        # Initialize a random number generator
        rng     : numpy.random.Generator = numpy.random.default_rng(self.config.random.seed);

        # Randomly select n_points parameter indices.
        indices : numpy.ndarray          = rng.choice(self.n_test(), size = n_points, replace = False);

        # Return the corresponding parameter values as the training set.
        return self.test_space[indices].copy();
