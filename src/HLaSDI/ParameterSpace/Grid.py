# -------------------------------------------------------------------------------------------------
# Imports
# -------------------------------------------------------------------------------------------------

import  numpy;

from    HLaSDI.Schemas              import  GridParameterSpaceConfig;
from    .ParameterSpace             import  ParameterSpace, cartesian_product;



# -------------------------------------------------------------------------------------------------
# GridParameterSpace Class
# -------------------------------------------------------------------------------------------------

class GridParameterSpace(ParameterSpace):
    """Select a Cartesian initial training grid by equal index strides along each testing axis.

    ``grid.points_per_axis`` maps each parameter name to its initial training count N. For an
    axis with P testing values, require ``2 <= N <= P`` and ``(P - 1) % (N - 1) == 0``. A
    singleton axis requires ``P = N = 1``. Spacing is regular in index space, not physical space.
    Two points per non-singleton axis select the corners of the testing grid.
    """

    config_type : type[GridParameterSpaceConfig] = GridParameterSpaceConfig;
    config      : GridParameterSpaceConfig;

    def initial_train_space(self) -> numpy.ndarray:
        """Return the product of the selected axes, including both endpoints of each axis.

        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        train_space : numpy.ndarray, shape = (n_init_train, n_p)
            Initial training points with dtype float64, in Cartesian ``ij`` order. The row
            count is the product of the configured per-axis counts. Selection uses equal
            index strides through the testing axes, not equal physical spacing.
        """

        train_axes : list[numpy.ndarray] = [];

        # Cycle through the named axes, fetch the value of the training parameters for each axis.
        for name, axis in zip(self.param_names, self.param_ranges):
            # Determine number of parameter values along this axis + requested number of training
            # values along this axis.
            n_values : int = axis.size;
            n_points : int = self.config.grid.points_per_axis[name];
            if n_values == 1 and n_points == 1:
                train_axes.append(axis);
                continue;

            # Validate n_points before selecting equally spaced axis indices.
            if not 2 <= n_points <= n_values:
                raise ValueError("Parameter %s requires 2 <= N <= P, or P = N = 1." % name);
            if (n_values - 1) % (n_points - 1) != 0:
                raise ValueError("Parameter %s requires (P - 1) to be divisible by (N - 1)." % name);

            # Assuming n_points is valid, select parameter values in the training set.
            stride : int = (n_values - 1) // (n_points - 1);
            train_axes.append(axis[::stride]);

        # Generate a cartesian product of the selected axis values.
        return cartesian_product(train_axes);
