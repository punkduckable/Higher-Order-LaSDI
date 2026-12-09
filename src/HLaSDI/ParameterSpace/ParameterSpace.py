# -------------------------------------------------------------------------------------------------
# Imports and Setup
# -------------------------------------------------------------------------------------------------

from    abc                 import  ABC, abstractmethod;
from    typing              import  Callable;
import  logging;

import  numpy;

from    HLaSDI.Schemas      import  BaseParameterSpaceConfig;

LOGGER : logging.Logger = logging.getLogger(__name__);


# -------------------------------------------------------------------------------------------------
# Parameter ranges and Cartesian products
# -------------------------------------------------------------------------------------------------

def get_1dspace_from_list(param_dict : dict) -> tuple[int, numpy.ndarray]:
    """Return the axis values from the parameter's explicit ``list`` setting."""

    param_range : numpy.ndarray = numpy.array(param_dict['list'], dtype = numpy.float64);
    return param_range.size, param_range;


def get_1dspace_uniform(param_dict : dict) -> tuple[int, numpy.ndarray]:
    """Return a linear or logarithmic axis, including both bounds when its size exceeds one."""

    n_values    : int           = param_dict['sample_size'];
    spacing     : Callable      = numpy.geomspace if param_dict['log_scale'] else numpy.linspace;
    param_range : numpy.ndarray = spacing(param_dict['min'], param_dict['max'], n_values);
    return n_values, param_range;


def get_1dspace_from_file(param_dict : dict) -> tuple[int, numpy.ndarray]:
    """Read an axis from a metadata file.

    The first line must be ``PARAMETERS``. Each following parameter line has the form
    ``name: value1, value2, ...``. The parameter name must match ``param_dict['name']``.
    """

    param_name : str = param_dict['name'];
    with open(param_dict['file'], 'r') as metadata_file:
        if metadata_file.readline().strip() != 'PARAMETERS':
            raise ValueError("Parameter metadata must start with PARAMETERS: %s" % param_dict['file']);
        for line in metadata_file:
            parts : list[str] = line.split(':', maxsplit = 1);
            if len(parts) != 2:
                break;
            if parts[0].strip() == param_name:
                param_range : numpy.ndarray = numpy.array(
                    [float(value) for value in parts[1].strip().split(',')], dtype = numpy.float64);
                return param_range.size, param_range;
    raise ValueError("Parameter %s not found in metadata file %s" % (param_name, param_dict['file']));


Get_Param_Range : dict[str, Callable[[dict], tuple[int, numpy.ndarray]]] = {
    'list'      : get_1dspace_from_list,
    'uniform'   : get_1dspace_uniform,
    'file'      : get_1dspace_from_file};


def cartesian_product(param_ranges : list[numpy.ndarray]) -> numpy.ndarray:
    """Return rows of parameter combinations, with the last parameter changing fastest.

    Each input array is a nonempty one-dimensional axis. The output has shape
    ``(product of axis sizes, number of axes)`` and uses ``ij`` indexing.

    -----------------------------------------------------------------------------------------------
    Arguments
    -----------------------------------------------------------------------------------------------

    param_ranges : list[numpy.ndarray]
        Nonempty list of one-dimensional parameter axes, in parameter-column order.

    -----------------------------------------------------------------------------------------------
    Returns
    -----------------------------------------------------------------------------------------------

    param_grid : numpy.ndarray, shape = (n_combinations, n_p)
        Cartesian product of the axes. Here, ``n_p`` is the number of axes and
        ``n_combinations`` is the product of their sizes. The output dtype is the common
        NumPy dtype of the input axes.
    """

    # Broadcast views avoid allocating a full meshgrid for each parameter before stacking.
    mesh_grids : list[numpy.ndarray] = numpy.meshgrid(*param_ranges, indexing = 'ij', copy = False);
    return numpy.stack(mesh_grids, axis = -1).reshape(-1, len(param_ranges));



# -------------------------------------------------------------------------------------------------
# ParameterSpace base class
# -------------------------------------------------------------------------------------------------

class ParameterSpace(ABC):
    """Shared interface for a Cartesian testing grid and an append-only training set.

    ``train_space`` and ``test_space`` are CPU NumPy arrays with dtype float64 and shape
    ``(number of points, n_p)``. Columns follow ``param_names``. Testing rows use Cartesian
    ``ij`` order. The first ``n_init_train`` training rows are the initial training set;
    appending a point does not change this count or reorder existing rows.

    A subclass sets ``config_type`` and implements ``initial_train_space()``. The hook runs
    after the configuration, parameter axes, and testing grid are available. Persistence is
    shared because these subclasses differ only in how they select initial training rows.
    """

    config_type : type[BaseParameterSpaceConfig];
    config      : BaseParameterSpaceConfig;

    def __init__(self, config : BaseParameterSpaceConfig, *, restart_state : dict | None = None) -> None:
        """Build a fresh space, or restore saved arrays without reading parameter files.

        -----------------------------------------------------------------------------------------------
        Arguments
        -----------------------------------------------------------------------------------------------

        config : BaseParameterSpaceConfig
            Validated parameter-space section of the experiment config, with the subclass's
            configuration type.

        restart_state : dict | None
            Optional export from the same type and config. When supplied, restore its arrays
            without reading parameter files or calling ``initial_train_space()``.
        """

        # Basic setup.
        if not isinstance(config, self.config_type):
            raise TypeError("%s requires %s" % (type(self).__name__, self.config_type.__name__));
        self.config      : BaseParameterSpaceConfig = config.model_copy(deep = True);
        self.type        : str                      = config.type;
        self.param_names : list[str]                = [param.name for param in config.parameters];
        self.n_p         : int                      = len(self.param_names);


        # If loading a serialized object, do that now.
        if restart_state is not None:
            self.load(restart_state);
            return;

        # Otherwise, set up the test space. To do this, we resolve each axis once. Keep computed
        # values separate from the validated config.
        self.param_ranges : list[numpy.ndarray] = [];
        for param in self.config.parameters:
            param_dict      : dict          = param.model_dump(mode = 'python', by_alias = True);
            param_range     : numpy.ndarray;
            _, param_range                  = Get_Param_Range[param.test_space_type](param_dict);
            self.param_ranges.append(param_range);
        self._validate_axes(self.param_ranges);
        self.test_space   : numpy.ndarray = cartesian_product(self.param_ranges);

        # Now fetch the training space (sub-class dependent.)
        self.train_space  : numpy.ndarray = self.initial_train_space();
        self.n_init_train : int           = self.train_space.shape[0];

        # Report the testing and initial training counts.
        LOGGER.info("Initialized %s with %d testing and %d training points" % (
            type(self).__name__, self.n_test(), self.n_train()));



    def _validate_axes(self, param_ranges : list[numpy.ndarray]) -> None:
        """Require finite, increasing axes whose values are distinct at the matching tolerance.

        -----------------------------------------------------------------------------------------------
        Arguments
        -----------------------------------------------------------------------------------------------

        param_ranges : list[numpy.ndarray]
            One nonempty, finite, one-dimensional testing axis per configured parameter.
            Values must increase strictly and be distinct at ``rtol = 1e-12`` and
            ``atol = 1e-14``. Axes are checked without sorting or modifying them.
        """

        if len(param_ranges) != self.n_p:
            raise ValueError("There must be one axis per parameter.");
        for name, axis in zip(self.param_names, param_ranges):
            if axis.ndim != 1 or axis.size == 0 or not numpy.all(numpy.isfinite(axis)):
                raise ValueError("Parameter %s must have a nonempty, finite one-dimensional axis." % name);
            if numpy.any(axis[1:] <= axis[:-1]):
                raise ValueError("Parameter %s values must be strictly increasing." % name);
            if numpy.any(numpy.isclose(axis[1:], axis[:-1], rtol = 1e-12, atol = 1e-14)):
                raise ValueError("Parameter %s values must be distinct at the parameter matching tolerance." % name);



    @abstractmethod
    def initial_train_space(self) -> numpy.ndarray:
        """Return initial training rows selected from the already constructed testing grid.

        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        train_space : numpy.ndarray, shape = (n_init_train, n_p)
            Distinct initial training points with dtype float64. Rows must belong to the
            testing grid, and columns must follow ``param_names``. The base initializer stores
            this array and its row count. Subclasses must implement this method.
        """



    def n_train(self) -> int:
        """Return the current number of training points.

        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        n_train : int
            Number of rows in ``train_space``, including appended points.
        """

        return self.train_space.shape[0];



    def n_test(self) -> int:
        """Return the number of testing points.

        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        n_test : int
            Number of rows in ``test_space``.
        """

        return self.test_space.shape[0];



    @property
    def test_grid_sizes(self) -> list[int]:
        """Return the testing-axis sizes in parameter order.

        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        grid_sizes : list[int], length = n_p
            Number of testing values along each axis, in ``param_names`` order. The product
            of these sizes is ``n_test()``.
        """

        return [axis.size for axis in self.param_ranges];



    @property
    def test_meshgrid(self) -> tuple[numpy.ndarray, ...]:
        """Return meshgrid views of the testing columns; do not store duplicate grids.

        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        mesh_grids : tuple[numpy.ndarray, ...], length = n_p
            One array per parameter, each with shape ``tuple(test_grid_sizes)``. Array k
            contains parameter k's values in Cartesian ``ij`` order. These arrays share
            storage with ``test_space``; they are not independent copies.
        """

        return tuple(self.test_space[:, k].reshape(self.test_grid_sizes) for k in range(self.n_p));



    def appendTrainSpace(self, param_values : numpy.ndarray) -> None:
        """Append one finite, distinct training point with shape ``(n_p,)`` or ``(1, n_p)``.

        -----------------------------------------------------------------------------------------------
        Arguments
        -----------------------------------------------------------------------------------------------

        param_values : numpy.ndarray, shape = (n_p,) or (1, n_p)
            One finite parameter vector in ``param_names`` order. The point need not belong
            to the testing grid. Duplicate matching uses ``rtol = 1e-12`` and ``atol = 1e-14``.
        """

        # Map the values to an array
        param_row : numpy.ndarray = numpy.asarray(param_values, dtype = numpy.float64);

        # Ensure that array has shape (n_p) or (1, n_p) and all elements are finite.
        if param_row.shape not in ((self.n_p,), (1, self.n_p)):
            raise ValueError("A training point must have shape (n_p,) or (1, n_p).");
        if not numpy.all(numpy.isfinite(param_row)):
            raise ValueError("A training point must contain only finite values.");

        # Force (1, n_p) shape
        param_row = param_row.reshape(1, self.n_p);

        # Ensure the new training value is not in the existing training space.
        if numpy.any(numpy.all(numpy.isclose(self.train_space, param_row, rtol = 1e-12, atol = 1e-14), axis = 1)):
            raise ValueError("The parameter point is already in the training set.");

        # Add the new point to the training space.
        self.train_space = numpy.vstack((self.train_space, param_row));



    def export(self) -> dict:
        """Return an independent snapshot of the config, resolved axes, and ordered point arrays.

        Names are saved for column-order validation. Counts and meshgrids are derived on load.
        The resolved axes allow restoration when an input metadata file is no longer available.

        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        dict_ : dict
            Independent snapshot with the following keys:
            - ``type``: concrete parameter-space type.
            - ``config``: validated settings as a plain dictionary.
            - ``param_names``: names in parameter-column order.
            - ``param_ranges``: resolved one-dimensional testing axes.
            - ``test_space``: ordered testing points, shape ``(n_test, n_p)``.
            - ``train_space``: ordered training points, shape ``(n_train, n_p)``.
            - ``n_init_train``: number of rows in the initial training prefix.
        """

        return {'type'          : self.type,
                'config'        : self.config.model_dump(mode = 'python', by_alias = True),
                'param_names'   : self.param_names.copy(),
                'param_ranges'  : [axis.copy() for axis in self.param_ranges],
                'test_space'    : self.test_space.copy(),
                'train_space'   : self.train_space.copy(),
                'n_init_train'  : self.n_init_train};



    def load(self, dict_ : dict) -> None:
        """Restore a matching export after validation, without sampling or reading files.

        Validation completes before any existing axes or point arrays are replaced. A changed
        config is rejected because row-indexed trajectory and coefficient data use this space.

        -----------------------------------------------------------------------------------------------
        Arguments
        -----------------------------------------------------------------------------------------------

        dict_ : dict
            Snapshot returned by ``export()`` or a deserialized copy. Its type, config, and
            parameter names must match this instance. Testing rows must match the saved
            Cartesian axes and their order. Initial training rows must belong to that grid.

        """

        # Fetch the saved config.
        saved_config : BaseParameterSpaceConfig = self.config_type.model_validate(dict_['config']);
        if dict_['type'] != self.type or saved_config != self.config:
            raise ValueError("Saved parameter-space type and config must match the requested config.");
        if dict_['param_names'] != self.param_names:
            raise ValueError("Saved parameter names must match the configured column order.");

        # Fetch relevant attributes.
        param_ranges    : list[numpy.ndarray]   = [numpy.array(axis, dtype = numpy.float64, copy = True)
                                                   for axis in dict_['param_ranges']];
        test_space      : numpy.ndarray         = numpy.array(dict_['test_space'], dtype = numpy.float64, copy = True);
        train_space     : numpy.ndarray         = numpy.array(dict_['train_space'], dtype = numpy.float64, copy = True);
        n_init_train    : int                   = dict_['n_init_train'];
        self._validate_axes(param_ranges);

        # Verify them.
        if not numpy.array_equal(test_space, cartesian_product(param_ranges)):
            raise ValueError("Saved testing rows must match the Cartesian axes and their order.");
        if train_space.ndim != 2 or train_space.shape[1] != self.n_p or not numpy.all(numpy.isfinite(train_space)):
            raise ValueError("Saved training points must be a finite array with shape (n_train, n_p).");
        if not isinstance(n_init_train, (int, numpy.integer)) or isinstance(n_init_train, bool):
            raise ValueError("Saved n_init_train must be an integer.");
        if not 1 <= n_init_train <= min(train_space.shape[0], test_space.shape[0]):
            raise ValueError("Saved n_init_train must be between 1 and min(n_train, n_test).");
        # Only the initial prefix must belong to the grid; appended rows can be off-grid.
        for k, axis in enumerate(param_ranges):
            if not numpy.all(numpy.isin(train_space[:n_init_train, k], axis)):
                raise ValueError("Saved initial training points must belong to the testing grid.");
        for i in range(train_space.shape[0]):
            if numpy.any(numpy.all(numpy.isclose(train_space[:i], train_space[i], rtol = 1e-12, atol = 1e-14), axis = 1)):
                raise ValueError("Saved training points must be distinct.");

        # Set self's attributes using the extracted values.
        self.param_ranges   = param_ranges;
        self.test_space     = test_space;
        self.train_space    = train_space;
        self.n_init_train   = int(n_init_train);
