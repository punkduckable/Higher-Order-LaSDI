"""Test Cartesian parameter axes, initial training selection, and shared persistence."""

import  copy;
import  inspect;
import  os;
import  sys;
from    pathlib     import  Path;
from    typing      import  Callable;

import  numpy;
import  pytest;
from    pydantic    import  TypeAdapter, ValidationError;

SRC : str = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'));
sys.path.append(SRC);

from    HLaSDI.ParameterSpace                import  ParameterSpace, GridParameterSpace, RandomParameterSpace;
from    HLaSDI.ParameterSpace.ParameterSpace import  cartesian_product, get_1dspace_from_list;
from    HLaSDI.ParameterSpace.ParameterSpace import  get_1dspace_uniform, get_1dspace_from_file;
from    HLaSDI.Schemas                       import  GridParameterSpaceConfig, RandomParameterSpaceConfig, ParameterSpaceConfig;
from    HLaSDI.Schemas                       import  BaseParameterSpaceConfig, ListParameterConfig, _parameter_value_count;


@pytest.mark.parametrize('method', [
    get_1dspace_from_list, get_1dspace_uniform, get_1dspace_from_file, cartesian_product,
    ParameterSpace.__init__, ParameterSpace._validate_axes, ParameterSpace.initial_train_space,
    ParameterSpace.n_train, ParameterSpace.n_test, ParameterSpace.test_grid_sizes.fget,
    ParameterSpace.test_meshgrid.fget, ParameterSpace.appendTrainSpace, ParameterSpace.export,
    ParameterSpace.load, GridParameterSpace.initial_train_space, RandomParameterSpace.initial_train_space,
    ListParameterConfig.validate_order, BaseParameterSpaceConfig.validate_unique_names,
    _parameter_value_count, GridParameterSpaceConfig.validate_training_grid,
    RandomParameterSpaceConfig.validate_training_count])
def test_parameter_space_docstrings_have_argument_and_return_sections(method : Callable[..., object]) -> None:
    """Require one Arguments section and one Returns section in each library callable.

    -----------------------------------------------------------------------------------------------
    Arguments
    -----------------------------------------------------------------------------------------------

    method : Callable
        Parameter-space method, property getter, range helper, or configuration validator.

    -----------------------------------------------------------------------------------------------
    Returns
    -----------------------------------------------------------------------------------------------

    None
        This test fails if a required section is missing or repeated.
    """

    doc_string : str | None = inspect.getdoc(method);
    assert doc_string is not None;
    lines : list[str] = [line.strip() for line in doc_string.splitlines()];
    assert lines.count('Arguments') == 1;
    assert lines.count('Returns') == 1;


def _grid_config(axes : list[list[float]], counts : list[int]) -> GridParameterSpaceConfig:
    """Build a regular-grid config from explicit parameter axes and training counts."""

    return GridParameterSpaceConfig.model_validate({
        'type'          : 'grid',
        'parameters'    : [{'name' : 'p%d' % i, 'test_space_type' : 'list', 'list' : axis}
                           for i, axis in enumerate(axes)],
        'test_space'    : {'type' : 'grid'},
        'grid'          : {'points_per_axis' : {'p%d' % i : count for i, count in enumerate(counts)}}});


def _random_config(axes : list[list[float]], n_points : int, seed : int) -> RandomParameterSpaceConfig:
    """Build a random-subset config from explicit parameter axes and sampling settings."""

    config_dict : dict = _grid_config(axes, [min(2, len(axis)) for axis in axes]).model_dump(by_alias = True);
    config_dict.pop('grid');
    config_dict['type']      = 'random';
    config_dict['random']    = {'n_points' : n_points, 'seed' : seed};
    return RandomParameterSpaceConfig.model_validate(config_dict);


def test_base_is_abstract_and_subclasses_require_their_own_config() -> None:
    """Reject direct base construction and a config for a different subclass."""

    config : GridParameterSpaceConfig = _grid_config([[0.0, 1.0]], [2]);
    with pytest.raises(TypeError, match = 'abstract'):
        ParameterSpace(config);
    with pytest.raises(TypeError, match = 'RandomParameterSpaceConfig'):
        RandomParameterSpace(config);


def test_corners_and_cartesian_row_order() -> None:
    """Preserve ij ordering and the old corner selection for two non-singleton axes."""

    space : GridParameterSpace = GridParameterSpace(_grid_config(
        [[0.0, 1.0, 2.0], [10.0, 20.0, 30.0, 40.0, 50.0]], [2, 2]));
    numpy.testing.assert_array_equal(space.test_space, numpy.array([
        [x, y] for x in [0.0, 1.0, 2.0] for y in [10.0, 20.0, 30.0, 40.0, 50.0]]));
    numpy.testing.assert_array_equal(space.train_space, [[0.0, 10.0], [0.0, 50.0], [2.0, 10.0], [2.0, 50.0]]);
    assert space.param_names == ['p0', 'p1'];
    assert space.n_p == 2;
    assert space.n_test() == 15;
    assert space.n_train() == space.n_init_train == 4;
    assert space.test_space.dtype == space.train_space.dtype == numpy.float64;


def test_regular_selection_uses_index_space_not_physical_space() -> None:
    """Select equal index strides even when an input axis has irregular physical spacing."""

    space : GridParameterSpace = GridParameterSpace(_grid_config(
        [[0.0, 0.1, 0.9, 2.0, 10.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]], [3, 4]));
    numpy.testing.assert_array_equal(space.train_space, numpy.array([
        [x, y] for x in [0.0, 0.9, 10.0] for y in [1.0, 3.0, 5.0, 7.0]]));
    assert space.n_train() == 12;


def test_training_counts_are_associated_with_names_not_mapping_order() -> None:
    """Use parameter-column order even if the count mapping uses a different insertion order."""

    config_dict : dict = _grid_config([[0.0, 1.0, 2.0], [10.0, 20.0, 30.0]], [3, 2]).model_dump(by_alias = True);
    config_dict['grid']['points_per_axis'] = {'p1' : 2, 'p0' : 3};
    space       : GridParameterSpace = GridParameterSpace(GridParameterSpaceConfig.model_validate(config_dict));
    numpy.testing.assert_array_equal(space.train_space, [[0.0, 10.0], [0.0, 30.0], [1.0, 10.0],
                                                        [1.0, 30.0], [2.0, 10.0], [2.0, 30.0]]);


@pytest.mark.parametrize('n_points', [2, 3, 6, 11])
def test_valid_divisibility_counts(n_points : int) -> None:
    """Accept counts whose N - 1 intervals divide the P - 1 testing intervals."""

    space : GridParameterSpace = GridParameterSpace(_grid_config([list(range(11))], [n_points]));
    assert space.n_train() == n_points;
    numpy.testing.assert_array_equal(space.train_space[[0, -1], 0], [0.0, 10.0]);


@pytest.mark.parametrize('n_points', [0, 1, 4, 12])
def test_invalid_grid_counts_fail_schema_validation(n_points : int) -> None:
    """Reject invalid counts before constructing a testing grid."""

    with pytest.raises(ValidationError, match = 'greater than|2 <= N|divisible'):
        _grid_config([list(range(11))], [n_points]);


@pytest.mark.parametrize('counts', [{}, {'wrong' : 2}, {'p0' : 2, 'extra' : 2}])
def test_grid_requires_exact_parameter_names(counts : dict[str, int]) -> None:
    """Reject missing or extra axes in the initial training-count mapping."""

    config_dict : dict = _grid_config([[0.0, 1.0]], [2]).model_dump(by_alias = True);
    config_dict['grid']['points_per_axis'] = counts;
    with pytest.raises(ValidationError, match = 'exactly'):
        GridParameterSpaceConfig.model_validate(config_dict);


def test_singleton_axis_produces_no_duplicate_training_rows() -> None:
    """Use one training value for an axis with only one testing value."""

    space : GridParameterSpace = GridParameterSpace(_grid_config([[7.0], [0.0, 1.0, 2.0]], [1, 2]));
    numpy.testing.assert_array_equal(space.train_space, [[7.0, 0.0], [7.0, 2.0]]);
    with pytest.raises(ValidationError, match = 'P = N = 1'):
        _grid_config([[7.0]], [2]);


@pytest.mark.parametrize('log_scale, expected', [(False, [1.0, 50.5, 100.0]), (True, [1.0, 10.0, 100.0])])
def test_uniform_and_logarithmic_axes(log_scale : bool, expected : list[float]) -> None:
    """Build linear or logarithmic testing axes and select their exact endpoints."""

    config : GridParameterSpaceConfig = GridParameterSpaceConfig.model_validate({
        'type'          : 'grid',
        'parameters'    : [{'name' : 'p', 'test_space_type' : 'uniform', 'min' : 1.0,
                            'max' : 100.0, 'sample_size' : 3, 'log_scale' : log_scale}],
        'test_space'    : {'type' : 'grid'},
        'grid'          : {'points_per_axis' : {'p' : 2}}});
    space : GridParameterSpace = GridParameterSpace(config);
    numpy.testing.assert_allclose(space.param_ranges[0], expected, rtol = 1e-14, atol = 0.0);
    numpy.testing.assert_array_equal(space.train_space[:, 0], [1.0, 100.0]);


@pytest.mark.parametrize('values', [[1.0, 0.0], [1.0, 1.0], [0.0, numpy.nan], [0.0, numpy.inf]])
def test_invalid_list_axes_fail_schema_validation(values : list[float]) -> None:
    """Reject unordered, duplicate, or nonfinite explicit axis values."""

    with pytest.raises(ValidationError, match = 'increasing|finite'):
        _grid_config([values], [2]);


def test_numerically_indistinguishable_axis_values_are_rejected() -> None:
    """Do not create distinct testing rows that the sampler would treat as the same point."""

    with pytest.raises(ValueError, match = 'matching tolerance'):
        GridParameterSpace(_grid_config([[1.0, 1.0 + 1e-13]], [2]));


@pytest.mark.parametrize('kind', ['grid', 'random'])
def test_file_axes_and_restart_do_not_require_source_files(kind : str, tmp_path : Path, monkeypatch : pytest.MonkeyPatch) -> None:
    """Restore exact saved rows without reading metadata or selecting initial rows again."""

    metadata : Path = tmp_path / 'parameters.txt';
    metadata.write_text('PARAMETERS\nother: 3, 4\np: 0, 0.1, 0.9, 2, 10\n');
    config_dict : dict = {'type' : kind, 'parameters' : [
        {'name' : 'p', 'test_space_type' : 'file', 'file' : str(metadata)}], 'test_space' : {'type' : 'grid'}};
    config_dict[kind] = {'points_per_axis' : {'p' : 3}} if kind == 'grid' else {'n_points' : 3, 'seed' : 7};
    config      : GridParameterSpaceConfig | RandomParameterSpaceConfig = TypeAdapter(ParameterSpaceConfig).validate_python(config_dict);

    space_type : type[ParameterSpace] = GridParameterSpace if kind == 'grid' else RandomParameterSpace;
    space      : ParameterSpace       = space_type(config);
    space.appendTrainSpace(numpy.array([11.0]));
    snapshot    : dict                  = space.export();
    numpy.save(tmp_path / 'state.npy', snapshot);
    metadata.unlink();

    # Restoration must bypass the subclass hook, including random selection.
    monkeypatch.setattr(space_type, 'initial_train_space', _unexpected_initial_selection);
    restored : ParameterSpace = space_type(config, restart_state = numpy.load(tmp_path / 'state.npy', allow_pickle = True).item());
    numpy.testing.assert_array_equal(restored.test_space, space.test_space);
    numpy.testing.assert_array_equal(restored.train_space, space.train_space);
    assert restored.n_init_train == 3;
    assert restored.test_grid_sizes == [5];
    assert not numpy.shares_memory(restored.train_space, snapshot['train_space']);


def _unexpected_initial_selection(self : ParameterSpace) -> numpy.ndarray:
    """Fail if restoration tries to create an initial training set."""

    raise AssertionError('Restoration must not select initial training rows.');


@pytest.mark.parametrize('line, count, match', [
    ('p: 0, 1, 2, 3, 4', 4, 'divisible'),
    ('p: 0, 1, 2', 4, '2 <= N'),
    ('p: 0, 2, 1', 2, 'increasing'),
    ('p: 0, nan', 2, 'finite'),
    ('other: 0, 1', 2, 'not found')])
def test_invalid_file_axes_or_counts(line : str, count : int, match : str, tmp_path : Path) -> None:
    """Check resolved file values and training counts at construction time."""

    metadata : Path = tmp_path / 'parameters.txt';
    metadata.write_text('PARAMETERS\n' + line + '\n');
    config : GridParameterSpaceConfig = GridParameterSpaceConfig.model_validate({
        'type' : 'grid', 'parameters' : [{'name' : 'p', 'test_space_type' : 'file', 'file' : str(metadata)}],
        'test_space' : {'type' : 'grid'}, 'grid' : {'points_per_axis' : {'p' : count}}});
    with pytest.raises(ValueError, match = match):
        GridParameterSpace(config);


def test_random_selection_is_seeded_distinct_and_independent_of_global_rng() -> None:
    """Select testing rows without replacement, using only a local generator."""

    config : RandomParameterSpaceConfig = _random_config([list(range(11)), [10.0, 20.0]], 8, 1234);
    before : tuple                      = numpy.random.get_state();
    first  : RandomParameterSpace       = RandomParameterSpace(config);
    second : RandomParameterSpace       = RandomParameterSpace(config);
    numpy.testing.assert_equal(numpy.random.get_state(), before);
    numpy.testing.assert_array_equal(first.train_space, second.train_space);
    indices : numpy.ndarray = numpy.random.default_rng(1234).choice(22, size = 8, replace = False);
    numpy.testing.assert_array_equal(first.train_space, first.test_space[indices]);
    assert numpy.unique(first.train_space, axis = 0).shape[0] == 8;
    assert not numpy.shares_memory(first.train_space, first.test_space);


def test_random_can_select_the_entire_testing_grid() -> None:
    """Allow a training set that leaves no greedy candidates."""

    space : RandomParameterSpace = RandomParameterSpace(_random_config([[0.0, 1.0, 2.0]], 3, 3));
    numpy.testing.assert_array_equal(numpy.sort(space.train_space[:, 0]), space.test_space[:, 0]);


@pytest.mark.parametrize('field', ['seed', 'n_points'])
def test_random_settings_are_required(field : str) -> None:
    """Do not silently choose a seed or an initial training count."""

    config_dict : dict = _random_config([[0.0, 1.0]], 1, 1).model_dump(by_alias = True);
    config_dict['random'].pop(field);
    with pytest.raises(ValidationError, match = 'Field required'):
        RandomParameterSpaceConfig.model_validate(config_dict);


@pytest.mark.parametrize('n_points, seed', [(0, 0), (3, 0), (1, -1)])
def test_invalid_random_settings(n_points : int, seed : int) -> None:
    """Reject invalid sample counts and negative seeds."""

    with pytest.raises(ValidationError, match = 'greater than|must not exceed'):
        _random_config([[0.0, 1.0]], n_points, seed);


def test_random_count_is_checked_after_reading_file_axes(tmp_path : Path) -> None:
    """Reject oversampling when a file-based testing-axis size becomes known."""

    metadata : Path = tmp_path / 'parameters.txt';
    metadata.write_text('PARAMETERS\np: 0, 1\n');
    config : RandomParameterSpaceConfig = RandomParameterSpaceConfig.model_validate({
        'type' : 'random', 'parameters' : [{'name' : 'p', 'test_space_type' : 'file', 'file' : str(metadata)}],
        'test_space' : {'type' : 'grid'}, 'random' : {'n_points' : 3, 'seed' : 0}});
    with pytest.raises(ValueError, match = 'must not exceed'):
        RandomParameterSpace(config);


@pytest.mark.parametrize('shape', [(2,), (1, 2)])
def test_append_accepts_one_point_and_preserves_initial_prefix(shape : tuple[int, ...]) -> None:
    """Append an off-grid point without changing the initial count, order, or testing set."""

    space   : GridParameterSpace = GridParameterSpace(_grid_config([[0.0, 1.0], [10.0, 20.0]], [2, 2]));
    initial : numpy.ndarray      = space.train_space.copy();
    space.appendTrainSpace(numpy.array([2.0, 30.0]).reshape(shape));
    numpy.testing.assert_array_equal(space.train_space[:4], initial);
    numpy.testing.assert_array_equal(space.train_space[-1], [2.0, 30.0]);
    assert space.n_train() == 5;
    assert space.n_init_train == space.n_test() == 4;


@pytest.mark.parametrize('point', [[0.0], [[0.0], [10.0]], [[0.0, 10.0], [1.0, 20.0]],
                                   [numpy.nan, 10.0], [numpy.inf, 10.0], [0.0, 10.0], [1e-15, 10.0]])
def test_append_rejects_bad_shapes_nonfinite_and_duplicate_points(point : list) -> None:
    """Reject invalid append requests without changing the training array."""

    space   : GridParameterSpace = GridParameterSpace(_grid_config([[0.0, 1.0], [10.0, 20.0]], [2, 2]));
    initial : numpy.ndarray      = space.train_space.copy();
    with pytest.raises(ValueError, match = 'shape|finite|already'):
        space.appendTrainSpace(numpy.array(point));
    numpy.testing.assert_array_equal(space.train_space, initial);


def test_meshgrids_are_views_and_instances_and_exports_are_independent() -> None:
    """Keep arrays local to each instance and derive meshgrids from testing columns."""

    config : GridParameterSpaceConfig = _grid_config([[0.0, 1.0], [10.0, 20.0, 30.0]], [2, 2]);
    before : dict                     = config.model_dump(by_alias = True);
    first  : GridParameterSpace       = GridParameterSpace(config);
    second : GridParameterSpace       = GridParameterSpace(config);
    for k, mesh in enumerate(first.test_meshgrid):
        assert mesh.shape == (2, 3);
        assert numpy.shares_memory(mesh, first.test_space);
        numpy.testing.assert_array_equal(mesh.ravel(), first.test_space[:, k]);
    snapshot : dict = first.export();
    snapshot['param_ranges'][0][0] = -100.0;
    snapshot['train_space'][0, 0] = -100.0;
    snapshot['config']['parameters'][0]['list'][0] = -100.0;
    first.appendTrainSpace(numpy.array([2.0, 40.0]));
    assert second.n_train() == 4;
    assert first.param_ranges[0][0] == first.train_space[0, 0] == 0.0;
    assert config.model_dump(by_alias = True) == before;


@pytest.mark.parametrize('damage', ['type', 'config', 'names', 'axes', 'test_order', 'train_shape',
                                     'train_nan', 'train_duplicate', 'initial_count', 'initial_float', 'initial_off_grid'])
def test_load_validates_before_replacing_existing_state(damage : str) -> None:
    """Reject invalid or mismatched exports without changing an existing parameter space."""

    space    : GridParameterSpace = GridParameterSpace(_grid_config([[0.0, 1.0, 2.0]], [2]));
    original : dict               = space.export();
    snapshot : dict               = copy.deepcopy(original);
    if damage == 'type':
        snapshot['type'] = 'random';
    elif damage == 'config':
        snapshot['config']['grid']['points_per_axis']['p0'] = 3;
    elif damage == 'names':
        snapshot['param_names'] = ['wrong'];
    elif damage == 'axes':
        snapshot['param_ranges'][0] = numpy.array([1.0, 0.0, 2.0]);
    elif damage == 'test_order':
        snapshot['test_space'] = snapshot['test_space'][::-1];
    elif damage == 'train_shape':
        snapshot['train_space'] = numpy.array([0.0, 2.0]);
    elif damage == 'train_nan':
        snapshot['train_space'][0, 0] = numpy.nan;
    elif damage == 'train_duplicate':
        snapshot['train_space'][1] = snapshot['train_space'][0];
    elif damage == 'initial_count':
        snapshot['n_init_train'] = 3;
    elif damage == 'initial_float':
        snapshot['n_init_train'] = 2.0;
    elif damage == 'initial_off_grid':
        snapshot['train_space'][0, 0] = -1.0;
    with pytest.raises(ValueError):
        space.load(snapshot);
    numpy.testing.assert_array_equal(space.train_space, original['train_space']);
    numpy.testing.assert_array_equal(space.test_space, original['test_space']);
    assert space.n_init_train == original['n_init_train'];
