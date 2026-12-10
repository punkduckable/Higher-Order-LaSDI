"""Test random control sampling, configuration, and restart reproducibility."""

import  os;
import  sys;
from    pathlib         import  Path;
from    types           import  SimpleNamespace;
from    unittest.mock   import  Mock, call, patch;

import  numpy;
import  pytest;
import  yaml;
from    pydantic        import  TypeAdapter, ValidationError;

SRC : str = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'));
sys.path.append(SRC);

from    HLaSDI.Enums            import  NextStep;
from    HLaSDI.ParameterSpace   import  GridParameterSpace, ParameterSpace;
from    HLaSDI.Sample           import  Random;
from    HLaSDI.Schemas          import  ExperimentConfig, GridParameterSpaceConfig, RandomSamplerConfig, SamplerConfig;
from    HLaSDI.Schemas          import  validate_experiment_config;


@pytest.fixture
def space() -> GridParameterSpace:
    """Build a two-parameter testing grid with four initial training corners."""

    config : GridParameterSpaceConfig = GridParameterSpaceConfig.model_validate({
        'type' : 'grid', 'parameters' : [
            {'name' : 'x', 'test_space_type' : 'list', 'list' : [0.0, 1.0, 2.0, 3.0]},
            {'name' : 'y', 'test_space_type' : 'list', 'list' : [0.0, 1.0, 2.0]}],
        'test_space' : {'type' : 'grid'}, 'grid' : {'points_per_axis' : {'x' : 2, 'y' : 2}}});
    return GridParameterSpace(config);


def _trainer(space : ParameterSpace) -> SimpleNamespace:
    """Supply only parameter arrays and metric hooks; no trajectories or models are needed."""

    return SimpleNamespace(param_space = space, restart_iter = 7,
        _cache_metric = Mock(), _flush_metrics_cache = Mock());


@pytest.mark.parametrize('seed', [0, 17])
@pytest.mark.parametrize('restart', [False, True])
def test_random_sampling_follows_seeded_order_without_replacement(
    space : GridParameterSpace, seed : int, restart : bool,
) -> None:
    """Select each eligible point once and preserve the sequence across state restoration."""

    config       : RandomSamplerConfig = RandomSamplerConfig.model_validate({'type' : 'Random', 'Random' : {'seed' : seed}});
    sampler      : Random              = Random(config);
    trainer      : SimpleNamespace     = _trainer(space);
    initial      : numpy.ndarray       = space.train_space.copy();
    testing      : numpy.ndarray       = space.test_space.copy();
    order        : numpy.ndarray       = numpy.random.default_rng(seed).permutation(space.n_test());
    expected     : numpy.ndarray       = numpy.array([testing[index] for index in order
        if not numpy.any(numpy.all(initial == testing[index], axis = 1))]);
    global_state : tuple               = numpy.random.get_state();
    assert sampler.requires_stochastic_LD is False;

    for point in expected:
        with patch.object(trainer.param_space, 'appendTrainSpace', wraps = trainer.param_space.appendTrainSpace) as append:
            assert sampler.Sample(trainer) is NextStep.RunSample;
        append.assert_called_once();
        new_sample : numpy.ndarray = append.call_args.args[0];
        assert new_sample.shape == (1, space.n_p);
        assert new_sample.dtype == testing.dtype;
        assert not numpy.shares_memory(new_sample, trainer.param_space.test_space);
        numpy.testing.assert_array_equal(new_sample[0], point);
        if restart:
            restored : dict = trainer.param_space.export();
            trainer.param_space = GridParameterSpace(space.config, restart_state = restored);
            sampler = Random(config);

    numpy.testing.assert_array_equal(trainer.param_space.train_space, numpy.concatenate([initial, expected]));
    numpy.testing.assert_array_equal(trainer.param_space.test_space, testing);
    assert trainer.param_space.n_init_train == len(initial);
    assert sampler.Sample(trainer) is NextStep.Train;
    assert trainer.param_space.n_train() == len(testing);
    assert trainer._flush_metrics_cache.call_args_list == [call(trainer.restart_iter)] * len(expected);
    counts : list[int] = [entry.args[1] for entry in trainer._cache_metric.call_args_list
        if entry.args[0] == 'sampler/n_candidates'];
    assert counts == list(range(len(expected), 0, -1));
    times : list[float] = [entry.args[1] for entry in trainer._cache_metric.call_args_list
        if entry.args[0] == 'time/new_sample'];
    assert len(times) == len(expected);
    assert all(elapsed >= 0.0 for elapsed in times);
    after : tuple = numpy.random.get_state();
    assert global_state[0] == after[0];
    numpy.testing.assert_array_equal(global_state[1], after[1]);
    assert global_state[2:] == after[2:];


def test_random_sampling_excludes_close_training_points_and_handles_off_grid_points(space : GridParameterSpace) -> None:
    """Use the shared matching tolerance, not exact equality or n_test minus n_train."""

    # Leave one testing point untrained. Perturb the others within the matching tolerance.
    space.train_space = space.test_space[:-1].copy();
    space.train_space += 5e-15 + 5e-13 * numpy.abs(space.train_space);
    space.appendTrainSpace(numpy.array([4.0, 4.0]));
    assert space.n_train() == space.n_test();
    trainer : SimpleNamespace = _trainer(space);
    sampler : Random = Random(RandomSamplerConfig.model_validate({'type' : 'Random', 'Random' : {'seed' : 0}}));
    assert sampler.Sample(trainer) is NextStep.RunSample;
    numpy.testing.assert_array_equal(space.train_space[-1], space.test_space[-1]);
    trainer._cache_metric.assert_any_call('sampler/n_candidates', 1);
    assert sampler.Sample(trainer) is NextStep.Train;


def test_random_sampler_is_exported_registered_and_accepted_by_experiment_config() -> None:
    """Load the documented YAML block through experiment validation and factory dispatch."""

    from HLaSDI.Initialize import sampler_dict;
    from HLaSDI.Sample import __all__;

    assert 'Random' in __all__;
    assert 'ROM_Discrepancy' in __all__;
    assert all(name in vars(sys.modules['HLaSDI.Sample']) for name in __all__);
    assert sampler_dict['Random'] is Random;
    config_path : Path = Path(__file__).resolve().parent.parent / 'configuration' / 'Explicit.yml';
    raw_config  : dict = yaml.safe_load(config_path.read_text());
    raw_config['sampler'] = yaml.safe_load('type: Random\nRandom:\n  seed: 1234\n');
    config : ExperimentConfig = validate_experiment_config(raw_config);
    assert isinstance(config.sampler, RandomSamplerConfig);
    assert config.sampler.Random.seed == 1234;
    assert isinstance(sampler_dict[config.sampler.type](config.sampler), Random);
    assert validate_experiment_config(config.to_runtime_dict()).sampler == config.sampler;


@pytest.mark.parametrize('sampler_config', [
    {'type' : 'Random'},
    {'type' : 'Random', 'Random' : {}},
    {'type' : 'Random', 'Random' : {'seed' : -1}},
    {'type' : 'Random', 'Random' : {'seed' : 0.5}},
    {'type' : 'Random', 'Random' : {'seed' : 0, 'n_samples' : 2}},
    {'type' : 'Random', 'Random' : {'seed' : 0}, 'FOM_Variance' : {'n_samples' : 2}},
])
def test_random_sampler_config_rejects_missing_or_invalid_settings(sampler_config : dict) -> None:
    """Require an explicit nonnegative integer seed and reject unknown settings."""

    with pytest.raises(ValidationError):
        TypeAdapter(SamplerConfig).validate_python(sampler_config);


def test_random_sampler_requires_validated_random_config() -> None:
    """Reject a raw dictionary instead of failing later on missing schema attributes."""

    with pytest.raises(TypeError, match = 'RandomSamplerConfig'):
        Random({'type' : 'Random', 'Random' : {'seed' : 0}});
