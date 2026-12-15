"""Test parameter-space dispatch, plotting, and greedy-candidate exhaustion."""

import  importlib;
import  os;
import  sys;
from    pathlib         import  Path;
from    types           import  ModuleType, SimpleNamespace;
from    unittest.mock   import  Mock;

import  numpy;
import  pytest;
import  torch;
import  yaml;

SRC : str = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'));
sys.path.append(SRC);

from    HLaSDI.Enums            import  NextStep;
from    HLaSDI.ParameterSpace   import  ParameterSpace, GridParameterSpace, RandomParameterSpace;
from    HLaSDI.Plotting.Plot    import  Plot_Heatmap;
from    HLaSDI.Sample           import  FOM_Rollout, FOM_Variance, ROM_Discrepancy, Random, Sampler;
from    HLaSDI.Schemas          import  GridParameterSpaceConfig, RandomParameterSpaceConfig;
from    HLaSDI.Schemas          import  ExperimentConfig;
from    HLaSDI.Schemas          import  FOMRolloutSamplerConfig, FOMVarianceSamplerConfig, ROMDiscrepancySamplerConfig, RandomSamplerConfig;


class _InitializationComponent:
    """Stand in for non-parameter components without constructing models or output files."""

    def __init__(self, *args : object, **kwargs : object) -> None:
        """Record constructor inputs and supply the attributes used during initialization."""

        self.args                   : tuple[object, ...] = args;
        self.n_z                    : int                = 1;
        self.Uniform_t_Grid         : bool               = True;
        self.stochastic             : bool               = True;
        self.requires_stochastic_LD : bool               = False;
        self.run_ID                 : str                = 'test';
        self.loaded_state           : dict | None        = None;

    def load(self, state : dict, *, run_ID : str | None = None) -> None:
        """Record the supplied component restart state."""

        self.loaded_state = state;


@pytest.mark.parametrize('kind, space_type', [('grid', GridParameterSpace), ('random', RandomParameterSpace)])
@pytest.mark.parametrize('restart', [False, True])
@pytest.mark.parametrize('sampler_name', ['ROM_Discrepancy', 'Random'])
def test_initialize_dispatches_parameter_space_and_restores_directly(
    kind : str, space_type : type[ParameterSpace], restart : bool, sampler_name : str, monkeypatch : pytest.MonkeyPatch,
) -> None:
    """Pass the parameter-space schema and restart arrays to the selected concrete class."""

    module      : ModuleType = importlib.import_module('HLaSDI.Initialize');
    config_path : Path = Path(__file__).resolve().parent.parent / 'configuration' / 'Explicit.yml';
    config_dict : dict = yaml.safe_load(config_path.read_text());
    if sampler_name == 'Random':
        config_dict['sampler'] = {'type' : 'Random', 'Random' : {'seed' : 13}};
    config_dict['parameter_space']['type'] = kind;
    if kind == 'random':
        config_dict['parameter_space'].pop('grid');
        config_dict['parameter_space']['random'] = {'n_points' : 3, 'seed' : 7};
    config : ExperimentConfig = module.validate_experiment_config(config_dict);

    precision : Mock = Mock();
    monkeypatch.setattr(module, 'configure_tf32', precision);
    monkeypatch.setattr(module, 'Initialize_Physics', _InitializationComponent);
    monkeypatch.setattr(module, 'Initialize_Encoder_Decoder', _InitializationComponent);
    monkeypatch.setitem(module.encoder_decoder_load_dict, config.EncoderDecoder.type, _InitializationComponent);
    latent_dynamics : _InitializationComponent = _InitializationComponent();
    latent_dynamics.stochastic = sampler_name != 'Random';
    monkeypatch.setitem(module.ld_dict, config.latent_dynamics.type, Mock(return_value = latent_dynamics));
    monkeypatch.setitem(module.trainer_dict, config.trainer.type, _InitializationComponent);
    if sampler_name != 'Random':
        monkeypatch.setitem(module.sampler_dict, config.sampler.type, _InitializationComponent);
    restart_dict : dict = {};
    if restart:
        original : ParameterSpace = space_type(config.parameter_space);
        original.appendTrainSpace(numpy.array([1.2, 0.3]));
        restart_dict = {'parameter_space' : original.export(), 'physics' : {}, 'encoder_decoder' : {},
                        'latent_dynamics' : {}, 'trainer' : {'run_ID' : 'test'}};
        # A constructor that selects initial rows before loading would call this mock.
        selection : Mock = Mock(side_effect = AssertionError('Restart must not sample initial rows.'));
        monkeypatch.setattr(space_type, 'initial_train_space', selection);

    trainer, sampler, space, _, _, _ = module.Initialize_Trainer(config, restart_dict, make_restart_checkpoint = False);
    precision.assert_called_once_with(config.precision);
    assert isinstance(space, space_type);
    assert trainer.args[3] is space;
    if sampler_name == 'Random':
        assert isinstance(sampler, Random);
        assert sampler.seed == 13;
    if restart:
        numpy.testing.assert_array_equal(space.train_space, restart_dict['parameter_space']['train_space']);
        selection.assert_not_called();


@pytest.mark.parametrize('kind', ['grid', 'random'])
def test_heatmap_supports_flexible_initial_training_sets(kind : str, tmp_path : Path) -> None:
    """Plot both training-selection types using the same Cartesian testing axes."""

    config_dict : dict = {
        'type' : kind, 'parameters' : [
            {'name' : 'x', 'test_space_type' : 'list', 'list' : [0.0, 0.1, 1.0]},
            {'name' : 'y', 'test_space_type' : 'list', 'list' : [10.0, 20.0, 30.0]}],
        'test_space' : {'type' : 'grid'}};
    space : ParameterSpace;
    if kind == 'grid':
        config_dict['grid'] = {'points_per_axis' : {'x' : 3, 'y' : 2}};
        space = GridParameterSpace(GridParameterSpaceConfig.model_validate(config_dict));
    else:
        config_dict['random'] = {'n_points' : 5, 'seed' : 0};
        space = RandomParameterSpace(RandomParameterSpaceConfig.model_validate(config_dict));
    values : numpy.ndarray = numpy.arange(9, dtype = numpy.float64).reshape(space.test_grid_sizes);
    Plot_Heatmap(values, space, figures_dir = tmp_path, save_file_name = 'heatmap.png', show_plot = False);
    assert (tmp_path / 'heatmap.png').is_file();


@pytest.mark.parametrize('kind', ['grid', 'random'])
@pytest.mark.parametrize('sampler_name', ['FOM_Rollout', 'FOM_Variance', 'ROM_Discrepancy', 'Random'])
def test_exhausted_testing_grid_returns_to_training_without_moving_model(
    kind : str, sampler_name : str, monkeypatch : pytest.MonkeyPatch,
) -> None:
    """Handle full initial training sets without scoring candidates or moving the encoder."""

    config_dict : dict = {'type' : kind, 'parameters' : [
        {'name' : 'p', 'test_space_type' : 'list', 'list' : [0.0, 1.0, 2.0]}], 'test_space' : {'type' : 'grid'}};
    space : ParameterSpace;
    if kind == 'grid':
        config_dict['grid'] = {'points_per_axis' : {'p' : 3}};
        space = GridParameterSpace(GridParameterSpaceConfig.model_validate(config_dict));
    else:
        config_dict['random'] = {'n_points' : 3, 'seed' : 0};
        space = RandomParameterSpace(RandomParameterSpaceConfig.model_validate(config_dict));
    sampler : Sampler;
    if sampler_name == 'FOM_Rollout':
        sampler = FOM_Rollout(FOMRolloutSamplerConfig.model_validate({
            'type' : 'FOM_Rollout', 'FOM_Rollout' : {'sample_test_LD' : False,
                'normalized_FOM' : False, 'error_normalization' : 'none', 'eps' : 1e-12}}));
    elif sampler_name == 'FOM_Variance':
        sampler = FOM_Variance(FOMVarianceSamplerConfig.model_validate({
            'type' : 'FOM_Variance', 'FOM_Variance' : {'n_samples' : 2}}));
    elif sampler_name == 'ROM_Discrepancy':
        sampler = ROM_Discrepancy(ROMDiscrepancySamplerConfig.model_validate({'type' : 'ROM_Discrepancy'}));
    else:
        sampler = Random(RandomSamplerConfig.model_validate({'type' : 'Random', 'Random' : {'seed' : 0}}));
    encoder : torch.nn.Linear = torch.nn.Linear(1, 1);
    move    : Mock            = Mock(side_effect = AssertionError('An exhausted sampler must not move the model.'));
    monkeypatch.setattr(encoder, 'cpu', move);
    trainer : SimpleNamespace = SimpleNamespace(param_space = space, encoder_decoder = encoder,
        latent_dynamics = SimpleNamespace(stochastic = True), U_Test = [[], [], []],
        t_Test = [torch.arange(2), torch.arange(2), torch.arange(2)]);
    assert sampler.Sample(trainer) is NextStep.Train;
    assert space.n_train() == 3;
    move.assert_not_called();


def test_workflow_continues_training_after_candidate_exhaustion() -> None:
    """Reach the training budget when every greedy step returns Train instead of a new point."""

    module : ModuleType = importlib.import_module('scripts.training.run_experiment');
    trainer : _WorkflowTrainer = _WorkflowTrainer();
    sampler : SimpleNamespace  = SimpleNamespace(Sample = Mock(return_value = NextStep.Train));
    assert module.step(trainer, sampler, NextStep.PickSample, {}) is NextStep.PickSample;
    assert trainer.restart_iter == trainer.max_iter;
    assert sampler.Sample.call_count == 3;


class _WorkflowTrainer:
    """Advance one iteration per training call without constructing a model."""

    def __init__(self) -> None:
        """Set a short training budget that permits greedy selection after every round."""

        self.restart_iter    : int = 0;
        self.max_iter        : int = 3;
        self.max_greedy_iter : int = 3;

    def train(self) -> None:
        """Advance one training iteration."""

        self.restart_iter += 1;
