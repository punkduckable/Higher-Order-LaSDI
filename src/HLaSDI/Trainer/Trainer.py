# -------------------------------------------------------------------------------------------------
# Imports and Setup
# -------------------------------------------------------------------------------------------------

import  os;
import  time;

import  contextlib;
import  json;
import  logging;
import  math;
from    dataclasses                         import  dataclass;
from    pathlib                             import Path;
from    typing                              import Any, ContextManager;

import  torch;
import  numpy;

from    HLaSDI.EncoderDecoder              import  EncoderDecoder;
from    HLaSDI.ParameterSpace              import  ParameterSpace;
from    HLaSDI.Physics                     import  Physics;
from    HLaSDI.LatentDynamics              import  LatentDynamics, LD_Loss_Container;
from    HLaSDI.Schemas                     import  BaseTrainerConfig;

# Setup Logger
LOGGER : logging.Logger = logging.getLogger(__name__);



@dataclass(frozen = True)
class CheckpointSchedule:
    r"""Final-curriculum checkpoint eligibility for one training round.

    Epoch offsets are zero based within the current round. For example, an offset of 40 means
    checkpointing first becomes eligible on the reported round epoch 41.
    """

    round_epochs            : int
    warmup_ready_offset     : int
    rollout_ready_offset    : int
    IC_rollout_ready_offset : int
    first_eligible_offset   : int
    rollout_enabled         : bool
    IC_rollout_enabled      : bool

    def allows_checkpoint(self, epoch_offset : int) -> bool:
        r"""Return whether `epoch_offset` belongs to the final curriculum stage."""

        return self.first_eligible_offset <= epoch_offset < self.round_epochs;

    @property
    def n_eligible_epochs(self) -> int:
        r"""Return the number of checkpoint-eligible epochs in the round."""

        return max(0, self.round_epochs - self.first_eligible_offset);



# -------------------------------------------------------------------------------------------------
# Trainer Base class
# -------------------------------------------------------------------------------------------------

class Trainer:
    r"""
    Base interface and shared state for HLaSDI training algorithms.

    A `Trainer` coordinates the learned parts of the reduced-order model: it owns the training and
    testing trajectories, the `Physics`, `EncoderDecoder`, `LatentDynamics`, and `ParameterSpace`
    objects, global normalization statistics, checkpointing, loss logging, and timing.  The base
    `train()` method runs one round of optimization by calling a subclass `Iterate(...)` method,
    then restores the encoder/decoder and latent-dynamics coefficients from the best checkpoint of
    that round so subsequent greedy sampling uses the best available ROM state.

    Class/instance variables
    ------------------------
    U_Train : list[list[torch.Tensor]]
        Training trajectories.  The outer index selects a parameter point; the inner index selects
        one of the `n_IC` state/derivative components; each tensor has a leading time dimension.
        If `noise_ratio > 0`, these trajectories are corrupted in-place before each training
        round. If normalization is enabled, noise is added to the normalized training data.
    U_Train_Clean : list[list[torch.Tensor]]
        Deep copy of `U_Train` before noise is applied. This is the authoritative clean backup
        used to re-sample noisy training data each round and when new greedy samples are added.
    noise_ratio : float
        Ratio of Gaussian noise standard deviation to signal RMS. Defaults to `0.0` (disabled).
        The first frame of each trajectory component is restored from `U_Train_Clean` after noise
        injection, so initial conditions remain exact.
    t_Train : list[torch.Tensor]
        Time grids corresponding to `U_Train`.
    U_Test : list[list[torch.Tensor]]
        Testing trajectories with the same nested structure as `U_Train`.
    t_Test : list[torch.Tensor]
        Time grids corresponding to `U_Test`.
    n_IC : int
        Number of state/derivative components expected by the physics, encoder/decoder, trainer,
        and latent dynamics.  The base initializer checks that these all agree.
    n_iter : int
        Number of optimizer iterations in a normal greedy-sampling round.
    max_iter : int
        Global iteration limit for training.
    max_greedy_iter : int
        Inclusive global iteration limit for greedy sampling at round boundaries. If a normal
        round would end after this limit, that round continues to `max_iter` without new samples
        or curriculum resets.
    normalization_enabled : bool
        Whether generated FOM trajectories are normalized before training.
    config : dict
        The `trainer` configuration dictionary.
    _metrics_cache : list[tuple[str, torch.Tensor | float]]
        Deferred scalar metrics, including losses and timings, waiting to be written to JSONL.
    device : str
        Device used for training (`"cpu"`, `"cuda:..."`, or `"mps"`).
    physics : Physics
        Full-order problem used to generate trajectories and initial conditions.
    encoder_decoder : EncoderDecoder
        Neural map between FOM space and latent space.
    latent_dynamics : LatentDynamics
        Parameterized latent ODE model whose coefficients are optimized during training.
    param_space : ParameterSpace
        Container for current train/test parameter sets used by training and greedy sampling.
    data_mean, data_std : list[torch.Tensor] | None
        Scalar normalization offsets/scales. Higher-order components share the zeroth-order
        scale, and derivative-component offsets are zero.

    Subclassing
    -----------
    To implement a training strategy, subclass `Trainer`, call `super().__init__(...)`, parse any
    subclass-specific configuration, and implement:

    - `Iterate(start_iter, end_iter)`: perform optimizer steps for the requested global iteration
      range, compute reconstruction/latent/rollout/etc. losses appropriate to the strategy, update
      encoder/decoder/latent_dynamics parameters, record timing and scalar loss totals, and call
      `_Save_Checkpoint(...)` whenever a new best model for the round is found.

    Subclasses commonly use `_optimizer_parameters()` to build optimizers over both neural-network
    parameters and LD-owned coefficient tensors.  They may extend `export()` and `load()` for
    additional state, but should preserve the base training data, normalization, checkpoint, and
    iteration bookkeeping.
    """
    # An n_Train element list. The i'th element is is an n_IC element list whose j'th element is a
    # numpy ndarray of shape (n_t(i), Frame_Shape) holding a sequence of samples of the j'th
    # derivative of the FOM solution when we use the i'th combination of training values.
    # NOTE: these are initialized as instance variables in __init__ (do not share across instances).
    U_Train : list[list[torch.Tensor]];

    # A deep-copy of U_Train without any noise. If noise_ratio > 0, U_Train is re-noised from this
    # clean backup before each training round. It has the same nested shape as U_Train.
    U_Train_Clean : list[list[torch.Tensor]];

    # How much noise we add to the data.
    noise_ratio : float;

    # An n_Train element list whose i'th element is a torch.Tensor of shape (n_t(i)) whose j'th
    # element holds the time value for the j'th frame when we use the i'th combination of training
    # parameters.
    t_Train : list[torch.Tensor];

    # Same as U_Test, but used for the test set.
    U_Test  : list[list[torch.Tensor]];

    # An n_Test element list whose i'th element is a torch.Tensor of shape (n_t(i)) whose j'th
    # element holds the time value for the j'th frame when we use the i'th combination of testing
    # parameters.
    t_Test  : list[torch.Tensor];

    # number of IC's in the FOM solution.
    n_IC  : int;

    # Number of iterations in a normal greedy-sampling round.
    n_iter : int;

    # We stop training if restart_iter goes above this number.
    max_iter : int;

    # Inclusive greedy-sampling limit. A round that would end after it continues to max_iter.
    max_greedy_iter : int;

    # If true, the Sampler will normalize the training data before storing it in this
    # object. See Sampler/Sampler.py for details.
    normalization_enabled : bool;

    # The trainer configuration file.
    config : dict;

    # The trainer's device
    device : str;



    def __init__(   self,
                    n_IC               : int,
                    physics            : Physics,
                    encoder_decoder    : EncoderDecoder,
                    latent_dynamics    : LatentDynamics,
                    param_space        : ParameterSpace,
                    trainer_config     : BaseTrainerConfig,
                    run_ID             : str | None = None):
        """
        Abstract base class that defines how each round of training proceeds (the loss functions,
        and optimizer).

        In the HLaSDI framework, a ROM consists of an EncoderDecoder model and a LatentDynamics
        object (acting as the Encoder/Decoder and Latent Dynamics portions of the ROM, respectively).
        These are jointly trained via a Trainer object using data from a Physics object. The
        LatentDynamics object holds the learnedLatentDynamics coefficients for the training set.
        A Sampler object determines how the model picks which testing example to add to the
        training set after each round of training.

        The trainer essentially defines how everything gets trained. It should do this by
        initializing an optimizer on the EncoderDecoder parameters and trainable coefficients
        in the LatentDynamics object (fetched via LatentDynamics.parameters). It
        should train these parameters via a sequence of epochs. During each epoch, the Trainer
        should evaluate a number of loss functions, add them together, then back-prop through the
        loss to get the derivative of the loss with respect to each EncoderDecoder parameter and
        latent dynamics coefficient, then use these derivatives to update the parameters and
        coefficients. All of this is implemented in the sub-class defined "Iterate" method (which
        is driven via the base class' Train method).

        The trainer also defines model checkpointing (via the _Save_Checkpoint method which
        Iterate should call each time it finds a new best model).

        Trainer also controls data normalization; the base class defines several
        methods for normalizing and de-normalizing data (set_normalization_stats_from_training,
        set_normalization_stats_from_test, normalize, denormalize,
        denormalize_np, scale_std_np, and normalize_U_inplace); see
        each one and their doc strings for details). Normalization generally works by re-centering
        and re-scaling training data before it is fed into the EncoderDecoder; this dramatically
        improves EncoderDecoder performance (mostly because ML models tend to work best when their
        data has 0 mean and unit variance), but creates extra book-keeping challenges. In
        particular, with normalization, EncoderDecoder object natively predict normalized values
        which need to be de-normalized before their predictions can be evaluated.

        Finally, Trainer objects generally track timing data (time spent computing each loss) and
        losses (by training parameter!) through the JSONL metrics cache.

        In addition to defining how training works, a `Trainer` instance owns the state of a
        Higher-Order-LaSDI run:

        - The training and testing datasets (`U_Train`, `t_Train`, `U_Test`, `t_Test`)
        - Optional global normalization statistics (`data_mean`, `data_std`)
        - The model objects (`physics`, `encoder_decoder`, `latent_dynamics`)
        - Bookkeeping for iterative training + greedy sampling (`restart_iter`, `n_iter`, etc.)


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        physics : Physics
            Encodes the FOM. It allows us to fetch the FOM solution and/or initial conditions
            for a particular combination of parameters. We use this object to generate FOM
            solutions which we then use to train the encoder_decoder and latent dynamics.

        encoder_decoder : EncoderDecoder
            use to compress the FOM state to a reduced, latent state.

        latent_dynamics : LatentDynamics
            A LatentDynamics object which describes how we specify the dynamics in the
            EncoderDecoder's latent space.

        param_space: ParameterSpace
            holds the set of testing and training parameters.

        trainer_config : dict
            The `trainer` sub-dictionary of the YAML config. The base class expects:

                - type
                - n_iter
                - max_iter
                - max_greedy_iter
                - normalize

            Optional keys:
                - device   (defaults to "cpu")
                - noise_ratio (defaults to 0.0; Gaussian noise std / signal RMS)

        run_ID : str | None
            Optional run identifier. If None, the trainer creates a new run-specific identifier
            from the physics type, current time, and PID. If supplied, the trainer uses this
            identifier for its directory under Outputs.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        Nothing!
        """

        # Checks.
        assert isinstance(n_IC, int) and n_IC > 0, "n_IC must be a positive int";
        assert latent_dynamics.n_IC         ==  n_IC, "latent_dynamics.n_IC = %d, n_IC = %d" % (latent_dynamics.n_IC, n_IC);
        assert encoder_decoder.n_IC         ==  n_IC, "encoder_decoder.n_IC = %d, n_IC = %d" % (encoder_decoder.n_IC, n_IC);
        assert physics.n_IC                 ==  n_IC, "physics.n_IC = %d, n_IC = %d" % (physics.n_IC, n_IC);
        self.n_IC                           =   n_IC;

        # Serialize stuff.
        self.config                         = trainer_config;
        self.physics                        = physics;
        self.encoder_decoder                = encoder_decoder;
        self.latent_dynamics                = latent_dynamics;
        self.param_space                    = param_space;

        # Initialize datasets (instance variables; do NOT share across instances).
        self.U_Train                        = [];
        self.U_Train_Clean                  = [];
        self.t_Train                        = [];
        self.U_Test                         = [];
        self.t_Test                         = [];

        assert isinstance(trainer_config, BaseTrainerConfig), "trainer_config must be a BaseTrainerConfig, got %s" % str(type(trainer_config));

        # Fetch trainer class information.
        self.n_iter                 : int   = trainer_config.n_iter;             # Number of iterations for one train and greedy sampling
        self.max_iter               : int   = trainer_config.max_iter;           # We stop training if restart_iter goes above this number.
        self.max_greedy_iter        : int   = trainer_config.max_greedy_iter;    # Inclusive greedy-sampling limit; the final round continues to max_iter.
        device                      : str   = trainer_config.device;  # The device we want to map the trainer and its attributes to (and where we will perform training).
        self.noise_ratio            : float = float(trainer_config.noise_ratio);
        assert self.noise_ratio >= 0.0, "trainer.noise_ratio must be non-negative";
        if self.noise_ratio > 0.0:
            LOGGER.info("Noise injection enabled: noise_ratio = %f" % self.noise_ratio);
        else:
            LOGGER.info("Noise injection disabled (noise_ratio = 0.0)");

        # Optional normalization. First-order data use their global mean/std. Higher-order data
        # use the zeroth-order state's standard deviation as one shared scale and do not center
        # derivative components, preserving derivative relationships after normalization.
        self.normalization_enabled  : bool                      = trainer_config.normalize;
        self.data_mean              : list[torch.Tensor] | None = None;   # per-IC scalar tensors (CPU)
        self.data_std               : list[torch.Tensor] | None = None;   # per-IC scalar tensors (CPU)

        # Set the device to train on. We default to cpu.
        if (device.startswith('cuda')):
            assert(torch.cuda.is_available());
            self.device = device;
        elif (device == 'mps'):
            assert(torch.backends.mps.is_available());
            self.device = device;
        else:
            self.device = 'cpu';

        # Set up a unique "Run ID" for this training run unless the caller supplied one (e.g.,
        # analysis of an existing artifact should reuse the artifact's run_ID instead of creating
        # a transient timestamped directory).
        if run_ID is None:
            date                    = time.localtime();
            date_str        : str   = time.strftime("%m_%d_%H_%M_%S", date);
            self.run_ID     : str   = "%s_%s_%d" % (physics.config.type, date_str, os.getpid());
        else:
            self.run_ID     : str   = run_ID;

        # Make the output directory and its checkpoint and figure subdirectories.
        self._Set_Run_Directories();
        LOGGER.info("Checkpoint directory:  %s" % self.checkpoint_dir);
        LOGGER.info("Checkpoint file:       %s" % self.checkpoint_file);
        LOGGER.info("Results directory:     %s" % self.results_dir);
        LOGGER.info("Figures directory:     %s" % self.figures_dir);

        # Build a loss cache; this will be a list whose entries are tuples of the form:
        #   (loss_name, param_tuple or "total", loss_value)
        # The _flush_metrics_cache method post-processes/serializes the contents of this list.
        self._metrics_cache                    = [];

        # Final setup.
        self.restart_iter           = 0;                # Global iteration index at the start of the next training round
        self.best_epoch             = None;             # Optional: subclasses may set this when checkpointing

        # All done!
        return;


    def _Set_Run_Directories(self) -> None:
        """
        Set path attributes derived from ``self.run_ID``.

        ``run_ID`` is serialized with the trainer state. Recomputing these paths in one place keeps
        fresh runs, restarts, and analysis loads aligned with the same run-specific directory
        structure.
        """

        # Fetch top level directories.
        src_dir                 : str   = os.path.dirname(os.path.abspath(__file__));                         # .../Higher-Order-LaSDI/src/HLaSDI/Trainer
        project_dir             : Path  = Path(os.path.abspath(os.path.join(src_dir, os.pardir, os.pardir, os.pardir)));

        # Keep all outputs for this run in one directory.
        self.results_dir        : str   = str(project_dir / "Outputs" / self.run_ID);
        self.checkpoint_dir     : str   = str(Path(self.results_dir) / "checkpoint");
        self.checkpoint_file    : str   = str(Path(self.checkpoint_dir) / "checkpoint.pt");
        self.checkpoint_path    : str   = self.checkpoint_file;
        self.figures_dir        : str   = str(Path(self.results_dir) / "Figures");
        self.metrics_path       : str   = os.path.join(self.results_dir, self.physics.config.type + '_metrics.jsonl');

        # Make the directories.
        Path(self.checkpoint_dir).mkdir(parents = True, exist_ok = True);
        Path(self.results_dir).mkdir(   parents = True, exist_ok = True);
        Path(self.figures_dir).mkdir(   parents = True, exist_ok = True);


        return;




    # ---------------------------------------------------------------------------------------------
    # Methods to add noise
    # ---------------------------------------------------------------------------------------------

    @staticmethod
    def addNoise(x : torch.Tensor, noise_ratio : float) -> torch.Tensor:
        """
        Add Gaussian noise to a tensor, scaled by the signal's RMS power.

        sigma = noise_ratio * sqrt(mean(x^2))
        noise ~ N(0, sigma)

        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        x : torch.Tensor
            The clean signal to corrupt.

        noise_ratio : float
            The ratio of the noise standard deviation to the signal RMS.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        x_noisy : torch.Tensor
            The corrupted signal (same shape and dtype as x).
        """

        if noise_ratio <= 0.0:
            return x;

        signal_power    : float         = float(torch.sqrt(torch.mean(x**2)).item());
        sigma           : float         = noise_ratio * signal_power;
        noise           : torch.Tensor  = torch.normal(mean = 0.0, std = sigma, size = x.shape).to(dtype = x.dtype, device = x.device);
        return x + noise;



    def apply_noise_to_U_Train(self) -> None:
        """
        Apply Gaussian noise to the current training data (self.U_Train).

        Before corrupting the data, a deep copy of the clean training data is saved in
        self.U_Train_Clean so that noise-free references remain available. Repeated calls
        re-sample noise from this clean backup rather than adding noise on top of existing noisy
        data. Note that the first frame (IC) of every trajectory component is restored from the
        clean data because we assume perfect initial conditions.
        """

        if self.noise_ratio <= 0.0:
            return;

        LOGGER.info("Applying noise (ratio = %f) to %d training trajectories" % (self.noise_ratio, len(self.U_Train)));

        # Deep-copy clean data before corruption. Notably, if U_Train is longer than
        # U_Train_Clean, then the extra elements of U_Train were added by the sampler and do not
        # yet have any noise; we need to back them up in U_Train_Clean.
        for i in range( len(self.U_Train_Clean), len(self.U_Train) ):
            self.U_Train_Clean.append([u.clone() for u in self.U_Train[i]]);

        # Corrupt each trajectory, each IC derivative, but preserve the first frame (IC).
        for i in range(len(self.U_Train)):
            for j in range(len(self.U_Train[i])):
                clean_IC    : torch.Tensor  = self.U_Train_Clean[i][j][0:1, ...].clone();     # shape (1, ...)
                noisy_data  : torch.Tensor  = self.addNoise(self.U_Train_Clean[i][j].clone(), self.noise_ratio);
                noisy_data[0:1, ...]        = clean_IC;                                  # restore perfect IC
                self.U_Train[i][j]          = noisy_data;

                LOGGER.debug("  Trajectory %d, IC %d: signal_rms = %.6e, noise_std = %.6e" % (
                    i, j,
                    float(torch.sqrt(torch.mean(self.U_Train_Clean[i][j]**2)).item()),
                    float(self.noise_ratio * torch.sqrt(torch.mean(self.U_Train_Clean[i][j]**2)).item())));

        LOGGER.info("Noise injection complete. Clean data saved in U_Train_Clean.");
        return;




    # -------------------------------------------------------------------------------------------------
    # Normalization helpers
    # -------------------------------------------------------------------------------------------------

    def has_normalization(self) -> bool:
        return bool(self.normalization_enabled and (self.data_mean is not None) and (self.data_std is not None));



    def _compute_mean_std_from_U(self, U: list[list[torch.Tensor]], eps: float = 1.0e-12) -> tuple[list[float], list[float]]:
        """
        Compute scalar normalization statistics without breaking derivative relationships.

        For first-order data, compute the ordinary global mean and standard deviation. For
        higher-order data, the zeroth-order state supplies one shared scale and only that state is
        centered:

            U_0_normalized = (U_0 - mean(U_0)) / std(U_0)
            U_j_normalized = U_j / std(U_0),  j > 0.

        Using one scale and no derivative centering preserves
        ``d(U_0_normalized)/dt = U_1_normalized`` exactly. Statistics are accumulated without
        concatenating trajectories to avoid large memory spikes.
        """
        assert isinstance(U, list) and len(U) > 0, "U must be a non-empty list";
        n_IC: int = len(U[0]);
        assert n_IC > 0, "n_IC must be positive";
        for i in range(len(U)):
            assert len(U[i]) == n_IC, "U[%d] has %d ICs but expected %d" % (i, len(U[i]), n_IC);

        sum_      : list[float] = [0.0] * n_IC;
        sum_sq    : list[float] = [0.0] * n_IC;
        count     : list[int]   = [0]   * n_IC;

        for i in range(len(U)):
            for j in range(n_IC):
                T: torch.Tensor = U[i][j];
                assert isinstance(T, torch.Tensor), "U[%d][%d] is not a torch.Tensor" % (i, j);
                Td = T.detach().double();
                sum_[j]   += float(Td.sum().item());
                sum_sq[j] += float((Td * Td).sum().item());
                count[j]  += int(Td.numel());

        raw_means : list[float] = [];
        raw_stds  : list[float] = [];
        for j in range(n_IC):
            assert count[j] > 0, "No elements found for IC %d" % j;
            mean_j: float = sum_[j] / float(count[j]);
            var_j: float  = (sum_sq[j] / float(count[j])) - (mean_j * mean_j);
            if var_j < 0.0:
                # Numerical guard
                var_j = 0.0;
            raw_means.append(mean_j);
            raw_stds.append(float(numpy.sqrt(max(var_j, eps))));

        if n_IC == 1:
            return raw_means, raw_stds;

        # All higher derivatives use the displacement scale and are not centered. This is the
        # normalization convention required to preserve the kinematic derivative identities used
        # by the higher-order consistency and chain-rule losses.
        displacement_scale : float = raw_stds[0];
        means : list[float] = [raw_means[0]] + [0.0]*(n_IC - 1);
        stds  : list[float] = [displacement_scale]*n_IC;
        return means, stds;



    def set_normalization_stats_from_training(self) -> None:
        """
        Compute and store mean/std from current training trajectories.
        Stats live on the trainer only; downstream utilities should be passed the trainer.
        """
        assert self.normalization_enabled, "Normalization is disabled";
        means, stds = self._compute_mean_std_from_U(self.U_Train);
        self.data_mean = [torch.tensor(m, dtype = torch.float32) for m in means];
        self.data_std  = [torch.tensor(s, dtype = torch.float32) for s in stds];

        LOGGER.info("Normalization enabled (from TRAINING set). Per-IC mean/std:");
        for j in range(len(means)):
            LOGGER.info("  IC %d: mean = %.6e, std = %.6e" % (j, means[j], stds[j]));
        LOGGER.warning("Note: Stats computed from %d training points. Consider using test set for better global statistics." % len(self.U_Train));
        return;



    def set_normalization_stats_from_test(self) -> None:
        """
        Compute and store mean/std from ALL test trajectories (better global statistics).
        This is preferred over training-only stats when training set is small (e.g., 4 corners).
        """
        assert self.normalization_enabled, "Normalization is disabled";
        assert len(self.U_Test) > 0, "Test set is empty!";
        means, stds = self._compute_mean_std_from_U(self.U_Test);
        self.data_mean = [torch.tensor(m, dtype = torch.float32) for m in means];
        self.data_std  = [torch.tensor(s, dtype = torch.float32) for s in stds];

        LOGGER.info("Normalization enabled (from TEST set - better global statistics). Per-IC mean/std:");
        for j in range(len(means)):
            LOGGER.info("  IC %d: mean = %.6e, std = %.6e" % (j, means[j], stds[j]));
        LOGGER.info("Stats computed from %d test points (full parameter space)." % len(self.U_Test));
        return;



    def normalize(self, X: torch.Tensor | numpy.ndarray, ic_idx: int) -> torch.Tensor | numpy.ndarray:
        """
        Normalize a tensor or numpy array using the trainer's stored per-IC scalar statistics.
        """
        if not self.has_normalization():
            return X;
        assert self.data_mean is not None and self.data_std is not None;
        m = float(self.data_mean[ic_idx].item());
        s = float(self.data_std[ic_idx].item());
        return (X - m) / s;



    def denormalize(self, X: torch.Tensor | numpy.ndarray, ic_idx: int) -> torch.Tensor | numpy.ndarray:
        """
        De-normalize a tensor or numpy array using the trainer's stored per-IC scalar statistics.
        """
        if not self.has_normalization():
            return X;
        assert self.data_mean is not None and self.data_std is not None;
        m = float(self.data_mean[ic_idx].item());
        s = float(self.data_std[ic_idx].item());
        return X * s + m;



    def denormalize_np(self, x: numpy.ndarray, ic_idx: int) -> numpy.ndarray:
        """
        De-normalize a numpy array using the trainer's stored stats (per IC).
        """
        if not self.has_normalization():
            return x;
        assert self.data_mean is not None and self.data_std is not None;
        m = float(self.data_mean[ic_idx].detach().cpu().item());
        s = float(self.data_std[ic_idx].detach().cpu().item());
        return x * s + m;



    def scale_std_np(self, std_x: numpy.ndarray, ic_idx: int) -> numpy.ndarray:
        """
        Convert a standard deviation computed in normalized units to physical units.
        """
        if not self.has_normalization():
            return std_x;
        assert self.data_std is not None;
        s = float(self.data_std[ic_idx].detach().cpu().item());
        return std_x * s;



    def normalize_U_inplace(self, U: list[list[torch.Tensor]]) -> None:
        """
        Normalize a dataset in-place (per IC) using stored mean/std.
        """
        if not self.has_normalization():
            return;
        assert self.data_mean is not None and self.data_std is not None;
        n_IC: int = len(self.data_mean);
        for i in range(len(U)):
            assert len(U[i]) == n_IC, "U[%d] has %d ICs but expected %d" % (i, len(U[i]), n_IC);
            for j in range(n_IC):
                U[i][j] = self.normalize(U[i][j], j);
        return;





    # ---------------------------------------------------------------------------------------------
    # Loss Tracking Helpers.
    # ---------------------------------------------------------------------------------------------

    def _cache_metric(  self,
                        key         : str,
                        value       : torch.Tensor | float | int,) -> None:
        """
        Cache a scalar metric for deferred scalar logging.

        `Iterate(...)` implementations should call this method at the point where a metric
        is computed.  Loss-like metrics should be passed as detached tensors rather than calling
        `.item()`, so `_flush_metrics_cache(epoch)` can batch the device-to-CPU scalar transfer once
        per optimization step.  CPU-only timings may be passed as Python floats.

        Tensor metrics must contain exactly one scalar value and must already be detached from the
        autograd graph.  The matching `_flush_metrics_cache(...)` call should run once per training
        step after `optimizer.step()`.


        -------------------------------------------------------------------------------------------
        Arguments:
        -------------------------------------------------------------------------------------------

        key : str
            Name of the metric (e.g., 'loss/recon', 'grad/raw')
        value : torch.Tensor | float | int
            Detached scalar tensor, or a CPU scalar timing value, containing the metric to cache.
        """

        assert isinstance(key, str), "key must be a string";
        if isinstance(value, torch.Tensor):
            assert value.numel() == 1,              "value must contain exactly one scalar value";
            assert value.requires_grad == False,    "value must be detached before caching; pass loss.detach()";
        elif isinstance(value, (int, float, numpy.integer, numpy.floating)):
            value = float(value);
            assert numpy.isfinite(value), "scalar metric values must be finite";
        else:
            raise TypeError("value must be a detached scalar torch.Tensor or a Python scalar, got %s" % str(type(value)));

        self._metrics_cache.append((key, value));
        return;


    @staticmethod
    def _jsonable_param(param_tuple: tuple) -> list[Any]:
        """
        Convert a parameter tuple into JSON-compatible scalar values.
        """

        jsonable_param : list[Any] = [];
        for value in param_tuple:
            if isinstance(value, numpy.generic):
                value = value.item();
            assert isinstance(value, (int, float, str, bool)) or value is None, "parameter values must be JSON scalar values";
            jsonable_param.append(value);
        return jsonable_param;



    def _flush_metrics_cache(self, epoch: int) -> dict[str, float]:
        """
        Flush cached scalar metrics gathered during one epoch to a row in the jsonl file
        self.metrics_path.

        This method converts any remaining cached detached scalar tensors into Python floats with
        batched CPU transfers, then appends one JSON object to `self.metrics_path`. Trainer
        subclasses should call this exactly once per training step, after all step metrics and
        timings have been cached.

        The returned dictionary maps metric keys to the flushed float for the current cache
        contents.


        -------------------------------------------------------------------------------------------
        Arguments:
        -------------------------------------------------------------------------------------------

        epoch : int
            Epoch number


        -------------------------------------------------------------------------------------------
        Returns:
        -------------------------------------------------------------------------------------------

        flushed_values : dict[str, float]
            The scalar values flushed from the cache.
        """

        # Checks
        assert isinstance(epoch, int),                  "epoch must be an int";

        # Setup
        if len(self._metrics_cache) == 0:
            return {};

        # Convert cached tensors/floats to Python floats. Tensor metrics are batched per device so
        # we avoid one device-to-CPU synchronization per loss scalar. Timing metrics are already CPU
        # scalars and are copied directly.
        scalar_values : list[float | None] = [None for _ in self._metrics_cache];
        tensor_groups : dict[torch.device, list[tuple[int, torch.Tensor]]] = {};

        for idx, (_, metric_value) in enumerate(self._metrics_cache):
            if isinstance(metric_value, torch.Tensor):
                tensor_groups.setdefault(metric_value.device, []).append((idx, metric_value));
            else:
                value_float = float(metric_value);
                assert numpy.isfinite(value_float), "cached scalar metrics must be finite for JSONL logging";
                scalar_values[idx] = value_float;

        for _, entries in tensor_groups.items():
            values_tensor : torch.Tensor = torch.stack([entry[1].reshape(()) for entry in entries], dim = 0);
            assert bool(torch.isfinite(values_tensor).all()), "cached tensor metrics must be finite for JSONL logging";
            values_list : list[float] = [float(x) for x in values_tensor.cpu().tolist()];
            for (idx, _), value_float in zip(entries, values_list):
                scalar_values[idx] = value_float;

        flushed_values : dict[str, float] = {};
        metric_records : list[dict[str, Any]] = [];
        for idx, (key, _) in enumerate(self._metrics_cache):
            value_float = scalar_values[idx];
            assert value_float is not None;
            flushed_values[key] = value_float;
            metric_records.append({key : value_float});

        # Now write to file.
        with open(self.metrics_path, "a", encoding = "utf-8") as handle:
            json.dump({"epoch" : epoch, "metrics" : metric_records}, handle, sort_keys = True, allow_nan = False);
            handle.write("\n");
            LOGGER.debug("Saved metrics from epoch %d to %s" % (epoch, self.metrics_path));

        # Reset cache metrics and return :)
        self._metrics_cache = [];
        return flushed_values;





    # ---------------------------------------------------------------------------------------------
    # Latent dynamics coefficient helpers
    # ---------------------------------------------------------------------------------------------

    def _optimizer_parameters(self) -> list[torch.Tensor]:
        """
        Collect EncoderDecoder parameters and LD-owned coefficient tensors for optimization.

        The latent-dynamics coefficients live the latent dynamics object but can be fetched using
        the `parameters` method (which should return all parameters in the LD object).


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        parameters : list[torch.Tensor]
            Trainable tensors that should be passed to a torch optimizer.
        """

        trainable_params = [];
        if self.encoder_decoder.trainable == True:
            trainable_params.extend(list(self.encoder_decoder.parameters()));
        if self.latent_dynamics.trainable == True:
            trainable_params.extend(self.latent_dynamics.parameters());

        return trainable_params;


    def _profile_region(self, name: str) -> ContextManager[Any]:
        """
        Return a profiler range context when profiling is enabled, otherwise a no-op context.

        Keeping this guard in one place prevents HLaSDI-level timeline annotations from invoking
        PyTorch profiler machinery during normal, unprofiled training runs.
        """

        if self.config.profiler_epoch is None:
            return contextlib.nullcontext();

        return torch.profiler.record_function(name);



    # ---------------------------------------------------------------------------------------------
    # Checkpointing
    # ---------------------------------------------------------------------------------------------

    def prepare_checkpoint_schedule(self, start_iter : int, end_iter : int) -> CheckpointSchedule:
        r"""
        Build, report, and validate the checkpoint schedule for one training round.

        A training epoch is eligible to produce a checkpoint only after learning-rate warmup is
        complete and every enabled rollout curriculum has reached its maximum. A rollout
        curriculum is enabled when its
        corresponding loss weight is positive. Disabled curricula, and enabled curricula whose
        initial rollout proportion is already at its configured maximum, impose no delay.

        Curriculum readiness is calculated with the same zero-based epoch offsets used by the
        rollout trainers. The resulting schedule is logged with one-based round and global epoch
        numbers for readability. If the round ends before checkpointing can become active, this
        method reports the empty schedule and raises a ``ValueError`` before optimization begins.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        start_iter : int
            Zero-based global iteration offset at the start of the training round.

        end_iter : int
            Exclusive global iteration bound for the training round. Thus, the round contains
            ``end_iter - start_iter`` epochs. Must be greater than ``start_iter``.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        schedule : CheckpointSchedule
            The checkpoint eligibility schedule for the training round. Epoch offsets stored in
            the schedule are zero based within the round.


        -------------------------------------------------------------------------------------------
        Raises
        -------------------------------------------------------------------------------------------

        AssertionError
            If the training round does not contain at least one epoch.

        ValueError
            If warmup or an enabled rollout curriculum prevents checkpointing during every epoch
            in the round.
        """

        # -----------------------------------------------------------------------------------------
        # First, build the checkpoint schedule. 

        # Determine the number of epochs in this round.
        round_epochs : int = end_iter - start_iter;
        assert round_epochs > 0, "a training round must contain at least one epoch";

        # Determine if we are using either rollout loss.
        rollout_enabled    : bool = self.loss_weights.get('rollout', 0.0) > 0.0;
        IC_rollout_enabled : bool = self.loss_weights.get('IC_rollout', 0.0) > 0.0;

        # Determine the first step when we reach the max rollout duration. 
        rollout_ready_offset : int = 0;
        if rollout_enabled and self.p_rollout_init < self.max_p_rollout:
            rollout_updates_exact   : float = (self.max_p_rollout - self.p_rollout_init)/self.dp_per_update;
            rollout_tolerance       : float = 1.0e-12*max(1.0, abs(rollout_updates_exact));
            rollout_n_updates       : int   = int(math.ceil(rollout_updates_exact - rollout_tolerance));
            rollout_ready_offset            = rollout_n_updates*self.rollout_update_freq;

        # Now do the same for IC rollout.
        IC_rollout_ready_offset : int = 0;
        if IC_rollout_enabled and self.p_IC_rollout_init < self.max_p_IC_rollout:
            IC_rollout_updates_exact    : float = (self.max_p_IC_rollout - self.p_IC_rollout_init)/self.IC_dp_per_update;
            IC_rollout_tolerance        : float = 1.0e-12*max(1.0, abs(IC_rollout_updates_exact));
            IC_rollout_n_updates        : int   = int(math.ceil(IC_rollout_updates_exact - IC_rollout_tolerance));
            IC_rollout_ready_offset             = IC_rollout_n_updates*self.IC_rollout_update_freq;

        # Now, determine the first step beyond the warmup when both rollouts will be at their 
        # max duration. 
        first_eligible_offset : int = max(
            self.warmup_epochs,
            rollout_ready_offset,
            IC_rollout_ready_offset,
        );

        schedule : CheckpointSchedule = CheckpointSchedule(
            round_epochs            = round_epochs,
            warmup_ready_offset     = self.warmup_epochs,
            rollout_ready_offset    = rollout_ready_offset,
            IC_rollout_ready_offset = IC_rollout_ready_offset,
            first_eligible_offset   = first_eligible_offset,
            rollout_enabled         = rollout_enabled,
            IC_rollout_enabled      = IC_rollout_enabled);

        # -----------------------------------------------------------------------------------------
        # Next, report the schedule. 

        lines : list[str] = [
            "Checkpoint curriculum schedule for this training round:",
            "  Round epochs:                         %d" % schedule.round_epochs,
            "  Warmup permits checkpointing at:      round epoch %d" % (schedule.warmup_ready_offset + 1),
        ];

        if schedule.rollout_enabled == False:
            lines.append("  Rollout:                              disabled; does not restrict checkpointing");
        elif schedule.rollout_ready_offset == 0:
            lines.append("  Rollout:                              starts at max %.6f; does not delay checkpointing" % self.max_p_rollout);
        else:
            lines.append("  Rollout reaches max %.6f at:      round epoch %d" % (self.max_p_rollout, schedule.rollout_ready_offset + 1));

        if schedule.IC_rollout_enabled == False:
            lines.append("  IC rollout:                           disabled; does not restrict checkpointing");
        elif schedule.IC_rollout_ready_offset == 0:
            lines.append("  IC rollout:                           starts at max %.6f; does not delay checkpointing" % self.max_p_IC_rollout);
        else:
            lines.append("  IC rollout reaches max %.6f at:   round epoch %d" % (self.max_p_IC_rollout, schedule.IC_rollout_ready_offset + 1));

        if schedule.n_eligible_epochs > 0:
            first_round_epoch  : int = schedule.first_eligible_offset + 1;
            first_global_epoch : int = start_iter + first_round_epoch;
            lines.extend([
                "  Checkpointing enabled for:            round epochs %d-%d" % (first_round_epoch, schedule.round_epochs),
                "  Corresponding global epochs:          %d-%d" % (first_global_epoch, end_iter),
                "  Number of checkpoint-eligible epochs: %d" % schedule.n_eligible_epochs,
            ]);
        else:
            lines.extend([
                "  Checkpointing enabled for:            none",
                "  Corresponding global epochs:          none",
                "  Number of checkpoint-eligible epochs: 0",
            ]);

        LOGGER.info("\n".join(lines));

        # -----------------------------------------------------------------------------------------
        # Wrap up and return the schedule
        
        if schedule.n_eligible_epochs == 0:
            raise ValueError(
                "Checkpointing cannot become active in this %d-epoch round. The first epoch "
                "permitted by warmup and all enabled rollout curricula would be round epoch %d. "
                "Increase the curriculum increment, reduce its update frequency or maximum, "
                "reduce warmup_epochs, or increase the number of epochs per round."
                % (schedule.round_epochs, schedule.first_eligible_offset + 1)
            );

        return schedule;


    def _Save_Checkpoint(self, encoder_decoder : EncoderDecoder, iter : int) -> str:
        """
        Used to serialize a copy of the EncoderDecoder parameters and LatentDynamics state.

        The latent-dynamics coefficients are owned by `self.latent_dynamics`, so checkpointing now
        stores the LatentDynamics export dictionary rather than separate flattened train/test
        coefficient arrays. This includes the latent dynamics tensors, whose values are native
        coefficient dictionaries.



        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        encoder_decoder : EncoderDecoder
            The EncoderDecoder object whose state dictionary we want to serialize.

        iter : int
            The iteration number corresponding to when we obtained the best model/coefficients.



        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        checkpoint_path : str
            A string housing the path to the file housing the saved checkpoint.
        """

        # Fetch a detached CPU copy of the encoder-decoder parameters without moving the live model.
        with torch.no_grad():
            model_state: dict[str, torch.Tensor] = {
                k: v.detach().cpu().clone()
                for k, v in encoder_decoder.state_dict().items()
            }

        # Serialize the encoder_decoder parameters and the LatentDynamics export dictionary.
        # The LatentDynamics export handles moving coefficient tensors to CPU and detaching them.
        torch.save({"EncoderDecoder_state_dict"     : model_state,
                    "latent_dynamics"               : self.latent_dynamics.export(),
                    "iteration number"              : iter},
                    self.checkpoint_path);

        return self.checkpoint_path;



    def Load_Checkpoint(self) -> tuple[EncoderDecoder, int]:
        """
        Deserializes the EncoderDecoder parameters and LatentDynamics state from the latest
        checkpoint. Note that the loaded encoder_decoder will always be on cpu, so you may need to
        manually move it to another device if cpu is insufficient.

        The LatentDynamics load method replaces the latent dynamics object's internal tensors
        with those from the checkpoint and restores each trainable tensor as a trainable leaf
        tensor.



        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        encoder_decoder, iter

        encoder_decoder : EncoderDecoder
            The de-serialized EncoderDecoder object, mapped to the cpu.

        iter : int
            The iteration number corresponding to when the checkpoint was made.
        """

        # Load the checkpoint.
        # NOTE: PyTorch >= 2.6 defaults `weights_only=True`, which disallows loading arbitrary
        # pickled objects. Our checkpoint intentionally stores dictionaries of tensors, so we must
        # set `weights_only=False`.
        checkpoint_dict : dict = torch.load(self.checkpoint_path, map_location = 'cpu', weights_only = False);

        # Load the EncoderDecoder state dictionary.
        self.encoder_decoder.cpu().load_state_dict(checkpoint_dict["EncoderDecoder_state_dict"]);

        # Restore the LatentDynamics metadata and native training coefficient dictionaries.
        self.latent_dynamics.load(checkpoint_dict["latent_dynamics"]);

        # Fetch the checkpoint iteration number.
        iter : int = checkpoint_dict["iteration number"];

        # All done!
        return self.encoder_decoder, iter;



    # ---------------------------------------------------------------------------------------------
    # Training.
    # ---------------------------------------------------------------------------------------------

    def Iterate(self,
                start_iter  : int,
                end_iter    : int,
                profiler    : torch.profiler.profile | None = None) -> None:
        """
        Runs a round of training. It should train the encoder_decoder and training coefficients
        from iteration = start_iter to iteration = end_iter. Along the way, it should make
        checkpoints by calling `self._Save_Checkpoint(...)`. After training, we load the latest
        checkpoint and use the serialized encoder_decoder and coefficients to update the
        encoder_decoder and latent dynamic coefficients, respectively.

        The function should also track specific losses for each training parameter combination
        during each epoch using `_cache_metric`, then call `_flush_metrics_cache` once per epoch
        after the optimizer step.

        Finally, this function should record how long each part of the training process takes.
        Specifically, it should track how long each loss function takes to compute, as well as how
        long the back propagation step takes.

        Note that if normalization is enabled, the entires in U_Train and U_Test will already be
        normalized when they are stored in the Trainer object. This also means that the
        EncoderDecoder should be trained using normalized data (if you just fetch from self.U_Train,
        then this shouldn't be an issue). You may need to normalize data from the physics (such
        as initial conditions) before passing them into the EncoderDecoder.


        -------------------------------------------------------------------------------------------
        Arguments:
        -------------------------------------------------------------------------------------------

        start_iter : int
            The index of the first training iteration. Must have start_iter <= end_iter.

        end_iter : int
            The index of the last training iteration. Must have start_iter <= end_iter.

        profiler : torch.profiler.profile
            An optional torch profiler that can be used to profile Iterate. Subclasses must call
            `profiler.step()` once after round setup and once after each training epoch so that
            setup is not included when profiling the first epoch of a round.


        -------------------------------------------------------------------------------------------
        Returns:
        -------------------------------------------------------------------------------------------

        None!
        """

        raise RuntimeError("Abstract method Trainer.Iterate!");



    def train(self) -> None:
        """
        Runs one round of training and restores the in-memory state to the best checkpoint
        produced during that round.

        A normal round ends at `min(restart_iter + n_iter, max_iter)`. If this endpoint exceeds
        the inclusive greedy-sampling limit `max_greedy_iter`, the round instead continues to
        `max_iter`. An endpoint equal to the limit still permits sampling if training is not
        complete. The subclass `Iterate(...)` method runs the whole round in one call, so the
        final round does not reset its optimizer, warmup, or rollout curricula at the cutoff.
        Training-data noise is applied once at the start of each round, including the final one.

        Important semantic: at the end of the round, the EncoderDecoder and latent-dynamics
        coefficients are restored from the *best epoch of the round* (not the final epoch). This is
        critical because greedy sampling should use the best available coefficients when fitting
        interpolators / evaluating errors.
        """

        # -------------------------------------------------------------------------------------
        # Setup.

        # Make sure we have at least one training data point.
        assert len(self.U_Train) > 0, "len(self.U_Train) = %d" % len(self.U_Train);
        assert len(self.U_Train) == self.param_space.n_train(), "len(self.U_Train) = %d, self.param_space.n_train() = %d" % (len(self.U_Train), self.param_space.n_train());

        # Apply optional base-Trainer noise before subclasses build device copies or rollout
        # targets. This keeps all training losses for this round consistent with the same noisy
        # data. New greedy samples are clean when appended, so this call also backs them up in
        # U_Train_Clean before corruption.
        if self.noise_ratio > 0.0:
            self.apply_noise_to_U_Train();


        # -----------------------------------------------------------------------------------------
        # Initialize loss tracking

        # Delete existing files if starting fresh (restart_iter == 0)
        # This ensures we don't append to results from previous training runs
        if self.restart_iter == 0:
            if os.path.exists(self.metrics_path):
                os.remove(self.metrics_path);
                LOGGER.info("Deleted existing metrics file: %s" % self.metrics_path);

        # Reset loss cache.
        self._metrics_cache = [];


        # -----------------------------------------------------------------------------------------
        # Compute the start, stop iteration numbers.

        n_train      : int  = self.param_space.n_train();
        start_iter   : int  = self.restart_iter;

        # Keep a boundary at the inclusive cutoff so the workflow can select one last sample.
        # Once the next boundary would exceed the cutoff, finish training without round resets.
        end_iter     : int  = min(start_iter + self.n_iter, self.max_iter);
        if end_iter > self.max_greedy_iter:
            end_iter = self.max_iter;

        # Validate and report the start, end iter numbers.
        assert end_iter >= start_iter;
        LOGGER.info("Training for %d epochs (starting at %d, going to %d) with %d training parameters" % (end_iter - start_iter, start_iter, end_iter, n_train));

        # -----------------------------------------------------------------------------------------
        # Run the iterations!

        # Profile only the one-based configured epoch.
        profiler_epoch      : int | None    = self.config.profiler_epoch
        profile_this_round  : bool          = (
            profiler_epoch is not None
            and start_iter < profiler_epoch <= end_iter
        )

        if profile_this_round:
            # Iterate with profiler on
            profiler_activities = [torch.profiler.ProfilerActivity.CPU];
            if torch.cuda.is_available():
                profiler_activities.append(torch.profiler.ProfilerActivity.CUDA);
            LOGGER.info("Writing profiler timeline traces to %s" % self.results_dir);

            # Set up the profiler and run iterations.
            # The first profiler step covers round setup; Iterate advances past it before
            # starting the epoch loop.
            wait_epoch: int = profiler_epoch - start_iter
            with torch.profiler.profile(
                activities      = profiler_activities,
                schedule        = torch.profiler.schedule(
                    wait        = wait_epoch,
                    warmup      = 0,
                    active      = 1,
                    repeat      = 1,
                ),
                on_trace_ready  = torch.profiler.tensorboard_trace_handler(
                    dir_name    = self.results_dir,
                    worker_name = "HLaSDI_train",
                ),
                record_shapes   = True,
                profile_memory  = True,
                with_stack      = True,
                with_flops      = True,
            ) as prof:
                self.Iterate(start_iter = start_iter, end_iter = end_iter, profiler = prof);

            # Build a string to hold the profiler results.
            profiler_results_list : list[str] = [
                "=" * 120,
                "HLaSDI training profiler results",
                "=" * 120,
                "",
            ]
            if torch.cuda.is_available():
                profiler_results_list.extend(
                    [
                        "--- Sorted by CUDA time total ---",
                        "",
                        prof.key_averages().table(sort_by="cuda_time_total", row_limit=30),
                        "",
                    ]
                )
            profiler_results_list.extend(
                [
                    "--- Sorted by CPU time total ---",
                    "",
                    prof.key_averages().table(sort_by="cpu_time_total", row_limit=30),
                    "",
                    "=" * 120,
                    "",
                ]
            )

            # Write profile results to file.
            profiler_table_str: str = "\n".join(profiler_results_list)
            profiler_table_path: str = os.path.join(self.results_dir, "HLaSDI_train_profile.txt");
            with open(profiler_table_path, "a", encoding="utf-8") as handle:
                handle.write(profiler_table_str)
            LOGGER.info("Wrote profiler summary to %s" % profiler_table_path);

            # Now print the profiling results!
            print(profiler_table_str, flush = True);
        else:
            self.Iterate(start_iter = start_iter, end_iter = end_iter);


        # -------------------------------------------------------------------------------------
        # Load model/params from checkpoint.

        self.encoder_decoder, iter = self.Load_Checkpoint();
        LOGGER.info("We attained our best performance on epoch %d. Replacing encoder_decoder, latent dynamics coefficients with the checkpoint from that epoch" % iter);


        # -------------------------------------------------------------------------------------
        # Wrap up

        # Now that we have completed another round of training, update the restart iteration.
        self.restart_iter = end_iter;

        # All done!
        return;



    # ---------------------------------------------------------------------------------------------
    # Save, Load
    # ---------------------------------------------------------------------------------------------

    def export(self) -> dict:
        """
        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        dict_ : dict
            A dictionary housing most of the internal variables in self. You can pass this
            dictionary to self (after initializing it using ParameterSpace, encoder_decoder, and
            LatentDynamics objects) to make a GLaSDI object whose internal state matches that of
            self.
        """

        config = self.config.model_dump(mode = "python", by_alias = True) if hasattr(self.config, "model_dump") else self.config;
        dict_ = {'U_Train'                  : self.U_Train,
                 'U_Train_Clean'            : self.U_Train_Clean,
                 'noise_ratio'              : self.noise_ratio,
                 'U_Test'                   : self.U_Test,
                 't_Train'                  : self.t_Train,
                 't_Test'                   : self.t_Test,
                 'restart_iter'             : self.restart_iter,
                 'config'                   : config,
                 'run_ID'                   : self.run_ID,
                 'checkpoint_dir'           : self.checkpoint_dir,
                 'checkpoint_file'          : self.checkpoint_file,
                 'results_dir'              : self.results_dir,
                 'figures_dir'              : self.figures_dir,
                 'normalize'                : self.normalization_enabled,
                 'data_mean'                : None if self.data_mean is None else [float(m.detach().cpu().item()) for m in self.data_mean],
                 'data_std'                 : None if self.data_std  is None else [float(s.detach().cpu().item()) for s in self.data_std]};
        return dict_;



    def load(self, dict_ : dict, run_ID : str | None = None) -> None:
        """
        Modifies self's internal state to match the one whose export method generated the dict_
        dictionary.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        dict_ : dict
            This should be a dictionary returned by calling the export method on another
            GLaSDI object. We use this to make self hav the same internal state as the object that
            generated dict_.

        run_ID : str | None
            Optional run identifier override. If None, load the run identifier serialized in
            ``dict_``. If supplied, keep all loaded trainer state but use this run identifier for
            path bookkeeping.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        Nothing!
        """

        # Extract instance variables from dict_.
        self.U_Train            : list[list[torch.Tensor]]  = dict_['U_Train'];             # len = n_train, i'th element is an n_IC element list.
        self.U_Train_Clean      : list[list[torch.Tensor]]  = dict_['U_Train_Clean'];       # len = n_train, i'th element is an n_IC element list.
        self.noise_ratio        : float                     = float(dict_['noise_ratio']);
        self.U_Test             : list[list[torch.Tensor]]  = dict_['U_Test'];              # len = n_test, i'th element is an n_IC element list.

        self.t_Train            : list[torch.Tensor]        = dict_['t_Train'];             # len = n_train.
        self.t_Test             : list[torch.Tensor]        = dict_['t_Test'];              # len = n_test.

        self.restart_iter       : int                       = dict_['restart_iter'];
        self.run_ID             : str                       = dict_['run_ID'] if run_ID is None else run_ID;
        self._Set_Run_Directories();

        # Restore normalization stats (if present).
        self.normalization_enabled = bool(dict_.get('normalize', False));
        dm = dict_.get('data_mean', None);
        ds = dict_.get('data_std', None);
        if self.normalization_enabled and (dm is not None) and (ds is not None):
            # Load scalar stats (handle both raw floats and scalar numpy arrays)
            self.data_mean = [torch.tensor(float(x) if not isinstance(x, numpy.ndarray) else float(x.item()), dtype = torch.float32) for x in dm];
            self.data_std  = [torch.tensor(float(x) if not isinstance(x, numpy.ndarray) else float(x.item()), dtype = torch.float32) for x in ds];
        else:
            self.data_mean = None;
            self.data_std  = None;

        # Next, compute n_IC.
        self.n_IC = len(self.U_Test[0]);

        # Reset transient metrics state.
        self._metrics_cache = [];


        # All done!
        return;
