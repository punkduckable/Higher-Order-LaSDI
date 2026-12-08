# -------------------------------------------------------------------------------------------------
# Imports and Setup
# -------------------------------------------------------------------------------------------------

import  logging;
import  time;

import  torch;
import  numpy;

from    HLaSDI.EncoderDecoder              import  EncoderDecoder;
from    HLaSDI.ParameterSpace              import  ParameterSpace;
from    HLaSDI.Physics                     import  Physics;
from    HLaSDI.LatentDynamics              import  LatentDynamics, InterpolatableLatentDynamics, LD_Loss_Container;
from    HLaSDI.Utilities.FiniteDifference  import  Derivative1_Order4, Derivative1_Order2_NonUniform;
from    HLaSDI.Utilities.Optimizer         import  Reset_Optimizer;
from    HLaSDI.Trainer.Trainer             import  Trainer;
from    HLaSDI.Schemas                     import  ExperimentConfig;

# Setup Logger
LOGGER : logging.Logger = logging.getLogger(__name__);



# -------------------------------------------------------------------------------------------------
# Trainer class
# -------------------------------------------------------------------------------------------------

class Second_Order_Rollout(Trainer):
    def __init__(self, 
                 physics            : Physics, 
                 encoder_decoder    : EncoderDecoder, 
                 latent_dynamics    : LatentDynamics, 
                 param_space        : ParameterSpace, 
                 config             : ExperimentConfig,
                 run_ID             : str | None = None):
        """
        This defines a Trainer sub-class which is designed to run Rollouts on latent dynamics
        that have two initial conditions (n_IC = 2). It uses the following loss functions:

            - reconstruction (autoencoder)
            - coefficient (Frobenius norm of latent dynamics coefficients)
            - LD (standard LaSDI latent dynamics loss)
            - stability (maximum eigenvalue of the symmetric part of the latent dynamics system matrix)
            - rollout (standard rollout loss)
            - IC_rollout (initial condition rollout loss)
            - consistency (MSE between time derivative of latent/reconstructed displacements and latent/reconstructed velocity)
            - chain_rule (MSE between jacobian vector product of displacement encoder/decoder with FOM/latent velocity and latent/reconstructed velocity)

        It can only be paired with Latent_Dynamics, Physics, and EncoderDecoder sub-classes which 
        also have n_IC = 2.

        **Configuration format**

        - `config['trainer']` contains base trainer settings such as `n_iter`, `max_iter`,
          `max_greedy_iter`, `normalize`, `device`, and optional `noise_ratio`.
        - Trainer-specific hyperparameters live under `config['trainer'][config['trainer']['type']]`
          (learning rate, rollout curriculum settings, and loss weights/types). This lets weak
          subclasses reuse this initializer without duplicating rollout setup.

        **Checkpointing**

        The implementation of `Iterate(...)` is responsible for calling the base-class
        `_Save_Checkpoint(...)` method whenever a new best epoch is found.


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

        config: dict
            houses the Trainer settings. This should contain a 'trainer' sub-dictionary.

        
        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        Nothing!
        """
        
        # Checks.
        n_IC                        =  2;
        assert latent_dynamics.n_IC == n_IC, "latent_dynamics.n_IC = %d, n_IC = %d" % (latent_dynamics.n_IC, n_IC);
        assert encoder_decoder.n_IC == n_IC, "encoder_decoder.n_IC = %d, n_IC = %d" % (encoder_decoder.n_IC, n_IC);
        assert physics.n_IC         == n_IC, "physics.n_IC = %d, n_IC = %d" % (physics.n_IC, n_IC);
        self.n_IC                   =  n_IC; 

        assert isinstance(config, ExperimentConfig), "config must be an ExperimentConfig, got %s" % str(type(config));
        trainer_type : str = config.trainer.type;

        LOGGER.info("Initializing a %s object with Second_Order_Rollout setup" % trainer_type); 

        # Fetch the trainer sub-dictionary.
        trainer_config                    = config.trainer;
        sub_config                        = getattr(trainer_config, trainer_type);

        # Call the super class initializer.
        super().__init__(   n_IC            = n_IC,
                            physics         = physics,
                            encoder_decoder = encoder_decoder,
                            latent_dynamics = latent_dynamics,
                            param_space     = param_space,
                            trainer_config  = trainer_config,
                            run_ID          = run_ID);


        # Fetch training hyperparameters 
        self.lr                     : float     = float(sub_config.lr);               # Learning rate for the optimizer.
        self.gradient_clip          : float     = float(sub_config.gradient_clip);     # Maximum allowable gradient magnitude; will rescale gradients if exceeded.
        self.warmup_epochs          : int       = int(sub_config.warmup_epochs);         # We warmup the learning rate for this many epochs after greedy sampling.


        # Fetch rollout hyperparameters
        self.p_rollout_init         : float     = float(sub_config.p_rollout_init);    # The proportion of the simulated we simulate forward when computing the rollout loss.
        self.rollout_update_freq    : int       = int(sub_config.rollout_update_freq);   # We increase p_rollout after this many iterations.
        self.dp_per_update          : float     = float(sub_config.dp_per_update);    # We increase p_rollout by this much each time we increase it.
        self.max_p_rollout          : float     = float(sub_config.max_p_rollout);     # Maximum value p_rollout is allowed to reach (curriculum ceiling for the frame rollout loss).

        # Rollout supervision (frame-rollout mode; safe for non-autonomous latent dynamics):
        #
        # Randomly select `n_rollouts` rollable start frames per training trajectory per epoch,
        # rollout each one using the *true* absolute-time grid slice t[k:j], and compare full
        # predicted trajectories against the true trajectory slice (no interpolation).
        self.n_rollouts             : int       = int(sub_config.n_rollouts);
        
        # Fetch IC rollout hyperparameters.
        self.p_IC_rollout_init      : float     = float(sub_config.p_IC_rollout_init);    # The proportion of the simulation we simulate forward when computing the IC rollout loss.
        self.IC_rollout_update_freq : int       = int(sub_config.IC_rollout_update_freq);   # We increase p_IC_rollout after this many iterations.
        self.IC_dp_per_update       : float     = float(sub_config.IC_dp_per_update);    # We increase p_IC_rollout by this much each time we increase it.
        self.max_p_IC_rollout       : float     = float(sub_config.max_p_IC_rollout);      # Maximum value p_IC_rollout is allowed to reach (curriculum ceiling for the IC rollout loss).

        # Fetch loss information.
        self.loss_weights           : dict      = sub_config.loss_weights.model_dump(mode = "python", by_alias = True);    # A dictionary housing the weights of the various parts of the loss function.
        self.loss_types             : dict      = sub_config.loss_types.model_dump(mode = "python", by_alias = True);      # A dictionary housing the type of loss function (MSE or MAE) for each part of the loss function.

        # Set up the loss functions.
        LOGGER.info("Setting up the optimizer with a learning rate of %f" % (self.lr));
        self.MSE                            = torch.nn.MSELoss(reduction = 'mean');
        self.MAE                            = torch.nn.L1Loss(reduction = 'mean');

        # All done!
        return;


    # ---------------------------------------------------------------------------------------------
    # Rollout losses
    # ---------------------------------------------------------------------------------------------

    def _rollout_losses(
            self,
            Latent_States         : list[list[torch.Tensor]],
            U_Train_device        : list[list[torch.Tensor]],
            t_Train_device        : list[torch.Tensor],
            t_Train_np            : list[numpy.ndarray],
            encoder_decoder_device: EncoderDecoder,
            p_rollout            : float,
            device               : torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Simulate all sampled windows once and compute the four rollout losses.

        Sampling follows the original parameter-then-window order. For training
        parameter i, n_t(i) is its number of frames, n_z is the latent dimension,
        and frame_shape is the shape of one full-order frame. Each window
        contributes its own mean error; those means are averaged within each
        training parameter and then summed over parameters. Thus long windows
        do not gain extra weight. The latent dynamics owns any CUDA padding.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        Latent_States : list[list[torch.Tensor]], len = n_train
            Encoded training trajectories. Latent_States[i] is ``[Z_D_i, Z_V_i]``;
            both tensors have shape (n_t(i), n_z). Element [k, j] of Z_D_i or
            Z_V_i is latent displacement or velocity coordinate j at the k'th
            time in t_Train_device[i].

        U_Train_device : list[list[torch.Tensor]], len = n_train
            Full-order training trajectories on `device`. U_Train_device[i] is
            ``[D_i, V_i]``; both tensors have shape (n_t(i), *frame_shape).
            D_i[k, ...] and V_i[k, ...] are the displacement and velocity
            targets at t_Train_device[i][k], in the trainer's target space
            (normalized when training normalization is enabled).

        t_Train_device : list[torch.Tensor], len = n_train
            Full time grids on `device`. Tensor i has shape (n_t(i),), and
            t_Train_device[i][k] is the absolute time of frame k for parameter i.

        t_Train_np : list[numpy.ndarray], len = n_train
            CPU copies of the same full time grids. Array i has shape (n_t(i),),
            and t_Train_np[i][k] equals t_Train_device[i][k]. It is used for
            sampling, endpoint selection, and the scalar CPU solver.

        encoder_decoder_device : EncoderDecoder
            Autoencoder on `device`. Its Decode method maps all concatenated
            valid latent predictions to displacement and velocity frames in
            the same target space as U_Train_device.

        p_rollout : float
            Fraction of each parameter's full time span requested for a
            rollout window: duration_i = p_rollout * (t_i[-1] - t_i[0]).

        device : torch.device | str
            Device for the returned losses, encoded states, and FOM targets.
            CUDA uses device-resident time-grid slices; CPU uses NumPy slices.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        loss_ROM_D, loss_ROM_V, loss_FOM_D, loss_FOM_V : torch.Tensor
            Single-element losses for latent displacement, latent velocity,
            decoded displacement, and decoded velocity, respectively. For
            each term, mean errors over a window's valid frames and features,
            mean the windows for each training parameter, then sum parameters.
        """

        # -----------------------------------------------------------------------------------------
        # Select rollout windows for each parameter.

        n_train                 : int                                   = len(Latent_States);
        initial_conditions      : list[list[torch.Tensor]]              = []; # [Z_D(start), Z_V(start)] per window.
        time_windows            : list[numpy.ndarray | torch.Tensor]    = []; # Absolute times from start through end, inclusive.
        reference_domains       : list[numpy.ndarray | torch.Tensor]    = []; # Full grids, not cropped window grids.
        parameter_rows          : list[numpy.ndarray]                   = []; # Repeated parameter row for each sampled window.
        lengths                 : list[int]                             = []; # Number of valid frames per window.
        target_Z_D              : list[torch.Tensor]                    = []; # Entry b has shape [lengths[b], n_z].
        target_Z_V              : list[torch.Tensor]                    = []; # Entry b has shape [lengths[b], n_z].
        target_D                : list[torch.Tensor]                    = []; # Entry b has shape [lengths[b], *frame_shape].
        target_V                : list[torch.Tensor]                    = []; # Entry b has shape [lengths[b], *frame_shape].
        rollouts_per_parameter  : list[int]                             = [0] * n_train; # Count of sampled windows for parameter i.
        use_device_grids        : bool                                  = torch.device(device).type == "cuda";

        with self._profile_region("HLaSDI/rollout_loss/pack"):
            for i in range(n_train):
                # First, we need to pick frames to rollout. To do this, we first need to idenfity
                # which frames even can be rolled out.
                t_i         : torch.Tensor  = t_Train_device[i];
                t_i_np      : numpy.ndarray = t_Train_np[i];
                n_t_i       : int           = t_i.shape[0];
                if n_t_i < 2:
                    continue;

                # A frame is rollable only if the requested physical-time duration fits before the 
                # final time of this full trajectory.
                tf          : float         = float(t_i_np[-1]);
                duration    : float         = float(p_rollout * (tf - float(t_i_np[0])));
                if duration <= 0.0:
                    continue;
                rollable    : numpy.ndarray = numpy.where(t_i_np + duration <= tf)[0];
                if rollable.size == 0:
                    continue;

                # Select fames to rollout. 
                n_roll_i : int = min(int(self.n_rollouts), int(rollable.size));
                start_indices : numpy.ndarray = numpy.random.choice(
                    rollable, size = n_roll_i, replace = False);
                
                # Fetch the complete latent and FOM trajectories for parameter i.
                Z_D_i, Z_V_i    = Latent_States[i];
                D_i, V_i        = U_Train_device[i];
                for k in start_indices:
                    # Identify the stopping frame for each rollout window. To do this, we select 
                    # the frame closest to the desired endpoint. Keep j at/after k and include 
                    # at least one RK4 interval when a later frame exists; [k:end] is the full 
                    # supervised window.
                    k_int : int = int(k);
                    end_target : float = float(t_i_np[k_int]) + duration;
                    j_int : int = int(numpy.argmin(numpy.abs(t_i_np - end_target)));
                    if j_int < k_int:
                        j_int = k_int;
                    if j_int == k_int and k_int + 1 < n_t_i:
                        j_int = k_int + 1;
                    end : int = j_int + 1;

                    # Record the time values + reference domain for each rollout.
                    time_windows.append(t_i[k_int:end] if use_device_grids else t_i_np[k_int:end]);
                    reference_domains.append(t_i if use_device_grids else t_i_np);

                    # Fetch initial conditions, parameter values.
                    initial_conditions.append([Z_D_i[k_int, :], Z_V_i[k_int, :]]);
                    parameter_rows.append(self.param_space.train_space[i, :]);
                    lengths.append(end - k_int);

                    # Record target latent, real states.
                    target_Z_D.append(Z_D_i[k_int:end, :]);
                    target_Z_V.append(Z_V_i[k_int:end, :]);
                    target_D.append(D_i[k_int:end, ...]);
                    target_V.append(V_i[k_int:end, ...]);
                    rollouts_per_parameter[i] += 1;

        # Some parameters may have no rollable windows. If all are empty,
        # their contribution is zero and there is nothing to simulate/decode.
        n_windows   : int           = len(lengths);
        zero        : torch.Tensor  = torch.zeros(1, dtype = torch.float32, device = device);
        self._cache_metric("rollout/batch_size", n_windows);
        if n_windows == 0:
            return zero, zero.clone(), zero.clone(), zero.clone();

        # Record metrics.
        total_frames    : int = sum(lengths);
        max_length      : int = max(lengths);
        self._cache_metric("rollout/min_frames", min(lengths));
        self._cache_metric("rollout/mean_frames", total_frames / n_windows);
        self._cache_metric("rollout/max_frames", max_length);
        self._cache_metric("rollout/T_max", max_length);
        self._cache_metric("rollout/padding_efficiency", total_frames / (n_windows * max_length));

        # -----------------------------------------------------------------------------------------
        # Call simulate to generate all rollouts

        with self._profile_region("HLaSDI/rollout_loss/simulate"):
            predictions : list[list[torch.Tensor]] = self.latent_dynamics.simulate(
                IC=initial_conditions,
                t_Grid=time_windows,
                params=numpy.stack(parameter_rows, axis=0),
                time_domain=reference_domains);
        assert len(predictions) == n_windows;
        for prediction, length in zip(predictions, lengths):
            assert prediction[0].shape[0] == prediction[1].shape[0] == length;

        # Stack rollouts along their 0 axis so that we only need to execute a single decode.
        Z_D_pred : torch.Tensor = torch.cat([prediction[0] for prediction in predictions], dim = 0); # [N, n_z]
        Z_V_pred : torch.Tensor = torch.cat([prediction[1] for prediction in predictions], dim = 0); # [N, n_z]
        with self._profile_region("HLaSDI/rollout_loss/decode"):
            D_pred, V_pred = encoder_decoder_device.Decode(Z_D_pred, Z_V_pred);
        assert D_pred.shape[0] == V_pred.shape[0] == total_frames;

        # -----------------------------------------------------------------------------------------
        # Compute losses
        # 
        #    loss = \sum_{\theta} 
        #               \frac{1}{# rollouts per parameter}
        #               \sum_{rollout windows for \theta}
        #                   \frac{1}{number of frames in rollout}
        #                   \sum_{frame in rollout}
        #                           error between prediction, target for this frame.

        with self._profile_region("HLaSDI/rollout_loss/loss"):
            # Concatenate targets in exactly the same order.
            Z_D_tgt     : torch.Tensor = torch.cat(target_Z_D, dim = 0);    # [N, n_z]
            Z_V_tgt     : torch.Tensor = torch.cat(target_Z_V, dim = 0);    # [N, n_z]
            D_tgt       : torch.Tensor = torch.cat(target_D, dim = 0);      # [N, *frame_shape]
            V_tgt       : torch.Tensor = torch.cat(target_V, dim = 0);      # [N, *frame_shape]
            
            # Compute differences between targets, predictions
            differences : tuple[torch.Tensor, ...] = (
                Z_D_tgt - Z_D_pred, Z_V_tgt - Z_V_pred,
                D_pred - D_tgt, V_pred - V_tgt);

            # Reduce the differences along the features dimension. If we are using MSE loss, then
            # for each difference, we need to square (by component), then mean the result (across
            # the features). dimension 0 corresponds to time, 1 to features, so the mean is across 
            # the 1 dimension. MAE is similar, but with abs value in place of square.
            if self.loss_types['rollout'] == "MSE":
                frame_errors : torch.Tensor = torch.stack([
                    difference.square().reshape(total_frames, -1).mean(dim=1)
                    for difference in differences], dim=1);        # [N, 4]
            elif self.loss_types['rollout'] == "MAE":
                frame_errors = torch.stack([
                    difference.abs().reshape(total_frames, -1).mean(dim=1)
                    for difference in differences], dim=1);        # [N, 4]
            else:
                raise ValueError("Invalid rollout loss type: %s" % self.loss_types['rollout']);

            # Each row of frame_errors contains four errors, already averaged over features.
            # Earlier, we stacked the rollouts in window order. To get the mean loss for each
            # rollout, we split the frame_errors rows using each window's frame count, then
            # average over its frames. Each window contributes one mean, so a longer window does 
            # not receive more weight than a shorter window.
            window_means : torch.Tensor = torch.stack([
                errors.mean(dim=0)
                for errors in frame_errors.split(lengths, dim=0)]);  # [B, 4]

            # Packing visits parameters in order and appends all windows for one parameter
            # together. Its window means therefore occupy one consecutive slice. Average
            # that slice, then SUM the means over parameters; do not average parameters or
            # all frames together. A parameter with no windows contributes zero.
            #
            # lengths and rollouts_per_parameter are Python lists of integers. The offsets
            # are also Python integers, so the loop does not read CUDA tensor values.
            # mean and addition stay on the tensor device and retain gradients;
            # no GPU-to-CPU synchronization is needed.
            losses : torch.Tensor = frame_errors.new_zeros(4);
            offset : int = 0;
            for count in rollouts_per_parameter:
                # Find the end of this parameter's window slice in window_means.
                parameter_end : int = offset + count;
                if count > 0:
                    # Compute loss for this parameter.
                    parameter_mean : torch.Tensor = window_means[offset:parameter_end].mean(dim=0); # [4]
                    losses = losses + parameter_mean;
                
                # Update the offset for the next parameter.
                offset = parameter_end;

        # All done :) 
        return losses[0], losses[1], losses[2], losses[3];



    def _IC_rollout_losses(
            self,
            U_Train_device        : list[list[torch.Tensor]],
            t_Train_device        : list[torch.Tensor],
            t_Train_np            : list[numpy.ndarray],
            encoder_decoder_device: EncoderDecoder,
            p_IC_rollout          : float,
            device                : torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Compute the four rollout losses (FOM and ROM for D and V) from the FOM initial
        conditions.

        The method begins by selecting the portion of each time-grid corresponding to the
        current p_IC_rollout proportion. It encodes all physics initial conditions in one
        batch, makes one simulation call, then decodes only valid predicted frames in one
        batch. SOME and SOME_weak use the fast batched RK4 path on CUDA; CPU uses scalar RK4.
        The latent dynamics owns padding and returns valid frames only.

        We compute each loss by taking the mean over the parameter's valid frames and
        features, then sum these means over parameters. To ensure the losses are differentiable
        functions of the LD coefficients and encoder/decoder parameters, we keep gradients through
        both prediction and target encodings.
        Encoder and decoder operations must act on each frame independently, as in the
        library's current autoencoders. No encoded states are cached between epochs.

        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        U_Train_device : list[list[torch.Tensor]], len = n_train
            Full-order training targets on `device`. The i'th element is a two element list holding
            [D_i, V_i]. D_i and V_i are tensors of shape (n_t(i), *frame_shape) holding the
            displacement and velocity for the i'th combination of parameters, respectively. When
            normalization is enabled, each element of U_Train_device must be normalized BEFORE
            calling this method.

        t_Train_device : list[torch.Tensor], len = n_train
            Full time grids on `device`. Grid i has shape (n_t(i),), with strictly
            increasing absolute times. Its entries specify the times corresponding to the frames
            in U_Train_device[i]. U_Train_device[i][0][j, ...] and U_Train_device[i][1][j, ...]
            represent displacement and velocity at t_Train_device[i][j] for the i'th
            combination of parameter values. We use slices of this grid as the simulation times.

        t_Train_np : list[numpy.ndarray], len = n_train
            A list of CPU NumPy copies of the full time grids. Array i must have the same
            dtype, shape, and values as t_Train_device[i]. We use these arrays to select
            prefixes without CUDA synchronization for each time point.

        encoder_decoder_device : EncoderDecoder
            This is the EncoderDecoder object we use to encode/decode frames. It should live on
            `device`. Raw physics ICs are normalized before encoding; predictions and training
            targets use the same target space.

        p_IC_rollout : float
            Fraction of the full time span to simulate. This must be in [0, 1]. For the i'th
            parameter combination, letting t_i = t_Train_device[i], we simulate the latent IC
            corresponding to the i'th combination of parameters forward to all time steps whose
            time is <= t_i[0] + p_IC_rollout * (t_i[-1] - t_i[0]), rounded to the grid dtype.

        device : torch.device | str
            Device for the IC tensors and returned losses.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        loss_ROM_D, loss_ROM_V, loss_FOM_D, loss_FOM_V : torch.Tensor
            Single-element losses for latent displacement, latent velocity, full-order
            displacement, and full-order velocity, in that order.
        """

        # -----------------------------------------------------------------------------------------
        # Checks

        # Check that the proportion is in [0, 1] and that targets and both grid lists
        # have the same length.
        assert isinstance(p_IC_rollout, float), "type(p_IC_rollout) = %s" % str(type(p_IC_rollout));
        assert p_IC_rollout >= 0.0 and p_IC_rollout <= 1.0, "p_IC_rollout = %f" % p_IC_rollout;
        n_train : int = len(U_Train_device);
        assert len(t_Train_device) == len(t_Train_np) == n_train;

        # -----------------------------------------------------------------------------------------
        # Pack one IC rollout for each training parameter.

        zero : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
        self._cache_metric("IC_rollout/batch_size", n_train);
        if n_train == 0:
            return zero, zero.clone(), zero.clone(), zero.clone();

        FOM_IC_D          : list[numpy.ndarray]     = [];   # One raw displacement IC per parameter.
        FOM_IC_V          : list[numpy.ndarray]     = [];   # One raw velocity IC per parameter.
        time_windows      : list[torch.Tensor]      = [];   # Prefixes of the original time grids.
        reference_domains : list[numpy.ndarray | torch.Tensor] = []; # Full grids for gate normalization.
        parameter_rows    : list[numpy.ndarray]     = [];   # Parameter rows in the same order as the ICs.
        lengths           : list[int]               = [];   # Valid frame count for each parameter.
        target_D          : list[torch.Tensor]      = [];   # Unpadded displacement target views.
        target_V          : list[torch.Tensor]      = [];   # Unpadded velocity target views.
        use_device_grids  : bool                    = torch.device(device).type == "cuda";

        with self._profile_region("HLaSDI/IC_rollout_loss/pack"):
            for i in range(n_train):
                # Use the requested horizon, rounded to the grid dtype. Include timestamps
                # equal to the cutoff. A short horizon can contain only the initial frame.
                t_i_np : numpy.ndarray  = t_Train_np[i];        # [n_t(i)]
                t0     : float          = float(t_i_np[0]);
                tf     : float          = float(t_i_np[-1]);
                cutoff : numpy.ndarray  = numpy.asarray(p_IC_rollout * (tf - t0) + t0, dtype = t_i_np.dtype);
                length : int            = int(numpy.searchsorted(t_i_np, cutoff, side = "right"));
                assert length > 0, "IC rollout produced 0 time steps";

                # Select existing device-data views. Keep full reference domains separate
                # from prefixes so the curriculum does not change the gate's time scaling.
                time_windows.append(t_Train_device[i][:length]);
                reference_domains.append(t_Train_device[i] if use_device_grids else t_i_np);
                target_D.append(U_Train_device[i][0][:length]);
                target_V.append(U_Train_device[i][1][:length]);
                lengths.append(length);

                # Obtain true physics ICs, not the first training frames.
                param_i  : numpy.ndarray = self.param_space.train_space[i, :];
                FOM_IC_i : list[numpy.ndarray] = self.physics.initial_condition(param_i);
                parameter_rows.append(param_i);
                FOM_IC_D.append(FOM_IC_i[0]);
                FOM_IC_V.append(FOM_IC_i[1]);

            # Stack the D, V ICs to get a tensor holding the ICs for each parameter. 
            D_IC : torch.Tensor = torch.tensor(numpy.stack(FOM_IC_D), dtype = torch.float32, device = device); # [B, *frame_shape]
            V_IC : torch.Tensor = torch.tensor(numpy.stack(FOM_IC_V), dtype = torch.float32, device = device); # [B, *frame_shape]
            
            # Normalize the statcked FOM ICs
            if self.has_normalization():
                D_IC = self.normalize(D_IC, 0);
                V_IC = self.normalize(V_IC, 1);

        total_frames : int = sum(lengths);
        max_length   : int = max(lengths);
        self._cache_metric("IC_rollout/min_frames", min(lengths));
        self._cache_metric("IC_rollout/mean_frames", total_frames / n_train);
        self._cache_metric("IC_rollout/max_frames", max_length);
        self._cache_metric("IC_rollout/T_max", max_length);
        self._cache_metric("IC_rollout/padding_efficiency", total_frames / (n_train * max_length));

        # -----------------------------------------------------------------------------------------
        # Solve latent dynamics for all parameter trajectories with one simulate call

        # Encode the FOM ICs to get the ROM ICs
        with self._profile_region("HLaSDI/IC_rollout_loss/encode_IC"):
            Z_D_IC, Z_V_IC = encoder_decoder_device.Encode(D_IC, V_IC); # [B, n_z]
        
        # Repackage the ICs; one list item per parameter value. 
        initial_conditions : list[list[torch.Tensor]] = [
            [Z_D_IC[i], Z_V_IC[i]] for i in range(n_train)];

        # Simulate latent dynamics for all ICs.
        with self._profile_region("HLaSDI/IC_rollout_loss/simulate"):
            predictions : list[list[torch.Tensor]] = self.latent_dynamics.simulate(
                IC          = initial_conditions,
                t_Grid      = time_windows,
                params      = numpy.stack(parameter_rows),
                time_domain = reference_domains);
        assert len(predictions) == n_train;
        for prediction, length in zip(predictions, lengths):
            assert prediction[0].shape[0] == prediction[1].shape[0] == length;

        # Concatenate the simulated frames (for each parameter combination) so that we can execute
        # # a single decode. 
        Z_D_predict : torch.Tensor = torch.cat([prediction[0] for prediction in predictions], dim = 0); # [N, n_z]
        Z_V_predict : torch.Tensor = torch.cat([prediction[1] for prediction in predictions], dim = 0); # [N, n_z]
        
        # Decode the concatenated, simulated frames.
        with self._profile_region("HLaSDI/IC_rollout_loss/decode"):
            D_predict, V_predict = encoder_decoder_device.Decode(Z_D_predict, Z_V_predict);
        assert D_predict.shape[0] == V_predict.shape[0] == total_frames;

        # Concatenate the targets as well (using the same ordeR).
        D_target : torch.Tensor = torch.cat(target_D, dim = 0); # [N, *frame_shape]
        V_target : torch.Tensor = torch.cat(target_V, dim = 0); # [N, *frame_shape]

        # Encode the concatenated targets.
        with self._profile_region("HLaSDI/IC_rollout_loss/encode_targets"):
            Z_D_target, Z_V_target = encoder_decoder_device.Encode(D_target, V_target);

        # -----------------------------------------------------------------------------------------
        # Compute the four losses: mean each parameter's frames/features, then sum parameters.

        with self._profile_region("HLaSDI/IC_rollout_loss/loss"):
            # First, compute differences between targets, predictions... store them in a tuple
            differences : tuple[torch.Tensor, ...] = (
                Z_D_target - Z_D_predict, Z_V_target - Z_V_predict,
                D_target - D_predict, V_target - V_predict);

            # Reduce the differences along the features dimension. If we are using MSE loss, then
            # for each difference, we need to square (by component), then mean the result (across
            # the features). dimension 0 corresponds to time, 1 to features, so the mean is across 
            # the 1 dimension. MAE is similar, but with abs value in place of square.
            if self.loss_types['IC_rollout'] == "MSE":
                frame_errors : torch.Tensor = torch.stack([
                    difference.square().reshape(total_frames, -1).mean(dim=1)
                    for difference in differences], dim=1); # [N, 4]
            elif self.loss_types['IC_rollout'] == "MAE":
                frame_errors = torch.stack([
                    difference.abs().reshape(total_frames, -1).mean(dim=1)
                    for difference in differences], dim=1); # [N, 4]
            else:
                return zero, zero.clone(), zero.clone(), zero.clone();

            # Recover the per-frame MSE or MAE error for each parameter. We do this as follows: For
            # each parameter, extract the slice of frame_errors corresponding to that parameter 
            # value. Then, average the losses in this slice to get the parameter's loss 
            # contribution.
            parameter_means : torch.Tensor = torch.stack([
                errors.mean(dim=0)
                for errors in frame_errors.split(lengths, dim=0)]); # [B, 4]

            # Finally, SUM the per-parameter means so longer trajectories do not gain extra weight. 
            losses : torch.Tensor = parameter_means.sum(dim=0);      # [4]

        # Return losses tensors with shape [1]; this pleases the loss callers. 
        return losses[0:1], losses[1:2], losses[2:3], losses[3:4];



    # ---------------------------------------------------------------------------------------------
    # Iterate
    # ---------------------------------------------------------------------------------------------

    def Iterate(self, 
                start_iter      : int, 
                end_iter        : int,
                profiler        : torch.profiler.profile | None = None) -> None:
        """
        Run one training round for a second-order system (`n_IC = 2`).

        This trainer is designed for higher-order physics where the state is represented via
        multiple time derivatives (e.g., displacement and velocity). Concretely, each training
        trajectory provides two streams `U_D(t)` and `U_V(t)` and the EncoderDecoder is expected
        to encode/decode these jointly (see `Autoencoder_Pair`).

        Each epoch in `[start_iter, end_iter)` typically performs:

        - Forward passes to obtain latent trajectories and reconstructions
        - Latent dynamics/coefficient/stability loss evaluation via `latent_dynamics.compute_losses(...)`
        - Higher-order consistency losses (e.g., chain-rule and consistency penalties)
        - Optional rollout and IC-rollout losses (curriculum-controlled)
        - Checkpoint selection using the current loss before the optimizer update
        - Backpropagation + gradient clipping + optimizer step

        **Checkpointing (important)**

        When an eligible epoch improves the loss, this method saves the scored state before
        backward and the optimizer update. `Trainer._Save_Checkpoint(...)` stores:

        - EncoderDecoder weights
        - the LatentDynamics state, including native training coefficient dictionaries

        This ensures `Trainer.train()` can restore the model and coefficients from the best epoch
        of the round, which is what greedy sampling should use.

        **Loss logging**

        This method records scalar loss totals and timings using the base-class helpers
        `_cache_metric(...)`.


        -------------------------------------------------------------------------------------------
        Arguments:
        -------------------------------------------------------------------------------------------

        start_iter : int
            The index of the first training iteration. Must have start_iter <= end_iter.

        end_iter : int 
            The index of the last training iteration. Must have start_iter <= end_iter.

        profiler : torch.profiler.profile | None
            An optional torch profiler that can be used to profile Iterate.

            
        -------------------------------------------------------------------------------------------
        Returns:
        -------------------------------------------------------------------------------------------

        None! 
        """
        
        # -------------------------------------------------------------------------------------
        # Setup. 

        # Only final-curriculum epochs may compete for the best checkpoint. Build and report the
        # schedule before allocating optimizer/device state so an invalid round fails immediately.
        checkpoint_schedule = self.prepare_checkpoint_schedule(
            start_iter = start_iter,
            end_iter   = end_iter,
        );

        # Map trainable state to self's device before constructing the optimizer.  This keeps
        # checkpoint-restored LD coefficients from staying on CPU during a GPU training round.
        device                  : str                       = self.device;
        encoder_decoder_device  : EncoderDecoder            = self.encoder_decoder.to(device);
        self.latent_dynamics.move_parameters_to_device(device);

        # Reset optimizer.
        optimizer_parameters_list   : list[torch.Tensor] = self._optimizer_parameters();
        self.optimizer = torch.optim.Adam(  optimizer_parameters_list, 
                                            lr              = self.lr, 
                                            weight_decay    = 1.0e-5, 
                                            foreach         = True);
        Reset_Optimizer(self.optimizer);

        # Fetch parameters. Note that p_rollout and p_IC_rollout can be negative.
        # IMPORTANT: Calculate rollout proportions using epochs within CURRENT round (not accumulated restart_iter).
        # This ensures rollout starts small after each greedy sampling and gradually increases.
        n_train                 : int               = self.param_space.n_train();
        epochs_in_round         : int               = 0;  # Will be updated each iteration
        p_rollout               : float             = min(self.max_p_rollout,    self.p_rollout_init    + self.dp_per_update   *(epochs_in_round//self.rollout_update_freq));
        p_IC_rollout            : float             = min(self.max_p_IC_rollout, self.p_IC_rollout_init + self.IC_dp_per_update*(epochs_in_round//self.IC_rollout_update_freq));
        best_loss               : float             = numpy.inf;                    # Lowest final-curriculum loss in this round.
        checkpoint_saved        : bool              = False;                        # Ensure the eligible window produces a checkpoint.


        # Strong-form derivative losses are usually not reliable when training data is noisy.
        if(self.noise_ratio > 0):
            if self.loss_weights.get('consistency', 0.0) > 0.0:
                LOGGER.warning(
                    "noise_ratio = %f but consistency weight = %f and weak form is DISABLED. "
                    "Finite-difference consistency losses are unreliable with noisy data; "
                    "consider using Second_Order_Weak or setting consistency weight to 0." % (self.noise_ratio, self.loss_weights['consistency']));
            if self.loss_weights.get('chain_rule', 0.0) > 0.0:
                LOGGER.warning(
                    "noise_ratio = %f but chain_rule weight = %f and weak form is DISABLED. "
                    "Strong-form chain-rule losses compare against noisy FOM velocity and use FD of noisy "
                    "latent states; consider using Second_Order_Weak or setting chain_rule weight to 0." % (self.noise_ratio, self.loss_weights['chain_rule']));

        U_Train_device          : list[list[torch.Tensor]]  = [];
        t_Train_device          : list[torch.Tensor]        = [];
        for i in range(n_train):
            t_Train_device.append(self.t_Train[i].to(device));
            
            ith_U_Train_device  : list[torch.Tensor] = [];
            for j in range(self.n_IC):
                ith_U_Train_device.append(self.U_Train[i][j].to(device));
            U_Train_device.append(ith_U_Train_device);

        # Cache CPU/NumPy time grids once per training round.  These are used only for rollout
        # window selection, so keeping them on CPU avoids repeated GPU->CPU synchronization from
        # t_i.detach().cpu().numpy() inside the epoch loop.
        t_Train_np: list[numpy.ndarray] = [
            self.t_Train[i].detach().cpu().numpy()
            for i in range(n_train)
        ];

        # -----------------------------------------------------------------------------------------
        # Run the iterations!

        if profiler is not None:
            profiler.step();  # End round setup before profiling an epoch.

        for iter in range(start_iter, end_iter):
            step_timer : float = time.perf_counter();
            LOGGER.debug("=" * 80);
            LOGGER.debug("Starting training iteration %d/%d" % (iter + 1, end_iter));


            # -------------------------------------------------------------------------------------
            # Warmup the learning rate for the first few epochs after greedy sampling.
            # NOTE: epochs_in_round will be recalculated later for rollout updates.

            epochs_in_round     : int = iter - start_iter;  # Progress within current training round
            if self.warmup_epochs > 0 and epochs_in_round < self.warmup_epochs:
                # Reduce LR for warmup period
                warmup_scale = 0.1 + 0.9 * (float(epochs_in_round) / float(self.warmup_epochs));
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.lr * warmup_scale;
                LOGGER.info("Warmup: LR scaled to %.6f (epoch %d/%d in round)" % (self.lr * warmup_scale, epochs_in_round, end_iter - start_iter));
            else:
                # Restore full LR
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.lr;


            # -------------------------------------------------------------------------------------
            # Check if we need to update p_rollout (curriculum over horizon length).
            # NOTE: Use epochs_in_round (not iter) to reset rollout progression each training round.

            if(self.loss_weights['rollout'] > 0 and epochs_in_round > 0 and ((epochs_in_round % self.rollout_update_freq) == 0)):
                p_rollout = min(self.max_p_rollout, self.p_rollout_init + self.dp_per_update*(epochs_in_round//self.rollout_update_freq));
                LOGGER.info("p_rollout is now %f (epoch %d/%d in current round)" % (p_rollout, epochs_in_round, end_iter - start_iter));


            # -------------------------------------------------------------------------------------
            # Check if we need to update IC rollout parameters
            # NOTE: Use epochs_in_round (not iter) to reset IC rollout progression each training round

            if(self.loss_weights['IC_rollout'] > 0 and epochs_in_round > 0 and ((epochs_in_round % self.IC_rollout_update_freq) == 0)):
                # Update IC rollout proportion.
                p_IC_rollout = min(self.max_p_IC_rollout, self.p_IC_rollout_init + self.IC_dp_per_update*(epochs_in_round//self.IC_rollout_update_freq));
                LOGGER.info("p_IC_rollout is now %f (epoch %d/%d in current round)" % (p_IC_rollout, epochs_in_round, end_iter - start_iter));


            # -------------------------------------------------------------------------------------
            # Main epoch loop + setup.

            # Initialize losses. 
            loss_recon_D            : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_recon_V            : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_consistency_Z      : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_consistency_U      : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_chain_rule_U       : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_chain_rule_Z       : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_rollout_FOM_D      : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_rollout_FOM_V      : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_rollout_ROM_D      : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_rollout_ROM_V      : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_IC_rollout_D       : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_IC_rollout_V       : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_IC_rollout_Z_D     : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);
            loss_IC_rollout_Z_V     : torch.Tensor = torch.zeros(1, dtype = torch.float32, device = device);

            # Setup. 
            Latent_States           : list[list[torch.Tensor]]  = [];       # len = n_train. i'th element is 2 element list of (n_t_i, n_z) arrays.
            forward_timer           : float                     = 0.0;
            recon_loss_timer        : float                     = 0.0;
            consistency_loss_timer  : float                     = 0.0;
            chain_rule_loss_timer   : float                     = 0.0;

            # Cycle through the combinations of parameter values.
            for i in range(n_train):
                # Setup. 
                D_i         : torch.Tensor  = U_Train_device[i][0];
                V_i         : torch.Tensor  = U_Train_device[i][1];

                t_Grid_i    : torch.Tensor  = t_Train_device[i];
                n_t_i       : int           = t_Grid_i.shape[0];


                # -----------------------------------------------------------------------------
                # Forward pass

                timer : float = time.perf_counter();
                LOGGER.debug("Forward Pass (Autoencoder_Pair) - start for parameter combination %d" % i);

                # Run the forward pass. This results in an n_train element list whose i'th 
                # element is a 2 element list whose j'th element is a tensor of shape 
                # (n_t(i), physics.Frame_Shape) whose [k, ...] slice holds our prediction for 
                # the j'th time derivative of the FOM solution at time t_Grid[i][k] when we use 
                # the i'th combination of parameter values. Here, n_t(i) is the number of time 
                # steps in the solution for the i'th combination of parameter values. 
                with self._profile_region("HLaSDI/forward_encode"):
                    Z_i = list(encoder_decoder_device.Encode(*U_Train_device[i]));
                Z_D_i   : torch.Tensor              = Z_i[0];       # shape (n_t(i), n_z)
                Z_V_i   : torch.Tensor              = Z_i[1];       # shape (n_t(i), n_z)
                
                Latent_States.append(Z_i);

                with self._profile_region("HLaSDI/forward_decode"):
                    U_Pred_i = list(encoder_decoder_device.Decode(*Z_i));
                D_Pred_i    : torch.Tensor          = U_Pred_i[0];  # shape = (n_t(i), physics.Frame_Shape)
                V_Pred_i    : torch.Tensor          = U_Pred_i[1];  # shape = (n_t(i), physics.Frame_Shape)

                LOGGER.debug("Forward Pass (Autoencoder_Pair) - complete for parameter combination %d" % i);
                forward_timer += time.perf_counter() - timer;


                # ----------------------------------------------------------------------------
                # Reconstruction loss

                if(self.loss_weights['recon'] > 0):
                    timer : float = time.perf_counter();
                    LOGGER.debug("Reconstruction Loss (Autoencoder_Pair) - start for parameter combination %d" % i);

                    # Compute differences once
                    diff_D = (D_i - D_Pred_i);
                    diff_V = (V_i - V_Pred_i);
                    
                    # Compute losses from normalized differences
                    if(self.loss_types['recon'] == "MSE"):
                        with self._profile_region("HLaSDI/reconstruction_loss"):
                            recon_D_loss_ith_param = torch.mean(diff_D**2);
                            recon_V_loss_ith_param = torch.mean(diff_V**2);
                    elif(self.loss_types['recon'] == "MAE"):
                        with self._profile_region("HLaSDI/reconstruction_loss"):
                            recon_D_loss_ith_param = torch.mean(torch.abs(diff_D));
                            recon_V_loss_ith_param = torch.mean(torch.abs(diff_V));
                    else:
                        recon_D_loss_ith_param = torch.zeros(1, dtype = torch.float32, device = device);
                        recon_V_loss_ith_param = torch.zeros(1, dtype = torch.float32, device = device);
                    
                    loss_recon_D += recon_D_loss_ith_param;
                    loss_recon_V += recon_V_loss_ith_param;
                    
                    LOGGER.debug("Reconstruction Loss (Autoencoder_Pair) - complete for parameter combination %d" % i);
                    recon_loss_timer += time.perf_counter() - timer;


                # --------------------------------------------------------------------------------
                # Consistency losses

                if(self.loss_weights['consistency'] > 0):
                    timer : float = time.perf_counter();
                    LOGGER.debug("Consistency Loss (Autoencoder_Pair) - start for parameter combination %d" % i);

                    # Make sure Z_V actually looks like the time derivative of Z_D. 
                    if(self.physics.Uniform_t_Grid == True):
                        h               : float             = t_Grid_i[1] - t_Grid_i[0];
                        dZ_Di_dt        : torch.Tensor      = Derivative1_Order4(U = Z_D_i, h = h);
                    else:
                        dZ_Di_dt        : torch.Tensor      = Derivative1_Order2_NonUniform(U = Z_D_i, t_Grid = t_Grid_i);
                    
                    # Compute differences once
                    diff_Z = dZ_Di_dt - Z_V_i;
                    
                    # Compute loss from difference
                    with self._profile_region("HLaSDI/consistency_loss"):
                        consistency_Z_loss_ith_param = torch.mean(diff_Z**2) if self.loss_types['consistency'] == "MSE" else torch.mean(torch.abs(diff_Z));
                    loss_consistency_Z          += consistency_Z_loss_ith_param;
                    
                    # Next, make sure that V_Pred actually looks like the derivative of D_Pred. 
                    if(self.physics.Uniform_t_Grid  == True):
                        h               : float             = t_Grid_i[1] - t_Grid_i[0];
                        dD_Pred_i_dt    : torch.Tensor      = Derivative1_Order4(U = D_Pred_i, h = h);
                    else:
                        dD_Pred_i_dt    : torch.Tensor      = Derivative1_Order2_NonUniform(U = D_Pred_i, t_Grid = t_Grid_i);

                    # Compute difference once
                    diff_U = dD_Pred_i_dt - V_Pred_i;
                    
                    # Compute loss from difference
                    with self._profile_region("HLaSDI/consistency_loss"):
                        consistency_U_loss_ith_param = torch.mean(diff_U**2) if self.loss_types['consistency'] == "MSE" else torch.mean(torch.abs(diff_U));
                    loss_consistency_U          += consistency_U_loss_ith_param;

                    LOGGER.debug("Consistency Loss (Autoencoder_Pair) - complete for parameter combination %d" % i);
                    consistency_loss_timer      += time.perf_counter() - timer;


                # ----------------------------------------------------------------------------
                # Chain Rule Losses

                if(self.loss_weights['chain_rule'] > 0):
                    timer : float = time.perf_counter();
                    LOGGER.debug("Chain Rule Loss (Autoencoder_Pair) - start for parameter combination %d" % i);

                    # First, we compute the U portion of the chain rule loss. This stems from the 
                    # fact that 
                    #       (d/dt)U(t) \approx (d/dt)\phi_D,D(Z_D(t)) 
                    #                   = (d/dz)\phi_D,D(Z_D(t)) Z_V(t)
                    # Here, \phi_D,D is the displacement portion of the decoder. We can use torch 
                    # to compute jacobian-vector products. Note that the jvp function expects a 
                    # function as its first arguments (to define the forward pass). It passes the 
                    # inputs through func, then computes the jacobian-vector product (using 
                    # reverse mode AD) of inputs with v. It returns the result of the forward pass 
                    # and the associated jacobian-vector product. We only keep the latter.
                    with self._profile_region("HLaSDI/chain_rule_loss/jvp_decoder"):
                        d_dz_D_Pred__Z_V_i  : torch.Tensor  = torch.autograd.functional.jvp(
                                func            = lambda Z_D : encoder_decoder_device.Displacement_Autoencoder.Decode(Z_D)[0],
                                inputs          = Z_D_i,
                                v               = Z_V_i,
                                create_graph    = True)[1];
                    
                    # Compute difference once
                    diff_U = V_i - d_dz_D_Pred__Z_V_i;
                    
                    # Compute loss from difference
                    chain_rule_U_loss_ith_param = torch.mean(diff_U**2) if self.loss_types['chain_rule'] == "MSE" else torch.mean(torch.abs(diff_U));
                    loss_chain_rule_U          += chain_rule_U_loss_ith_param;
                    
                    # Next, we compute the Z portion of the chain rule loss:
                    #       (d/dt)Z(t) \approx (d/dt)\phi_E,D(D(t))
                    #                   = (d/dX)\phi_E,D(D(t)) V(t)
                    # Here, \phi_E,D is the displacement portion of the encoder.
                    with self._profile_region("HLaSDI/chain_rule_loss/jvp_encoder"):
                        d_dx_Z_D__V         : torch.Tensor  = torch.autograd.functional.jvp(
                                func            = lambda D : encoder_decoder_device.Displacement_Autoencoder.Encode(D)[0],
                                inputs          = D_i,
                                v               = V_i,
                                create_graph    = True)[1];
                                                                                
                    # Compute difference once
                    diff_Z = Z_V_i - d_dx_Z_D__V;
                    
                    # Compute loss from difference
                    chain_rule_Z_loss_ith_param = torch.mean(diff_Z**2) if self.loss_types['chain_rule'] == "MSE" else torch.mean(torch.abs(diff_Z));
                    loss_chain_rule_Z          += chain_rule_Z_loss_ith_param;
                    
                    LOGGER.debug("Chain Rule Loss (Autoencoder_Pair) - complete for parameter combination %d" % i);
                    chain_rule_loss_timer += time.perf_counter() - timer;

            # Cache timing information
            self._cache_metric("time/Forward_Pass",         forward_timer);
            self._cache_metric("time/Recon_Loss",           recon_loss_timer);
            self._cache_metric("time/Consistency_Loss",     consistency_loss_timer);
            self._cache_metric("time/Chain_Rule_Loss",      chain_rule_loss_timer);

            # Cache the total recon, consistency, and chain rule losses.
            self._cache_metric('loss/recon/D/total',        loss_recon_D.detach());
            self._cache_metric('loss/recon/V/total',        loss_recon_V.detach());
            self._cache_metric('loss/consistency/Z/total',  loss_consistency_Z.detach());
            self._cache_metric('loss/consistency/U/total',  loss_consistency_U.detach());
            self._cache_metric('loss/chain_rule/U/total',   loss_chain_rule_U.detach());
            self._cache_metric('loss/chain_rule/Z/total',   loss_chain_rule_Z.detach());


            # --------------------------------------------------------------------------------
            # Latent Dynamics losses

            timer : float = time.perf_counter();

            # Compute the latent dynamics losses.
            with self._profile_region("HLaSDI/latent_dynamics_loss"):
                LD_losses : LD_Loss_Container = self.latent_dynamics.compute_losses(
                                                            Latent_States    = Latent_States,
                                                            t_Grid           = t_Train_device,
                                                            step             = iter,
                                                            params           = self.param_space.train_space);

            # Cache metrics
            for key, value in LD_losses.metrics.items():
                self._cache_metric(key = key, value = value);

            # Compute weighted loss sum.
            loss_LD_weighted_sum  : torch.Tensor            = torch.zeros((), dtype = torch.float32, device = device);
            for key, value in LD_losses.losses.items():
                loss_LD_weighted_sum = loss_LD_weighted_sum + LD_losses.weights[key] * value;

            self._cache_metric("time/LD_Losses", time.perf_counter() - timer);


            # ---------------------------------------------------------------------------------
            # Rollout loss. Note that we need the coefficients before we can compute this.

            if(self.loss_weights['rollout'] > 0 and p_rollout > 0):
                timer : float = time.perf_counter();
                LOGGER.debug("Rollout Loss (Autoencoder_Pair) - start");

                # Keep sampling and loss weighting shared across the strong and weak trainers.
                (loss_rollout_ROM_D, loss_rollout_ROM_V,
                 loss_rollout_FOM_D, loss_rollout_FOM_V) = self._rollout_losses(
                    Latent_States=Latent_States,
                    U_Train_device=U_Train_device,
                    t_Train_device=t_Train_device,
                    t_Train_np=t_Train_np,
                    encoder_decoder_device=encoder_decoder_device,
                    p_rollout=p_rollout,
                    device=device);

                # Store total rollout loss.
                self._cache_metric('loss/rollout/ROM/D/total', loss_rollout_ROM_D.detach());
                self._cache_metric('loss/rollout/ROM/V/total', loss_rollout_ROM_V.detach());
                self._cache_metric('loss/rollout/FOM/D/total', loss_rollout_FOM_D.detach());
                self._cache_metric('loss/rollout/FOM/V/total', loss_rollout_FOM_V.detach());

                LOGGER.debug("Rollout Loss (Autoencoder_Pair) - complete");
                self._cache_metric("time/Rollout", time.perf_counter() - timer);


            # ---------------------------------------------------------------------------------
            # IC Rollout loss. This simulates forward from the FOM initial conditions.

            if(self.loss_weights['IC_rollout'] > 0 and p_IC_rollout > 0):
                timer : float = time.perf_counter();
                LOGGER.debug("IC Rollout Loss (Autoencoder_Pair) - start");

                (loss_IC_rollout_Z_D, loss_IC_rollout_Z_V,
                 loss_IC_rollout_D, loss_IC_rollout_V) = self._IC_rollout_losses(
                    U_Train_device=U_Train_device,
                    t_Train_device=t_Train_device,
                    t_Train_np=t_Train_np,
                    encoder_decoder_device=encoder_decoder_device,
                    p_IC_rollout=p_IC_rollout,
                    device=device);

                # Store total IC rollout loss.
                self._cache_metric('loss/IC_rollout/Z_D/total', loss_IC_rollout_Z_D.detach());
                self._cache_metric('loss/IC_rollout/Z_V/total', loss_IC_rollout_Z_V.detach());
                self._cache_metric('loss/IC_rollout/D/total', loss_IC_rollout_D.detach());
                self._cache_metric('loss/IC_rollout/V/total', loss_IC_rollout_V.detach());

                LOGGER.debug("IC Rollout Loss (Autoencoder_Pair) - complete");
                self._cache_metric("time/IC_Rollout", time.perf_counter() - timer);


            # --------------------------------------------------------------------------------
            # Total loss

            loss_recon          : torch.Tensor  = loss_recon_D          + loss_recon_V;
            loss_consistency    : torch.Tensor  = loss_consistency_Z    + loss_consistency_U;
            loss_chain_rule     : torch.Tensor  = loss_chain_rule_U     + loss_chain_rule_Z;
            loss_rollout        : torch.Tensor  = loss_rollout_FOM_D    + loss_rollout_FOM_V + loss_rollout_ROM_D + loss_rollout_ROM_V;
            loss_IC_rollout     : torch.Tensor  = loss_IC_rollout_D     + loss_IC_rollout_V + loss_IC_rollout_Z_D + loss_IC_rollout_Z_V;

            # Compute the final loss.
            LOGGER.debug("Computing total loss (Autoencoder_Pair)");
            loss = (self.loss_weights['recon']          * loss_recon + 
                    self.loss_weights['consistency']    * loss_consistency +
                    self.loss_weights['chain_rule']     * loss_chain_rule + 
                    self.loss_weights['rollout']        * loss_rollout +
                    self.loss_weights['IC_rollout']     * loss_IC_rollout +
                    loss_LD_weighted_sum);
            self._cache_metric ('loss/total', loss.detach());
            LOGGER.debug("Total loss (Autoencoder_Pair) computed");



            # Record coefficient scale for reporting.
            if isinstance(self.latent_dynamics, InterpolatableLatentDynamics):
                with torch.no_grad():
                    coef_tensors_report = self.latent_dynamics.parameters();
                    train_coefs_flat_report = torch.cat([c.reshape(-1) for c in coef_tensors_report]);
                    max_train_coef = float(torch.abs(train_coefs_flat_report).max().item());


            # -------------------------------------------------------------------------------------
            # Checkpoint

            # Compare checkpoints only after every enabled rollout curriculum has reached its
            # configured maximum. Losses before this point belong to an easier objective and are
            # intentionally excluded from the round's best-loss comparison.
            if checkpoint_schedule.allows_checkpoint(epochs_in_round):
                # Read the current loss before the optimizer changes the model state.
                loss_value : float = float(loss.detach().item());
                if loss_value < best_loss:
                    LOGGER.info("Got a new lowest loss (%f) on epoch %d" % (loss_value, iter + 1));
                    self._Save_Checkpoint(encoder_decoder = encoder_decoder_device,
                                          iter            = int(iter));
                    checkpoint_saved      = True;

                    self.best_epoch       = int(iter);
                    best_loss             = loss_value;
            else:
                LOGGER.debug(
                    "Skipping checkpoint before the final curriculum stage (round epoch %d/%d; "
                    "checkpointing starts at round epoch %d)"
                    % (epochs_in_round + 1, checkpoint_schedule.round_epochs, checkpoint_schedule.first_eligible_offset + 1)
                );


            # -------------------------------------------------------------------------------------
            # Backward Pass

            timer : float = time.perf_counter();
            LOGGER.debug("Backward Pass - start (iteration %d)" % (iter + 1));

            # Clear gradients from the previous epoch before computing new gradients.
            self.optimizer.zero_grad(set_to_none=True);

            # Compute gradients for the encoder-decoder and latent dynamics.
            with self._profile_region("HLaSDI/backward"):
                loss.backward();

            # Record the raw gradient norms.
            grad_sq_encoder_decoder = torch.zeros((), device = device);
            for param in encoder_decoder_device.parameters():
                if param.grad is not None:
                    grad_sq_encoder_decoder = grad_sq_encoder_decoder + torch.sum(param.grad.detach()**2);
            grad_sq_latent_dynamics = torch.zeros((), device = device);
            for param in self.latent_dynamics.parameters():
                if param.grad is not None:
                    grad_sq_latent_dynamics = grad_sq_latent_dynamics + torch.sum(param.grad.detach()**2);
            self._cache_metric("grad_norm/encoder_decoder/raw", torch.sqrt(grad_sq_encoder_decoder).detach());
            self._cache_metric("grad_norm/latent_dynamics/raw", torch.sqrt(grad_sq_latent_dynamics).detach());

            # -------------------------------------------------------------------------------------
            # Clip gradients

            # Clip gradients to prevent explosion during latent dynamics rollout.
            grad_norm : torch.Tensor = torch.nn.utils.clip_grad_norm_(
                optimizer_parameters_list,
                max_norm = self.gradient_clip,
                foreach  = True,
            );

            # Record the gradient norm before and after clipping.
            detached_grad_norm  : torch.Tensor  = grad_norm.detach();
            clip_value          : torch.Tensor  = detached_grad_norm.new_tensor(self.gradient_clip);
            self._cache_metric("grad_norm/raw", detached_grad_norm);
            self._cache_metric("grad_norm/actual", torch.minimum(detached_grad_norm, clip_value));

            # Log if gradient clipping activates (indicates potential instability)
            if grad_norm > self.gradient_clip:
                LOGGER.warning("Gradient norm %.2f exceeded threshold, clipped to %f (iter %d)" % (grad_norm, self.gradient_clip, iter + 1));

            # -------------------------------------------------------------------------------------
            # Optimizer step

            with self._profile_region("HLaSDI/optimizer_step"):
                self.optimizer.step();

            # Record step time.
            LOGGER.debug("Backward Pass - complete (iteration %d)" % (iter + 1));
            self._cache_metric("time/backwards", time.perf_counter() - timer);
            self._cache_metric("time/step", time.perf_counter() - step_timer);

            # Flush all metrics once after the optimizer update. Batch the remaining scalar
            # transfers and write losses, gradient norms, and timings in one JSONL row.
            flushed_metrics : dict[str, float]  = self._flush_metrics_cache(iter + 1);
            loss_value                          = flushed_metrics["loss/total"];


            # -------------------------------------------------------------------------------------
            # Report Results from this iteration 

            # Report the current iteration number and losses
            info_str : str = "Iter: %05d/%d, Total: %3.6f" % (iter + 1, self.max_iter, loss_value);
            if(self.loss_weights['recon'] > 0):         info_str += ", Recon D: %3.6f, Recon V: %3.6f"                                              % (flushed_metrics['loss/recon/D/total'],                   flushed_metrics['loss/recon/V/total']);
            if(self.loss_weights['consistency'] > 0):   info_str += ", Consistency Z: %3.6f, Consistency U: %3.6f"                                  % (flushed_metrics['loss/consistency/Z/total'],             flushed_metrics['loss/consistency/U/total']);
            if(self.loss_weights['chain_rule'] > 0):    info_str += ", CR U: %3.6f, CR Z: %3.6f"                                                    % (flushed_metrics['loss/chain_rule/U/total'],              flushed_metrics['loss/chain_rule/Z/total']);
            if(self.loss_weights['rollout'] > 0):       info_str += ", Roll FOM D: %3.6f, Roll FOM V: %3.6f, Roll ROM D: %3.6f, Roll ROM V: %3.6f"  % (flushed_metrics.get('loss/rollout/FOM/D/total', 0.0),    flushed_metrics.get('loss/rollout/FOM/V/total', 0.0),  flushed_metrics.get('loss/rollout/ROM/D/total', 0.0),  flushed_metrics.get('loss/rollout/ROM/V/total', 0.0));
            if(self.loss_weights['IC_rollout'] > 0):    info_str += ", IC Roll D: %3.6f, IC Roll V: %3.6f, IC Roll ZD: %3.6f, IC Roll ZV: %3.6f"    % (flushed_metrics.get('loss/IC_rollout/D/total', 0.0),    flushed_metrics.get('loss/IC_rollout/V/total', 0.0),    flushed_metrics.get('loss/IC_rollout/Z_D/total', 0.0), flushed_metrics.get('loss/IC_rollout/Z_V/total', 0.0));
            for key in LD_losses.losses.keys():
                # Some losses may use the complete path `loss/<name>` while others use
                # `loss/<name>/total`. We support both reporting conventions.
                metric_key   : str   = f"loss/{key}";
                metric_value : float = flushed_metrics.get(metric_key, flushed_metrics.get(f"{metric_key}/total", 0.0));
                info_str += ", %s: %3.6f" % (key, metric_value);
            if isinstance(self.latent_dynamics, InterpolatableLatentDynamics):
                info_str += ", max|c|: %.3f" % max_train_coef;
            LOGGER.info(info_str);
            
            LOGGER.debug("Completed training iteration %d/%d" % (iter + 1, end_iter));

            # Step the profiler.
            if profiler is not None:
                profiler.step();
        
        # The schedule guarantees at least one eligible epoch, and the first finite eligible loss
        # must beat best_loss = infinity. Do not silently save an incomparable fallback model.
        if checkpoint_saved == False:
            raise RuntimeError(
                "No checkpoint was saved despite a non-empty final-curriculum checkpoint window."
            );

        # All done!
        return;
    
