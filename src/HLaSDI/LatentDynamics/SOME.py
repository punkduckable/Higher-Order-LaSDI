# -------------------------------------------------------------------------------------------------
# Imports and Setup
# -------------------------------------------------------------------------------------------------

import  logging;
from    typing                                  import  Callable;

import  numpy;
import  torch;

from    HLaSDI.LatentDynamics.LatentDynamics    import  LatentDynamics, LD_Loss_Container;
from    HLaSDI.Schemas                          import  SOMELatentDynamicsConfig, WeakSOMELatentDynamicsConfig, SOMELatentDynamicsSettings;
from    HLaSDI.EncoderDecoder                   import  MultiLayerPerceptron;
from    HLaSDI.Utilities.FiniteDifference       import  Derivative1_Order4, Derivative1_Order2_NonUniform;
from    HLaSDI.Utilities.SecondOrderSolvers     import  RK4, RK4_affine_batched;
from    HLaSDI.Utilities.Statistics             import  tensor_statistics;


# Setup Logger.
LOGGER : logging.Logger = logging.getLogger(__name__);



# -------------------------------------------------------------------------------------------------
# SOME class
# -------------------------------------------------------------------------------------------------

class SOME(LatentDynamics):
    def __init__(   self, 
                    n_z             :   int, 
                    Uniform_t_Grid  :   bool,
                    n_p             :   int, 
                    config          :   SOMELatentDynamicsConfig | WeakSOMELatentDynamicsConfig) -> None:
        r"""
        Initializes a Second Order Mixture of Experts (SOME) latent-dynamics object. This class 
        models second-order latent dynamics in native form as

            z''(t) =    \sum_{m = 1}^{N_D} \alpha_m(t, \theta)[K_m z(t) + b_m]
                    +   \sum_{m = 1}^{N_V} \beta_m(t, \theta) C_m z'(t)

        Here, z is the latent state. For each m \in {1, 2, ... , N}, K_m \in \mathbb{R}^{n x n} 
        and C_m \in \mathbb{R}^{n x n} represent the m'th "stiffness" and "damping" coefficient 
        matrices, while b_m is an offset/constant forcing vector. \alpha and \beta are gate 
        operators for the displacement and velocity experts, respectively.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        n_z : int
            Number of latent dimensions.

        Uniform_t_Grid : bool
            Selects uniform-grid or nonuniform-grid finite differences when estimating
            accelerations from latent trajectories.

        n_p : int 
            The number of (scalar) parameters in the parameter space.

        config : SOMELatentDynamicsConfig
            The latent-dynamics configuration schema. The `some` settings specify the number of
            experts, the target number of active experts, epsilon, and the gate-network 
            architecture.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        Nothing!
        """

        assert isinstance(config, (SOMELatentDynamicsConfig, WeakSOMELatentDynamicsConfig)), "config must be a SOMELatentDynamicsConfig, got %s" % str(type(config));

        # Run the base class initializer. 
        LatentDynamics.__init__(
            self,
            n_z            = n_z, 
            n_IC           = 2, 
            n_p            = n_p,
            Uniform_t_Grid = Uniform_t_Grid,
            trainable      = config.trainable,
            stochastic     = False,
            config         = config);

        # Extract sub-class specific attributes.
        self.rk4_affine_block_size : int = config.rk4_affine_block_size;
        sub : SOMELatentDynamicsSettings       = config.some;
        self.n_experts_D        : int           = sub.n_experts_D;
        self.n_experts_V        : int           = sub.n_experts_V;
        self.n_active_D         : int           = sub.n_active_D;
        self.n_active_V         : int           = sub.n_active_V;
        self.hidden_widths      : list[int]     = sub.hidden_widths;
        self.activations        : list[str]     = [sub.activations]*len(self.hidden_widths) if isinstance(sub.activations, str) else sub.activations;
        self.coef_norm          : str           = sub.coef_norm
        self.use_biases         : bool          = sub.use_biases;
        self.eps_engaged        : float         = sub.eps_engaged;
        self.use_mask           : bool          = sub.use_mask;
        self.mask_threshold     : float | None  = sub.mask_threshold;
        self.first_mask_step    : int   | None  = sub.first_mask_step;
        self.mask_update_freq   : int   | None  = sub.mask_update_freq;

        # Initialize the gate network.
        input_dim   : int       = n_p + 1;
        widths      : list[int] = [input_dim] + self.hidden_widths + [self.n_experts_D + self.n_experts_V];
        self.w                  = MultiLayerPerceptron(widths = widths, activations = self.activations);
        with torch.no_grad():
            for param in self.w.parameters():
                param.mul_(0.01);

        # Randomly initialize the experts. These are leaf tensors because the Trainer passes them
        # directly to the optimizer through parameters().
        self.unmasked_K : torch.Tensor = (0.01*torch.rand((self.n_experts_D, self.n_z, self.n_z), dtype = torch.float32)).requires_grad_(self.trainable);
        self.unmasked_C : torch.Tensor = (0.01*torch.rand((self.n_experts_V, self.n_z, self.n_z), dtype = torch.float32)).requires_grad_(self.trainable);
        self.unmasked_b : torch.Tensor | None;
        if self.use_biases:
            self.unmasked_b = torch.zeros((self.n_experts_D, 1, self.n_z), dtype = torch.float32).requires_grad_(self.trainable);
        else:
            self.unmasked_b = None;

        # Hard coefficient masks. A value of one means active and zero means permanently removed
        # from the effective latent dynamics.
        self.K_mask : torch.Tensor = torch.ones_like(self.unmasked_K);
        self.C_mask : torch.Tensor = torch.ones_like(self.unmasked_C);
        self.b_mask : torch.Tensor | None;
        if self.use_biases:
            assert self.unmasked_b is not None;
            self.b_mask = torch.ones_like(self.unmasked_b);
        else:
            self.b_mask = None;
        for param in self.w.parameters():
            param.requires_grad_(self.trainable);

        # Setup the loss functions used by compute_losses.
        self.MSE = torch.nn.MSELoss(reduction = 'mean');
        self.MAE = torch.nn.L1Loss(reduction = 'mean');

        self.last_tail_mass_loss_D      : torch.Tensor | None       = None;
        self.last_tail_mass_loss_V      : torch.Tensor | None       = None;
        self.last_tail_mass_loss_D_list : list[torch.Tensor] | None = None;
        self.last_tail_mass_loss_V_list : list[torch.Tensor] | None = None;
        return;



    # ---------------------------------------------------------------------------------------------
    # parameters, move_parameters_to_device, and initialize_coefficients
    # ---------------------------------------------------------------------------------------------


    def parameters(self) -> list[torch.Tensor]:
        r"""
        Return SOME-owned tensors that should be passed to torch optimizers.

        These are the expert matrices, optional expert biases, and gate-network parameters. The list 
        is empty when the latent dynamics are frozen.
        """

        if self.trainable == False:
            return [];

        # Append un-masked K, C, b
        tensors : list[torch.Tensor] = [self.unmasked_K, self.unmasked_C];
        if self.unmasked_b is not None:
            tensors.append(self.unmasked_b);

        # Append gate network parameters.
        for param in self.w.parameters():
            tensors.append(param);
        return tensors;


    def move_parameters_to_device(self, device : torch.device | str) -> None:
        r"""
        Move SOME-owned parameters to a device.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        device : torch.device or str
            The destination device for the experts and gate network.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        Nothing!
        """

        # Keep K, C, and b as leaf tensors because the Trainer optimizes them directly.
        self.unmasked_K = self.unmasked_K.detach().to(device = device).requires_grad_(self.trainable);
        self.unmasked_C = self.unmasked_C.detach().to(device = device).requires_grad_(self.trainable);
        self.K_mask     = self.K_mask.to(device = device, dtype = self.unmasked_K.dtype);
        self.C_mask     = self.C_mask.to(device = device, dtype = self.unmasked_C.dtype);
        if self.unmasked_b is not None:
            self.unmasked_b = self.unmasked_b.detach().to(device = device).requires_grad_(self.trainable);
        if self.b_mask is not None:
            assert self.unmasked_b is not None;
            self.b_mask = self.b_mask.to(device = device, dtype = self.unmasked_b.dtype);

        # Now move the gate matrix.
        self.w = self.w.to(device = device);
        for param in self.w.parameters():
            param.requires_grad_(self.trainable);

        # All done :)
        return;


    def initialize_coefficients(
            self,
            Latent_States   : list[list[torch.Tensor]],
            t_Grid          : list[torch.Tensor],
            device          : torch.device,
            params          : numpy.ndarray) -> None:
        r"""
        Move the globally initialized SOME parameters to the requested device.

        SOME does not fit one coefficient dictionary per training parameter. Its experts and gate
        are initialized when the object is constructed and then trained directly. This method keeps
        the standard latent-dynamics initialization hook but only validates the incoming training
        data and moves SOME-owned tensors to `device`.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        Latent_States : list[list[torch.Tensor]], len = n_param
            The i'th list element is a two-element list. The first tensor holds the latent
            displacement trajectory Z_D with shape (n_t(i), n_z), and the second tensor holds the
            latent velocity trajectory Z_V with shape (n_t(i), n_z).

        t_Grid : list[torch.Tensor], len = n_param
            Time grid for each latent trajectory.

        device : torch.device
            The device where SOME's experts and gate network should live.
            
        params : numpy.ndarray, shape = (n_param, n_p)
            The parameters currently represented in the training set.
            
        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        None.
        """

        # Checks.
        assert params is not None, "SOME.initialize_coefficients requires params!";
        assert isinstance(params, numpy.ndarray) and len(params.shape) == 2;
        assert params.shape[1] == self.n_p;
        assert isinstance(t_Grid, list);
        assert isinstance(Latent_States, list);
        assert len(Latent_States) == len(t_Grid) == params.shape[0];

        # Move K, C, optional b, masks, and w to specified device.
        self.move_parameters_to_device(device);
        return None;


    # ---------------------------------------------------------------------------------------------
    # Compute Losses, RHS, and Simulate
    # ---------------------------------------------------------------------------------------------


    def compute_losses(
        self, 
        Latent_States : list[list[torch.Tensor]],
        t_Grid        : list[torch.Tensor],
        step_in_round : int,
        params        : numpy.ndarray | None = None,
    ) -> LD_Loss_Container:
        r"""
        Compute latent-dynamics, coefficient, and gate-diversity losses for training parameters.

        For each parameter row, this method evaluates the global SOME mixture-of-experts model

            z''(t) =  \sum_{m = 1}^{N_D} \alpha_m(t, \theta) [K_m z(t) + b_m]
                    + \sum_{m = 1}^{N_V} \beta_m(t, \theta) C_m z'(t).

        The coefficient loss penalizes the global expert matrices and optional biases. Separate
        displacement and velocity diversity losses penalize squared coefficients of variation in
        the two dense expert loads. Separate tail losses penalize softmax mass outside the top
        `n_active_D` displacement experts and `n_active_V` velocity experts.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        Latent_States : list[list[torch.Tensor]], len = n_param
            The i'th list element is a two-element list whose entries are latent displacement and
            velocity tensors with shape (n_t(i), n_z).

        t_Grid : list[torch.Tensor], len = n_param
            The i'th element is a 1D tensor of shape (n_t(i)) holding the time grid for the i'th
            parameter combination.

        step_in_round : int
            Number of optimizer updates completed in the current training round. With masking 
            enabled, prune at first_mask_step, then every mask_update_freq updates, before the 
            next optimizer update. The schedule restarts each round; existing coefficient masks 
            are retained.

        params : numpy.ndarray, shape = (n_param, n_p)
            Parameter rows used as inputs to the gate network.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        losses : LD_Loss_Container
            A LD_Loss_Container object housing the losses and their weights. It houses the 
            following losses:

            - `LD`: finite-difference residual losses.
            - `coef`: scalar global expert-size penalty.
            - `diversity/D`: squared-CV displacement expert-load penalty.
            - `diversity/V`: squared-CV velocity expert-load penalty.
            - `tail/D`: displacement soft tail-mass penalty.
            - `tail/V`: velocity soft tail-mass penalty.

        """
    
        # Checks.
        assert params is not None, "SOME.compute_losses requires params for the gate network";
        assert isinstance(params, numpy.ndarray) and len(params.shape) == 2;
        assert params.shape[1] == self.n_p;
        assert isinstance(t_Grid, list);
        assert isinstance(Latent_States, list);
        assert len(Latent_States) == len(t_Grid) == params.shape[0];
        assert len(t_Grid) > 0;

        # Map params to a tensor
        w_param         : torch.Tensor  = next(self.w.parameters());
        gate_device                     = w_param.device
        gate_dtype                      = w_param.dtype;
        params_tensor   : torch.Tensor  = torch.tensor(params, dtype = gate_dtype, device = gate_device);

        # Setup
        loss_LD_list        : list[torch.Tensor]        = [];
        summed_weights_D    : torch.Tensor              = torch.zeros((self.n_experts_D), dtype = self.unmasked_K.dtype, device = self.unmasked_K.device);
        summed_weights_V    : torch.Tensor              = torch.zeros((self.n_experts_V), dtype = self.unmasked_K.dtype, device = self.unmasked_K.device);
        times_engaged_D     : torch.Tensor              = torch.zeros((self.n_experts_D), dtype = torch.int64, device = self.unmasked_K.device);
        times_engaged_V     : torch.Tensor              = torch.zeros((self.n_experts_V), dtype = torch.int64, device = self.unmasked_K.device);
        n_engaged_D_list    : list[torch.Tensor]        = [];
        n_engaged_V_list    : list[torch.Tensor]        = [];
        loss_tail_D_list    : list[torch.Tensor]        = [];
        loss_tail_V_list    : list[torch.Tensor]        = [];
        weights_D_list      : list[torch.Tensor]        = [];
        weights_V_list      : list[torch.Tensor]        = [];
        tail_mass_D_list    : list[torch.Tensor]        = [];
        tail_mass_V_list    : list[torch.Tensor]        = [];
        metrics             : dict[str, torch.Tensor]   = {};

        # Periodically update the hard coefficient masks. Masked entries are multiplied out in all
        # RHS, simulation, and coefficient-loss evaluations.
        if self.use_mask:
            assert self.first_mask_step is not None;
            assert self.mask_update_freq is not None;
            if step_in_round >= self.first_mask_step and (step_in_round - self.first_mask_step) % self.mask_update_freq == 0:
                self._update_mask();

            # Record metrics
            metrics["n_active/K"] = self.K_mask.sum().to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype).detach();
            metrics["n_active/C"] = self.C_mask.sum().to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype).detach();
            if self.use_biases:
                metrics["n_active/b"] = self.b_mask.sum().to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype).detach();

        n_param     : int           = len(t_Grid);
        for i in range(n_param):
            # Fetch this parameter's latent trajectory and time grid.
            ith_params      : torch.Tensor  = params_tensor[i, :]
            ith_t_Grid      : torch.Tensor  = t_Grid[i];
            ith_Z           : torch.Tensor  = Latent_States[i][0]; # [n_t_i, n_z]
            ith_dZ_dt       : torch.Tensor  = Latent_States[i][1]; # [n_t_i, n_z]
            n_t_i           : int           = len(ith_t_Grid);
            
            assert isinstance(ith_Z,        torch.Tensor);
            assert isinstance(ith_dZ_dt,    torch.Tensor);  
            assert len(ith_Z.shape)         == 2 and ith_Z.shape[1]         == self.n_z;
            assert len(ith_dZ_dt.shape)     == 2 and ith_dZ_dt.shape[1]     == self.n_z;
            assert len(ith_t_Grid.shape)    == 1 and ith_t_Grid.shape[0]    == n_t_i;
            assert ith_Z.shape[0]           == n_t_i;
            assert ith_dZ_dt.shape[0]       == n_t_i;

            # Compute d2Z/dt2. Uniform grids use the higher-order stencil; nonuniform grids use the
            # nonuniform finite-difference helper.
            if(self.Uniform_t_Grid  == True):
                h : float = (ith_t_Grid[1] - ith_t_Grid[0]).item();
                ith_d2Z_dt2 : torch.Tensor = Derivative1_Order4(U = ith_dZ_dt, h = h);
            else:
                ith_d2Z_dt2 = Derivative1_Order2_NonUniform(U = ith_dZ_dt, t_Grid = ith_t_Grid);

            # Evaluate expert weights.
            ith_RHS, ith_weights_D, ith_weights_V = self._evaluate_rhs(Z = ith_Z, dZ_dt = ith_dZ_dt, t_Grid = ith_t_Grid, params = ith_params, t0 = ith_t_Grid[0], t_span = ith_t_Grid[-1] - ith_t_Grid[0]);
            weights_D_list.append(ith_weights_D.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype));
            weights_V_list.append(ith_weights_V.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype));

            # Record which experts are engaged during each step for this parameter.
            ith_engaged_D : torch.Tensor = (ith_weights_D > self.eps_engaged).to(dtype = torch.bool, device = self.unmasked_K.device)
            ith_engaged_V : torch.Tensor = (ith_weights_V > self.eps_engaged).to(dtype = torch.bool, device = self.unmasked_K.device)
            times_engaged_D += torch.sum(ith_engaged_D, dim = 0);
            times_engaged_V += torch.sum(ith_engaged_V, dim = 0);
            n_engaged_D_list.append(torch.sum(ith_engaged_D, dim = 1).to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype));
            n_engaged_V_list.append(torch.sum(ith_engaged_V, dim = 1).to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype));

            # Compute the LD loss for the i'th combination of parameters.
            ith_loss_LD = self.MSE(ith_d2Z_dt2, ith_RHS);
            loss_LD_list.append(ith_loss_LD);

            # Accumulate expert loads across all parameter values and times. This is a 
            # deterministic analogue of MoE importance/load diversity: it encourages all
            # experts to be useful somewhere without forcing all experts to be active at 
            # every step.
            summed_weights_D = summed_weights_D + torch.sum(ith_weights_D.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype), dim = 0);
            summed_weights_V = summed_weights_V + torch.sum(ith_weights_V.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype), dim = 0);

            # Tail-mass penalty: compute how much softmax mass lies outside the top-n_active_D 
            # displacement logits and top-n_active_V velocity logits. If this is small, most of 
            # the probability mass is in the top n_active_D/n_active_V experts, as intended.
            if self.n_active_D >= self.n_experts_D:
                ith_tail_mass_D : torch.Tensor = torch.zeros((n_t_i), dtype = ith_weights_D.dtype, device = ith_weights_D.device);
            else:
                ith_topk_idx_D        : torch.Tensor = torch.topk(ith_weights_D, self.n_active_D, dim = 1, sorted = False).indices;
                ith_topk_dense_mass_D : torch.Tensor = torch.sum(ith_weights_D.gather(1, ith_topk_idx_D), dim = 1);
                ith_tail_mass_D       : torch.Tensor = 1.0 - ith_topk_dense_mass_D;

            if self.n_active_V >= self.n_experts_V:
                ith_tail_mass_V : torch.Tensor = torch.zeros((n_t_i), dtype = ith_weights_V.dtype, device = ith_weights_V.device);
            else:
                ith_topk_idx_V        : torch.Tensor = torch.topk(ith_weights_V, self.n_active_V, dim = 1, sorted = False).indices;
                ith_topk_dense_mass_V : torch.Tensor = torch.sum(ith_weights_V.gather(1, ith_topk_idx_V), dim = 1);
                ith_tail_mass_V       : torch.Tensor = 1.0 - ith_topk_dense_mass_V;
            tail_mass_D_list.append(ith_tail_mass_D.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype));
            tail_mass_V_list.append(ith_tail_mass_V.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype));
            ith_tail_loss_D : torch.Tensor = torch.mean(torch.pow(ith_tail_mass_D.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype), 2))
            ith_tail_loss_V : torch.Tensor = torch.mean(torch.pow(ith_tail_mass_V.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype), 2))
            loss_tail_D_list.append(ith_tail_loss_D);
            loss_tail_V_list.append(ith_tail_loss_V);


        # Evaluate loss statistics (computed across times and parameters).
        weights_D         : torch.Tensor = torch.cat(weights_D_list, dim = 0);
        weights_V         : torch.Tensor = torch.cat(weights_V_list, dim = 0);
        tail_masses_D     : torch.Tensor = torch.cat(tail_mass_D_list, dim = 0);
        tail_masses_V     : torch.Tensor = torch.cat(tail_mass_V_list, dim = 0);
        n_engaged_D       : torch.Tensor = torch.cat(n_engaged_D_list, dim = 0);
        n_engaged_V       : torch.Tensor = torch.cat(n_engaged_V_list, dim = 0);
        metrics.update(tensor_statistics(prefix = "expert/weights/D",       values = weights_D));
        metrics.update(tensor_statistics(prefix = "expert/weights/V",       values = weights_V));
        metrics.update(tensor_statistics(prefix = "mass/tail/D",            values = tail_masses_D));
        metrics.update(tensor_statistics(prefix = "mass/tail/V",            values = tail_masses_V));
        metrics.update(tensor_statistics(prefix = "expert/num_engaged/D",   values = n_engaged_D));
        metrics.update(tensor_statistics(prefix = "expert/num_engaged/V",   values = n_engaged_V));
        metrics.update(tensor_statistics(prefix = "expert/times_engaged/D", values = times_engaged_D));
        metrics.update(tensor_statistics(prefix = "expert/times_engaged/V", values = times_engaged_V));
        metrics["expert/num_ever_engaged/D"] = torch.sum(times_engaged_D > 0).to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype).detach();
        metrics["expert/num_ever_engaged/V"] = torch.sum(times_engaged_V > 0).to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype).detach();

        # Coefficient loss is the sum of the selected norms of the matrix portions of each expert,
        # plus the selected norm of each enabled bias. This is a scalar global loss, so the
        # Trainer will not multiply it by n_param.
        K_coef  : torch.Tensor          = self.K;
        C_coef  : torch.Tensor          = self.C;
        b_coef  : torch.Tensor | None   = self.b;
        ord     : int                   = 1 if self.coef_norm == 'l1' else 2;
        K_norms             : torch.Tensor          = torch.linalg.vector_norm(K_coef.reshape(self.n_experts_D, -1), ord = ord, dim = 1).sum();
        C_norms             : torch.Tensor          = torch.linalg.vector_norm(C_coef.reshape(self.n_experts_V, -1), ord = ord, dim = 1).sum();
        if b_coef is None:
            b_norms         : torch.Tensor          = torch.zeros((), dtype = K_coef.dtype, device = K_coef.device);
        else:
            b_norms         : torch.Tensor          = torch.linalg.vector_norm(b_coef.reshape(self.n_experts_D, -1), ord = ord, dim = 1).sum();
        loss_coef           : torch.Tensor          = K_norms + C_norms + b_norms;

        # diversity loss is the squared coefficient of variation of expert loads. Use 
        # the population standard deviation so n_experts_D = 1, n_experts_V = 1 produces zero 
        # instead of NaN.
        metrics.update(tensor_statistics(prefix = "expert/summed_weight/D", values = summed_weights_D));
        metrics.update(tensor_statistics(prefix = "expert/summed_weight/V", values = summed_weights_V));
        eps                 : float                 = torch.finfo(summed_weights_D.dtype).eps;
        mean_D_load         : torch.Tensor          = torch.mean(summed_weights_D);
        mean_V_load         : torch.Tensor          = torch.mean(summed_weights_V);
        std_D_load          : torch.Tensor          = torch.std(summed_weights_D, unbiased = False);
        std_V_load          : torch.Tensor          = torch.std(summed_weights_V, unbiased = False);
        loss_diversity_D    : torch.Tensor          = torch.pow(std_D_load/(mean_D_load + eps), 2);
        loss_diversity_V    : torch.Tensor          = torch.pow(std_V_load/(mean_V_load + eps), 2);

        # Preserve per-parameter tail diagnostics separately for the displacement and velocity
        # gates. The corresponding objective terms also remain separate below.
        mean_tail_D : torch.Tensor = torch.mean(torch.stack(loss_tail_D_list));
        mean_tail_V : torch.Tensor = torch.mean(torch.stack(loss_tail_V_list));
        self.last_tail_mass_loss_D      = mean_tail_D.detach();
        self.last_tail_mass_loss_V      = mean_tail_V.detach();
        self.last_tail_mass_loss_D_list = [loss.detach() for loss in loss_tail_D_list];
        self.last_tail_mass_loss_V_list = [loss.detach() for loss in loss_tail_V_list];

        loss_LD        : torch.Tensor = torch.sum(torch.stack(loss_LD_list));
        loss_tail_D    : torch.Tensor = torch.sum(torch.stack(loss_tail_D_list));
        loss_tail_V    : torch.Tensor = torch.sum(torch.stack(loss_tail_V_list));
        metrics["loss/LD/total"]        = loss_LD.detach();
        metrics["loss/coef/total"]      = loss_coef.detach();
        metrics["loss/coef/K"]          = K_norms.detach();
        metrics["loss/coef/C"]          = C_norms.detach();
        metrics["loss/coef/b"]          = b_norms.detach();
        metrics["loss/diversity/D"]     = loss_diversity_D.detach();
        metrics["loss/diversity/V"]     = loss_diversity_V.detach();
        metrics["loss/tail/D"]          = loss_tail_D.detach();
        metrics["loss/tail/V"]          = loss_tail_V.detach();

        losses_dict = {'LD'             : loss_LD, 
                       'coef'           : loss_coef, 
                       'diversity/D'    : loss_diversity_D, 'diversity/V'   : loss_diversity_V, 
                       'tail/D'         : loss_tail_D,      'tail/V'        : loss_tail_V};

        return LD_Loss_Container(losses = losses_dict, weights = self.loss_weights, params = params, metrics = metrics);


    def RHS(    self,
                Z       : list[list[torch.Tensor | numpy.ndarray]],
                t_Grid  : list[numpy.ndarray | torch.Tensor],
                params  : numpy.ndarray,
                sample  : bool = False) -> list[torch.Tensor | numpy.ndarray]:
        r"""
        Evaluate the SOME mixture-of-second-order-experts right-hand side.

        For each parameter value, \theta, we evaluate

            z''(t) =  \sum_{m = 1}^{N_D} \alpha_m(t, \theta) [K_m z(t) + b_m]
                    + \sum_{m = 1}^{N_V} \beta_m(t, \theta) C_m z'(t).
        
        at each latent displacement/velocity pair in `Z[i]`. SOME is deterministic and owns one
        global expert set, so `sample` is accepted only for interface compatibility and ignored.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        Z : list[list[torch.Tensor | numpy.ndarray]], len = n_param
            The i'th element is a two-element list. `Z[i][0]` stores latent displacements and
            `Z[i][1]` stores latent velocities. Both entries must have shape (n_t(i), n_z).

        t_Grid : list[numpy.ndarray | torch.Tensor], len = n_param
            The i'th entry is a one-dimensional time grid with length n_t(i). SOME is
            non-autonomous through its gate, so these times are used when computing expert weights.

        params : numpy.ndarray, shape = (n_param, n_p)
            Parameter rows corresponding to the latent states stored in Z.

        sample : bool
            Ignored. Present only to match the LatentDynamics interface.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        RH_Sides : list[numpy.ndarray | torch.Tensor], len = n_param
            The i'th entry has the same backend and leading dimensions as `Z[i][0]` and last
            dimension n_z. It stores the SOME RHS evaluated at the supplied states/times.
        """

        # Checks.
        assert isinstance(params, numpy.ndarray), "params must be a 2d numpy.ndarray, not %s" % str(type(params));
        assert len(params.shape) == 2, "params must be a 2d numpy.ndarray of shape (n_param, n_p). Got shape %s" % str(params.shape);
        assert params.shape[1] == self.n_p;
        n_param : int = params.shape[0];
        assert isinstance(Z, list) and len(Z) == n_param;
        assert isinstance(t_Grid, list) and len(t_Grid) == n_param;

        # Compute right-hand sides.
        RH_Sides : list[numpy.ndarray | torch.Tensor] = [];
        LOGGER.debug("Computing SOME RHS with %d parameter combinations" % n_param);
        for i in range(n_param):
            ith_Z       : numpy.ndarray | torch.Tensor  = Z[i][0];
            ith_dZ_dt   : numpy.ndarray | torch.Tensor  = Z[i][1];
            ith_t_Grid  : numpy.ndarray | torch.Tensor  = t_Grid[i];

            assert isinstance(ith_Z,        (numpy.ndarray, torch.Tensor));
            assert isinstance(ith_dZ_dt,    (numpy.ndarray, torch.Tensor));

            assert len(ith_Z.shape)         == 2;
            assert len(ith_dZ_dt.shape)     == 2;

            assert ith_Z.shape[-1] == self.n_z;
            assert ith_dZ_dt.shape[-1] == self.n_z;

            assert len(ith_t_Grid.shape) == 1;
            assert ith_Z.shape[0] == ith_t_Grid.shape[0];
            assert ith_dZ_dt.shape[0] == ith_t_Grid.shape[0];

            ith_RHS, _, _ = self._evaluate_rhs(
                                Z       = ith_Z,
                                dZ_dt   = ith_dZ_dt,
                                t_Grid  = ith_t_Grid,
                                params  = params[i, :],
                                t0      = ith_t_Grid[0],
                                t_span  = ith_t_Grid[-1] - ith_t_Grid[0]);
            RH_Sides.append(ith_RHS);
        
        # All done!
        return RH_Sides;



    def simulate(   self,
                    IC          : list[list[numpy.ndarray   | torch.Tensor]],
                    t_Grid      : list[numpy.ndarray        | torch.Tensor],
                    params      : numpy.ndarray,
                    time_domain : list[numpy.ndarray    | torch.Tensor],
                    sample      : bool = False) -> list[list[numpy.ndarray | torch.Tensor]]:
        r"""
        Time-integrate the deterministic SOME latent dynamics.

        The gate is evaluated at the RK stage time and parameter value, so the integrated system is
        generally non-autonomous even though each expert is affine in z. The model is
        deterministic, so `sample` is accepted for interface compatibility but ignored.
        CUDA tensor initial states use one padded affine solve for all input windows;
        CPU/NumPy initial states use the readable scalar RK4 implementation.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        IC : list[list[numpy.ndarray]] or list[list[torch.Tensor]], len = n_param
            i'th element is a two-element list `[D0, V0]`. Both `D0` and `V0` must be
            one-dimensional arrays/tensors of shape (n_z), holding the initial displacement and
            velocity for the i'th parameter value. CUDA states must share device and dtype.

        t_Grid : list[numpy.ndarray] or list[torch.Tensor], len = n_param
            i'th entry is a one-dimensional time grid of shape (n_t(i)). CUDA
            grids must have the same dtype as the initial states.

        params: numpy.ndarray, shape = (n_param, n_p)
            The i'th row holds the parameters for the i'th trajectory. Rows may
            repeat when several rollout windows belong to one training parameter.

        time_domain : list[numpy.ndarray | torch.Tensor], len = n_param
            Full/reference time grids used to normalize the gate time input. This may differ from
            `t_Grid` during cropped frame rollouts; using the full domain keeps gate inputs
            consistent with training-time RHS evaluations.

        sample : bool 
            Ignored. Present only to match the LatentDynamics interface.

        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        Z : list[list[numpy.ndarray]] or list[list[torch.Tensor]], len = n_param
            i'th element is `[D, V]`. Both `D` and `V` have shape (n_t(i), n_z).
        """

        # -----------------------------------------------------------------------------------------
        # Checks shared by the CUDA and scalar CPU paths.

        assert isinstance(params, numpy.ndarray);
        assert len(params.shape) == 2;
        assert params.shape[1] == self.n_p;
        n_param : int = params.shape[0];
        assert isinstance(t_Grid, list) and isinstance(IC, list);
        assert len(IC) == n_param and len(t_Grid) == n_param;
        assert isinstance(time_domain, list) and len(time_domain) == n_param;
        for i in range(n_param):
            # Fetch the i'th IC, time domain, and time grid.
            ith_IC          = IC[i]
            ith_time_domain = time_domain[i]
            ith_t_Grid      = t_Grid[i];

            # Check ith IC
            assert isinstance(ith_IC, list) and len(ith_IC) == 2;
            D0, V0 = ith_IC;
            assert isinstance(D0, (numpy.ndarray, torch.Tensor));
            assert type(V0) is type(D0);
            assert D0.shape == (self.n_z,) and V0.shape == (self.n_z,);

            # Check i'th time domain/grid
            assert isinstance(ith_time_domain, (numpy.ndarray, torch.Tensor));
            assert isinstance(ith_t_Grid, (numpy.ndarray, torch.Tensor));
            assert len(ith_t_Grid.shape) == 1;
            assert len(ith_time_domain.shape) == 1;
            if ith_t_Grid.shape[0] < 1 or ith_time_domain.shape[0] < 2:
                raise ValueError("rollout grid must be nonempty and reference time domain must have at least two values");
        
        # Make sure all elements of IC use the same device type.
        first_is_cuda : bool = (n_param > 0 and isinstance(IC[0][0], torch.Tensor)
                                and IC[0][0].device.type == "cuda");
        if any((isinstance(ith_IC[0], torch.Tensor) and ith_IC[0].device.type == "cuda")
               != first_is_cuda for ith_IC in IC):
            raise ValueError("CUDA initial states cannot be mixed with CPU or NumPy initial states");


        # -----------------------------------------------------------------------------------------
        # CUDA path: pad the windows, precompute affine stages, and solve as one batch.

        if first_is_cuda:
            state_device        : torch.device          = IC[0][0].device;
            state_dtype         : torch.dtype           = IC[0][0].dtype;
            D0                  : list[torch.Tensor]    = [];
            V0                  : list[torch.Tensor]    = [];
            Tensor_t_Grid       : list[torch.Tensor]    = [];
            Tensor_time_domain  : list[torch.Tensor]    = [];
            lengths             : list[int]             = [];

            # Check CUDA-specific dtype/device constraints and collect the window inputs.
            for i in range(n_param):
                # Decompose i'th IC, make sure both are cuda tensors.
                D0_i, V0_i = IC[i];
                if (    not isinstance(D0_i, torch.Tensor)  or not isinstance(V0_i, torch.Tensor)
                        or D0_i.device != state_device      or  V0_i.device != state_device
                        or D0_i.dtype != state_dtype        or  V0_i.dtype != state_dtype):
                    raise ValueError("all CUDA initial states must share dtype and device");

                # Fetch the t_Grid, time_domain for this parameter, map them to tensors.
                Tensor_t_Grid_i      : torch.Tensor = torch.as_tensor(t_Grid[i], device=state_device);
                Tensor_time_domain_i : torch.Tensor = torch.as_tensor(time_domain[i], device=state_device);
                if Tensor_t_Grid_i.dtype != state_dtype or Tensor_time_domain_i.dtype != state_dtype:
                    raise ValueError("CUDA time grids must have the latent-state dtype");

                # Record the validated initial states, grids, and window length.
                D0.append(D0_i);
                V0.append(V0_i);
                Tensor_t_Grid.append(Tensor_t_Grid_i);
                Tensor_time_domain.append(Tensor_time_domain_i);
                lengths.append(Tensor_t_Grid_i.shape[0]);

            # Determine the time window with the most time steps.
            max_length  : int = max(lengths);

            # Pad the t_Grids with time first, matching the affine solver layout.
            padded_t_Grid : torch.Tensor = torch.stack([
                torch.cat((grid, grid[-1].expand(max_length - length)))
                for grid, length in zip(Tensor_t_Grid, lengths)
            ], dim=1);  # [T_max, B]; padding repeats each final valid time.

            # Batch up t_Grid lengths, parameters, initial times, time spans, and ICs.
            lengths_tensor  : torch.Tensor  = torch.tensor(lengths, dtype = torch.long, device = state_device); # [B]
            params_tensor   : torch.Tensor  = torch.as_tensor(params, dtype = state_dtype, device = state_device); # [B, n_p]
            reference_t0    : torch.Tensor  = torch.stack([domain[0] for domain in Tensor_time_domain]); # [B]
            reference_tf    : torch.Tensor  = torch.stack([domain[-1] for domain in Tensor_time_domain]); # [B]
            reference_span  : torch.Tensor  = reference_tf - reference_t0; # [B]
            if not bool(torch.all(reference_span > 0.0).item()):
                raise ValueError("reference time domain must have a positive span");
            D0_batch        : torch.Tensor  = torch.stack(D0); # [B, n_z]
            V0_batch        : torch.Tensor  = torch.stack(V0); # [B, n_z]

            # Fetch the effective K, C, and b matrices the RK4 solver will use.
            K, C, b = self._precompute_affine_stage_coefficients(
                t_grid              = padded_t_Grid,
                lengths             = lengths_tensor,
                params              = params_tensor,
                reference_t0        = reference_t0,
                reference_t_span    = reference_span,
                state_dtype         = state_dtype);

            # Execute the batched RK4 solve.
            D, V = RK4_affine_batched(
                y0      = D0_batch,
                Dy0     = V0_batch,
                t_grid  = padded_t_Grid,
                lengths = lengths_tensor,
                K       = K,
                C       = C,
                b       = b,
                block_size = self.rk4_affine_block_size);

            # Exclude padded frames without detaching valid trajectories.
            return [[D[:length, i], V[:length, i]] for i, length in enumerate(lengths)];

        # -----------------------------------------------------------------------------------------
        # CPU path: independent scalar RK4 solves remain the readable reference.

        # Loop through parameter combinations.
        Z : list[list[numpy.ndarray | torch.Tensor]] = [];
        LOGGER.debug("Simulating SOME with %d parameter combinations" % n_param);
        for i in range(n_param):
            ith_IC     : list[numpy.ndarray | torch.Tensor]  = IC[i];
            ith_t_Grid : numpy.ndarray | torch.Tensor        = t_Grid[i];
            ith_params : numpy.ndarray                       = params[i, :];
            ith_time_domain : numpy.ndarray | torch.Tensor   = time_domain[i];

            # Map ith_t_Grid, ith_time_domain to numpy arrays if they are tensor.s
            if(isinstance(ith_t_Grid, torch.Tensor)):
                ith_t_Grid = ith_t_Grid.detach().cpu().numpy();
            if(isinstance(ith_time_domain, torch.Tensor)):
                ith_time_domain = ith_time_domain.detach().cpu().numpy();

            # Fetch initial time, range for i'th parameter value.
            t0          : float = ith_time_domain[0];
            t_span      : float = ith_time_domain[-1] - ith_time_domain[0];
            if not bool(t_span > 0.0):
                raise ValueError("reference time domain must have a positive span");
            ith_Z0      : numpy.ndarray | torch.Tensor = ith_IC[0];
            ith_dZ_dt0  : numpy.ndarray | torch.Tensor = ith_IC[1];
            # Define the right-hand side in either NumPy or PyTorch. The solver backend follows the
            # initial-condition backend; this preserves differentiability for tensor rollouts.
            # The gate depends only on time and parameters, so precompute all stage-time effective
            # coefficients for tensor rollouts before entering the RK4 loop.
            if isinstance(ith_Z0, numpy.ndarray):
                def f(t : float, z : numpy.ndarray, dz_dt : numpy.ndarray) -> numpy.ndarray:
                    t_eval  : numpy.ndarray = numpy.asarray([t], dtype = ith_t_Grid.dtype);
                    RHS, _, _ = self._evaluate_rhs(Z = z.reshape(1, -1), dZ_dt = dz_dt.reshape(1, -1), t_Grid = t_eval, params = ith_params, t0 = t0, t_span = t_span);
                    return RHS.reshape(-1);
            else:
                f = self._make_time_only_torch_rhs(
                    t_Grid = ith_t_Grid,
                    params = ith_params,
                    t0     = t0,
                    t_span = t_span,
                    device = ith_Z0.device,
                    dtype  = ith_Z0.dtype);

            # Solve the ODE for this single latent initial state.
            ith_Z, ith_dZ_dt = RK4(f = f, y0 = ith_Z0, Dy0 = ith_dZ_dt0, t_Grid = ith_t_Grid);

            # Add this parameter's trajectory to the output list.
            Z.append([ith_Z, ith_dZ_dt]);

        # All done!
        return Z;


    def _precompute_affine_stage_coefficients(
            self,
            t_grid           : torch.Tensor,
            lengths          : torch.Tensor,
            params           : torch.Tensor,
            reference_t0     : torch.Tensor,
            reference_t_span : torch.Tensor,
            *,
            state_dtype      : torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Precompute the affine RHS coefficients at every batched RK4 stage time.

        The time/parameter-only gate is evaluated for all intervals in one call.
        For each interval, stage axis 1 stores coefficients at its start,
        midpoint, and end. The two midpoint RK4 evaluations share coefficients
        but use different intermediate latent states.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        t_grid : torch.Tensor, shape = (T, B)
            Padded, per-window time grids. Valid times increase strictly. If window i has
            L_i = lengths[i] valid times, then t_grid[L_i:, i] repeats its final valid time,
            t_grid[L_i - 1, i].

        lengths : torch.Tensor, shape = (B,)
            Integer number of valid time points in each window; lengths[i] is L_i.

        params : torch.Tensor, shape = (B, n_p)
            Parameter row for each rollout window; params[i, :] belongs to window i.

        reference_t0 : torch.Tensor, shape = (B,)
            Start of each *full* trajectory's time domain, not the window start.

        reference_t_span : torch.Tensor, shape = (B,)
            Positive span of each full trajectory's time domain. Gate times
            are normalized as ``(stage_time - reference_t0) / reference_t_span``.

        state_dtype : torch.dtype
            Floating dtype of the latent states that will be integrated.
            Effective coefficients are cast to this dtype.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        K, C : torch.Tensor, shape = (T - 1, 3, B, n_z, n_z)
            Effective displacement and velocity matrices for each interval. K[j, s, i, :, :]
            belongs to interval j, stage s, and window i; s = 0, 1, or 2 selects the
            start, midpoint, or end time. C has the same indexing convention.

        b : torch.Tensor, shape = (T - 1, 3, B, n_z)
            Effective affine bias at the same stage times. b[j, s, i, :] belongs to interval j,
            stage s, and window i. The tensor is zero when expert biases are disabled.

        For a padded interval j >= lengths[i] - 1, the masked step size is zero and all
        three stage times equal t_grid[lengths[i] - 1, i]. Its K/C/b entries are therefore
        the ordinary effective coefficients at that final valid time, not zeros. They are
        still computed, but a finite RHS cannot change the state when RK4 uses h = 0.
        If T = 1, there are no intervals and the returned tensors have a zero-length
        interval dimension.

        Outputs retain autograd connections to gate and expert parameters. Recompute them
        on every training forward pass; do not detach or cache them across optimizer
        updates. Value checks that synchronize a GPU remain the caller's responsibility.
        """

        # Checks
        if t_grid.ndim != 2 or t_grid.shape[0] < 1:
            raise ValueError("t_grid must have shape [T, B] with T >= 1");
        batch_size : int = t_grid.shape[1];
        n_times    : int = t_grid.shape[0];
        if lengths.shape != (batch_size,) or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("lengths must have shape [B] and an integer dtype");
        if params.shape != (batch_size, self.n_p):
            raise ValueError("params must have shape [B, n_p]");
        if reference_t0.shape != (batch_size,) or reference_t_span.shape != (batch_size,):
            raise ValueError("reference_t0 and reference_t_span must have shape [B]");
        if not t_grid.is_floating_point() or not params.is_floating_point():
            raise ValueError("time grid and parameters must be floating tensors");
        if any(t.device != t_grid.device for t in (lengths, params, reference_t0, reference_t_span)):
            raise ValueError("all rollout inputs must share a device");
        if reference_t0.dtype != t_grid.dtype or reference_t_span.dtype != t_grid.dtype:
            raise ValueError("reference times must have the time grid dtype");
        gate_param : torch.Tensor = next(self.w.parameters());
        if gate_param.device != t_grid.device or self.unmasked_K.device != t_grid.device or self.unmasked_C.device != t_grid.device:
            raise ValueError("SOME gate and experts must be on the rollout device");
        if self.unmasked_b is not None and self.unmasked_b.device != t_grid.device:
            raise ValueError("SOME biases must be on the rollout device");

        # Return if there are no steps.
        n_steps : int = n_times - 1;
        if n_steps == 0:
            empty_matrices : torch.Tensor = t_grid.new_empty((0, 3, batch_size, self.n_z, self.n_z), dtype=state_dtype);
            empty_biases   : torch.Tensor = t_grid.new_empty((0, 3, batch_size, self.n_z), dtype=state_dtype);
            return empty_matrices, empty_matrices.clone(), empty_biases;

        # Construct stage times using the same t_n + h/2 and t_n + h arithmetic
        # as scalar RK4, including on nonuniform grids. The mask sets h to zero
        # on padded intervals without a GPU-to-CPU synchronization.
        t_start : torch.Tensor = t_grid[:-1, :];                                        # [T-1, B]
        active  : torch.Tensor = (torch.arange(n_steps, device=t_grid.device)[:, None]
                                  < (lengths[None, :] - 1));                            # [T-1, B]
        h       : torch.Tensor = torch.where(active, t_grid[1:, :] - t_start, 0);       # [T-1, B]
        stage_times : torch.Tensor = torch.stack(
            (t_start, t_start + h / 2, t_start + h), dim=1);                            # [T-1, 3, B]

        # Build gate inputs: Compute scaled times and fetch parameter values
        tau : torch.Tensor = ((stage_times - reference_t0[None, None, :])
                              / reference_t_span[None, None, :]);                       # [T-1, 3, B]
        param_grid : torch.Tensor = params[None, None, :, :].expand(
            n_steps, 3, batch_size, self.n_p);                                          # [T-1, 3, B, n_p]
        gate_inputs : torch.Tensor = torch.cat(
            (tau.unsqueeze(-1), param_grid), dim=-1)                                    # [T-1, 3, B, n_p+1]
        gate_inputs = gate_inputs.reshape(-1, self.n_p + 1).to(dtype=gate_param.dtype)  # [(T-1)*3*B, n_p+1]

        # Evaluate gate and fetch velocity/displacement weights.
        logits     : torch.Tensor = self.w(gate_inputs)                                 # [(T-1)*3*B, n_experts_D+n_experts_V]
        weights_D : torch.Tensor = torch.softmax(logits[:, :self.n_experts_D], dim=1)   # [(T-1)*3*B, n_experts_D]
        weights_V : torch.Tensor = torch.softmax(logits[:, self.n_experts_D:], dim=1)   # [(T-1)*3*B, n_experts_V]

        # Compute effective coefficients.
        K_flat, C_flat, b_flat = self._effective_coefficients(
            weights_D, weights_V, t_grid.device, state_dtype);

        # Reshape and return.
        K : torch.Tensor = K_flat.reshape(n_steps, 3, batch_size, self.n_z, self.n_z);  # [T-1, 3, B, n_z, n_z]
        C : torch.Tensor = C_flat.reshape(n_steps, 3, batch_size, self.n_z, self.n_z);  # [T-1, 3, B, n_z, n_z]
        b : torch.Tensor = b_flat.reshape(n_steps, 3, batch_size, self.n_z);            # [T-1, 3, B, n_z]
        return K, C, b;


    # ---------------------------------------------------------------------------------------------
    # Serialization
    # ---------------------------------------------------------------------------------------------


    def export(self) -> dict:
        r"""Export SOME metadata, expert tensors, and gate-network parameters."""

        param_dict = {'n_z'             : self.n_z,
                      'n_IC'            : self.n_IC,
                      'n_p'             : self.n_p,
                      'config'          : self.config.model_dump(mode = "python", by_alias = True),
                      'Uniform_t_Grid'  : self.Uniform_t_Grid,
                      'unmasked_K'      : self.unmasked_K.detach().cpu().clone(),
                      'unmasked_C'      : self.unmasked_C.detach().cpu().clone(),
                      'unmasked_b'      : None if self.unmasked_b is None else self.unmasked_b.detach().cpu().clone(),
                      'K_mask'          : self.K_mask.detach().cpu().clone(),
                      'C_mask'          : self.C_mask.detach().cpu().clone(),
                      'b_mask'          : None if self.b_mask is None else self.b_mask.detach().cpu().clone(),
                      'w_state_dict'    : {key: value.detach().cpu().clone() for key, value in self.w.state_dict().items()}};
        return param_dict;


    def load(self, dict_ : dict) -> None:
        r"""Load SOME metadata, expert tensors, and gate-network parameters."""

        assert(self.n_z             == dict_['n_z']);
        assert(self.n_IC            == dict_['n_IC']);
        assert(self.n_p             == dict_['n_p']);
        assert(self.Uniform_t_Grid  == dict_['Uniform_t_Grid']);

        # Fetch the unmasked K, C tensors.
        unmasked_K : torch.Tensor = dict_['unmasked_K'];
        unmasked_C : torch.Tensor = dict_['unmasked_C'];
        assert isinstance(unmasked_K, torch.Tensor) and unmasked_K.shape == (self.n_experts_D, self.n_z, self.n_z);
        assert isinstance(unmasked_C, torch.Tensor) and unmasked_C.shape == (self.n_experts_V, self.n_z, self.n_z);
        self.unmasked_K = unmasked_K.detach().clone().requires_grad_(self.trainable);
        self.unmasked_C = unmasked_C.detach().clone().requires_grad_(self.trainable);

        # Do the same for unmasked b.
        if self.use_biases:
            unmasked_b = dict_['unmasked_b'];
            assert isinstance(unmasked_b, torch.Tensor) and unmasked_b.shape == (self.n_experts_D, 1, self.n_z);
            self.unmasked_b = unmasked_b.detach().clone().requires_grad_(self.trainable);
        else:
            self.unmasked_b = None;

        # Now fetch the K, C mask
        K_mask = dict_.get('K_mask', torch.ones_like(self.unmasked_K));
        C_mask = dict_.get('C_mask', torch.ones_like(self.unmasked_C));
        assert isinstance(K_mask, torch.Tensor) and K_mask.shape == (self.n_experts_D, self.n_z, self.n_z);
        assert isinstance(C_mask, torch.Tensor) and C_mask.shape == (self.n_experts_V, self.n_z, self.n_z);
        self.K_mask = K_mask.detach().clone().to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype);
        self.C_mask = C_mask.detach().clone().to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype);

        # and the b mask
        if self.use_biases:
            assert self.unmasked_b is not None;
            b_mask = dict_.get('b_mask', torch.ones_like(self.unmasked_b));
            assert isinstance(b_mask, torch.Tensor) and b_mask.shape == (self.n_experts_D, 1, self.n_z);
            self.b_mask = b_mask.detach().clone().to(device = self.unmasked_b.device, dtype = self.unmasked_b.dtype);
        else:
            self.b_mask = None;

        # Finally, load the gate network
        self.w.load_state_dict(dict_['w_state_dict']);
        for param in self.w.parameters():
            param.requires_grad_(self.trainable);

        # All done :) 
        return;


    # ---------------------------------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------------------------------

    def _weights(
            self,
            t_Grid  : numpy.ndarray | torch.Tensor,
            params  : numpy.ndarray | torch.Tensor,
            *,
            t0      : float | torch.Tensor,
            t_span  : float | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        Evaluate gate weights from times and one parameter value, independently of latent states.

        The returned tensors have shape (n_t, n_experts_D) and (n_t, n_experts_V), respectively.
        Both live on the same device/dtype as the gate network. Callers can cast it to the 
        latent-state backend before evaluating experts.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        t_Grid : numpy.ndarray or torch.Tensor, shape = (n_t)
            One-dimensional time grid for a single parameter value. NumPy inputs may have any
            floating dtype. Torch inputs may live on any device. The values are cast to the gate
            network's dtype/device before forming gate inputs. 

        params : numpy.ndarray | torch.Tensor, shape = (n_p)
            Parameter vector for the same trajectory. The values are cast to the gate network's
            dtype/device and broadcast to shape (n_t, n_p).

        t0 : float or torch.Tensor
            The starting time for this parameter value; used to scale time inputs to gate network.
        
        t_span : float or torch.Tensor
            The difference between the minimum and maximum time for this parameter value; used to 
            scale time inputs to gate network.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        weights_D, weights_V 
         
        weights_D : torch.Tensor, shape = (n_t, n_experts_D)
           displacement expert weights evaluated at all (t, params) pairs. The dtype and device 
           match the gate-network parameters. Each row sums to one.
        
        weights_V : torch.Tensor, shape = (n_t, n_experts_V)
           velocity expert weights evaluated at all (t, params) pairs. The dtype and device match 
           the gate-network parameters. Each row sums to one.
        """

        # Setup 
        w_param : torch.Tensor = next(self.w.parameters());
        gate_device = w_param.device
        gate_dtype  = w_param.dtype;

        # -----------------------------------------------------------------------------------------
        # Build gate network inputs

        # Normalize the times. 
        tau_Grid = (t_Grid - t0)/t_span;

        # Map tau_Grid to a tensor.
        # The gate is a torch.nn.Module; its inputs must be tensors.
        if isinstance(tau_Grid, numpy.ndarray):
            tau_tensor : torch.Tensor = torch.tensor(tau_Grid, dtype = gate_dtype, device = gate_device);
        else:
            tau_tensor = tau_Grid.to(device = gate_device, dtype = gate_dtype);
        assert len(tau_tensor.shape) == 1;

        # Broadcast n_t copies of the parameter tensor to build inputs for the gate network.
        if isinstance(params, numpy.ndarray):
            param_tensor : torch.Tensor = torch.tensor(params, dtype = gate_dtype, device = gate_device);
        else:
            param_tensor = params.to(device = gate_device, dtype = gate_dtype);
        param_tensor = param_tensor.reshape(1, self.n_p).expand(tau_tensor.shape[0], self.n_p);

        # The time/parameter-only gate can be evaluated before the RK4 state loop.
        w_inputs : torch.Tensor = torch.cat([tau_tensor.reshape(-1, 1), param_tensor], dim = 1);

        # -----------------------------------------------------------------------------------------
        # Evaluate weights

        # Compute logits
        logits : torch.Tensor = self.w(w_inputs);                   # (n_t, n_experts_D + n_experts_V)

        # Split them into displacement, velocity components.
        logits_D : torch.Tensor = logits[:, :self.n_experts_D]      # (n_t, n_experts_D)
        logits_V : torch.Tensor = logits[:, -self.n_experts_V:]     # (n_t, n_experts_V)

        # Compute weights by applying a soft max to the logits.
        weights_D : torch.Tensor = torch.softmax(logits_D, dim = 1);
        weights_V : torch.Tensor = torch.softmax(logits_V, dim = 1);

        # All done :) 
        return weights_D, weights_V;


    def _effective_coefficients(
            self,
            weights_D   : torch.Tensor,
            weights_V   : torch.Tensor,
            device      : torch.device,
            dtype       : torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Collapse expert coefficients into one affine system per time sample.

        Given weights w[t, m], this forms

            K_bar[t] = sum_m w[t, m] K[m],
            C_bar[t] = sum_m w[t, m] C[m],
            b_bar[t] = sum_m w[t, m] b[m].
            

        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        weights_D : torch.Tensor, shape = (n_t, n_experts_D)
            Displacement expert weights for one trajectory. This tensor may live on a different 
            device/dtype than the requested output; it is cast to `device` and `dtype` internally.
        
        weights_V : torch.Tensor, shape = (n_t, n_experts_V)
            Velocity experts weights for one trajectory. This tensor may live on a different 
            device/dtype than the requested output; it is cast to `device` and `dtype` internally.
            
        device : torch.device
            Destination device for the returned effective coefficients.

        dtype : torch.dtype
            Destination floating-point dtype for the returned effective coefficients.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        K_bar : torch.Tensor, shape = (n_t, n_z, n_z)
            Time-dependent effective stiffness operator, on `device` with dtype `dtype`.

        C_bar : torch.Tensor, shape = (n_t, n_z, n_z)
            Time-dependent effective damping operators, on `device` with dtype `dtype`.
            
        b_bar : torch.Tensor, shape = (n_t, n_z)
            Time-dependent effective affine shifts, on `device` with dtype `dtype`.
        """

        weights_D = weights_D.to(device = device, dtype = dtype);
        weights_V = weights_V.to(device = device, dtype = dtype);

        # Compute effective K.
        K       : torch.Tensor = self.K.to(device = device, dtype = dtype);
        K_flat  : torch.Tensor = K.reshape(self.n_experts_D, self.n_z*self.n_z);
        K_bar   : torch.Tensor = (weights_D @ K_flat).reshape(weights_D.shape[0], self.n_z, self.n_z);

        # Do the same for C.
        C       : torch.Tensor = self.C.to(device = device, dtype = dtype);
        C_flat  : torch.Tensor = C.reshape(self.n_experts_V, self.n_z*self.n_z);
        C_bar   : torch.Tensor = (weights_V @ C_flat).reshape(weights_V.shape[0], self.n_z, self.n_z);

        # Compute effective b, if we need to.
        if self.b is None:
            b_bar                  = torch.zeros((weights_D.shape[0], self.n_z), dtype = dtype, device = device);
        else:
            b                      = self.b.to(device = device, dtype = dtype).reshape(self.n_experts_D, self.n_z);
            b_bar   : torch.Tensor = weights_D @ b;

        # All done :) 
        return K_bar, C_bar, b_bar;


    @property
    def K(self) -> torch.Tensor:
        r"""
        Return the effective stiffness matrices after applying the hard mask.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        K : torch.Tensor, shape = (n_experts_D, n_z, n_z)
            Expert matrices with masked entries set to zero.
        """

        if self.use_mask:
            return self.unmasked_K * self.K_mask.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype);
        return self.unmasked_K;


    @property
    def C(self) -> torch.Tensor:
        r"""
        Return the effective damping matrices after applying the hard mask.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        C : torch.Tensor, shape = (n_experts_V, n_z, n_z)
            Expert matrices with masked entries set to zero.
        """

        if self.use_mask:
            return self.unmasked_C * self.C_mask.to(device = self.unmasked_C.device, dtype = self.unmasked_C.dtype);
        return self.unmasked_C;


    @property
    def b(self) -> torch.Tensor | None:
        r"""
        Return the effective expert biases after applying the hard mask.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        b : torch.Tensor or None, shape = (n_experts_D, 1, n_z)
            Expert biases with masked entries set to zero. Returns None when biases are disabled.
        """

        if self.unmasked_b is None:
            return None;
        if self.use_mask:
            assert self.b_mask is not None;
            return self.unmasked_b * self.b_mask.to(device = self.unmasked_b.device, dtype = self.unmasked_b.dtype);
        return self.unmasked_b;


    @torch.no_grad()
    def _update_mask(self) -> tuple[int, int, int, int]:
        r"""
        Permanently mask small expert coefficients.

        Any active matrix or bias entry whose current effective absolute value is below
        `self.mask_threshold` is set to zero in the hard mask. Previously masked entries remain
        masked because the update multiplies the old mask by the new keep-mask.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        n_active_D, n_active_V, n_total_D, n_total_V

        n_active_D : int 
            The number of `active` components in the displacement experts
        n_active_V : int 
            The number of `active` components in the velocity experts
        n_total_D : int 
            The total number of components in the displacement experts
        n_total_V : int 
            The total number of components in the velocity experts
        """

        assert self.mask_threshold is not None;

        # Fetch the current mask.
        self.K_mask = self.K_mask.to(device = self.unmasked_K.device, dtype = self.unmasked_K.dtype);
        self.C_mask = self.C_mask.to(device = self.unmasked_C.device, dtype = self.unmasked_C.dtype);

        # Determine which components of K, C are bigger than the threshold.
        K_keep      : torch.Tensor = (self.K.abs() >= self.mask_threshold).to(dtype = self.unmasked_K.dtype);
        C_keep      : torch.Tensor = (self.C.abs() >= self.mask_threshold).to(dtype = self.unmasked_C.dtype);

        # Update the mask; note that any previously masked components remain masked.
        self.K_mask = (self.K_mask * K_keep).contiguous();
        self.C_mask = (self.C_mask * C_keep).contiguous();

        # Update K, C.
        self.unmasked_K.data.mul_(self.K_mask);
        self.unmasked_C.data.mul_(self.C_mask);
        n_active_D : int = int(self.K_mask.sum().item());
        n_active_V : int = int(self.C_mask.sum().item());
        n_total_D  : int = int(self.K_mask.numel());
        n_total_V  : int = int(self.C_mask.numel());

        # Update b, if it exists
        if self.unmasked_b is not None:
            assert self.b_mask is not None;
            self.b_mask = self.b_mask.to(device = self.unmasked_b.device, dtype = self.unmasked_b.dtype);
            b           : torch.Tensor = self.b;
            assert b is not None;
            b_keep      : torch.Tensor = (b.abs() >= self.mask_threshold).to(dtype = self.unmasked_b.dtype);
            self.b_mask = (self.b_mask * b_keep).contiguous();
            self.unmasked_b.data.mul_(self.b_mask);
            n_active_D   += int(self.b_mask.sum().item());
            n_total_D    += int(self.b_mask.numel());

        # Report masking information 
        LOGGER.info("%d/%d K coefficients active across %d displacement experts" % (n_active_D, n_total_D, self.n_experts_D));
        LOGGER.info("%d/%d C coefficients active across %d velocity experts" % (n_active_V, n_total_V, self.n_experts_V));
        return n_active_D, n_active_V, n_total_D, n_total_V;


    def _make_time_only_torch_rhs(
            self,
            t_Grid  : numpy.ndarray,
            params  : numpy.ndarray,
            t0      : float,
            t_span  : float,
            device  : torch.device,
            dtype   : torch.dtype) -> Callable[[float, torch.Tensor, torch.Tensor], torch.Tensor]:
        r"""
        Build a cached torch RHS closure for time/parameter-only gates.

        The gate weights depend only on the RK stage time and parameter value, so all gate weights
        and effective affine coefficients used by RK4 are evaluated before time stepping. The
        returned closure still has the generic solver signature `f(t, z, z')`, but each call only
        performs the affine map
        associated with that stage time:

            f(t, z, z') = K_bar(t) z + C_bar(t) dz_dt + b_bar(t).

        This method intentionally does not modify or specialize `RK4`; it only constructs a faster
        SOME-specific right-hand-side function for the time-only gate case.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        t_Grid : numpy.ndarray, shape = (n_t)
            One-dimensional time grid passed to RK4. The cached stage times are generated using
            the same arithmetic as the generic RK4 implementation.

        params : numpy.ndarray, shape = (n_p)
            Parameter vector associated with this rollout.

        t0 : float
            Reference time origin used to normalize gate inputs.

        t_span : float
            Reference time span used to normalize gate inputs.

        device : torch.device
            Device on which the returned RHS should evaluate latent-state operations.

        dtype : torch.dtype
            Floating-point dtype for the returned RHS values.


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        f : Callable
            Function with signature `f(t, z, dz_dt)` returning a torch.Tensor with the same shape
            as `z`.
        """

        assert isinstance(t_Grid, numpy.ndarray);
        assert len(t_Grid.shape) == 1;
        assert isinstance(params, numpy.ndarray) and params.shape == (self.n_p,);
        assert t_span > 0.0;

        # Build exactly the stage times requested by the generic RK4 implementation. We key the
        # cache by Python floats because RK4 passes scalar NumPy/Python times to the closure.
        stage_times : list[float]       = [];
        time_to_idx : dict[float, int]  = {};

        def add_time(t : float) -> None:
            key : float = float(t);
            if key not in time_to_idx:
                time_to_idx[key] = len(stage_times);
                stage_times.append(key);
            return;

        for n in range(t_Grid.size - 1):
            tn = t_Grid[n];
            hn = t_Grid[n + 1] - t_Grid[n];
            add_time(tn);
            add_time(tn + hn/2);
            add_time(tn + hn);

        stage_t_Grid : numpy.ndarray = numpy.asarray(stage_times, dtype = t_Grid.dtype);

        # Evaluate all gate weights and collapse all effective affine systems in one batched call.
        # Do not use no_grad: training may differentiate through simulated trajectories.
        weights_D, weights_V    = self._weights(
            stage_t_Grid,
            params,
            t0      = t0,
            t_span  = t_span);
        K_bar, C_bar, b_bar = self._effective_coefficients(weights_D, weights_V, device, dtype);

        # Split K, C, b into lists (speeds up indexing)
        K_slices = list(torch.unbind(K_bar, dim=0))
        C_slices = list(torch.unbind(C_bar, dim=0))
        b_slices = list(torch.unbind(b_bar, dim=0))

        # Make the final method.
        def f(t: float, z: torch.Tensor, dz_dt: torch.Tensor) -> torch.Tensor:
            idx = time_to_idx[float(t)]
            return torch.matmul(z, K_slices[idx].T) + torch.matmul(dz_dt, C_slices[idx].T) + b_slices[idx]

        # All done :)
        return f;


    def _evaluate_rhs(
            self,
            *,
            Z       : numpy.ndarray | torch.Tensor,
            dZ_dt   : numpy.ndarray | torch.Tensor,
            t_Grid  : numpy.ndarray | torch.Tensor,
            params  : numpy.ndarray | torch.Tensor,
            t0      : float | torch.Tensor,
            t_span  : float | torch.Tensor) -> tuple[numpy.ndarray | torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Evaluate SOME's right-hand side and return the corresponding gate weights.

        This is the single pointwise SOME RHS helper used by loss evaluation, public RHS calls,
        and the generic simulation path. The backend of `Z` determines the backend of the returned
        RHS. NumPy inputs are evaluated under `torch.no_grad()` and converted back to NumPy; torch
        inputs preserve autograd through the gate, expert coefficients, and affine evaluation.


        -------------------------------------------------------------------------------------------
        Arguments
        -------------------------------------------------------------------------------------------

        Z : numpy.ndarray | torch.Tensor, shape = (n_t, n_z)
            Latent states at which to evaluate the RHS. The returned RHS has the same backend, 
            dtype, and shape as `Z`.

        dZ_dt : numpy.ndarray | torch.Tensor, shape = (n_t, n_z)
            Time derivative of the latent states at which to evaluate the RHS. 
        
        t_Grid : numpy.ndarray or torch.Tensor, shape = (n_t)
            One-dimensional time grid corresponding to the first dimension of `Z` or `dZ_dt`. 
            Values are used by the gate network.

        params : numpy.ndarray | torch.Tensor, shape = (n_p)
            Parameter vector associated with `Z`. Values are used by the gate network.

        t0 : float or torch.Tensor
            Time origin used to normalize gate inputs. 

        t_span : float or torch.Tensor
            Time span used to normalize gate inputs. 


        -------------------------------------------------------------------------------------------
        Returns
        -------------------------------------------------------------------------------------------

        RHS, weights 

        RHS : numpy.ndarray | torch.Tensor, shape = Z.shape
            SOME right-hand-side values; will have the same type as Z. 

        weights_D : torch.Tensor, shape = (n_t, n_experts_D)
            The displacement expert weights at each time step. 
        
        weights_V : torch.Tensor, shape = (n_t, n_experts_V)
            The velocity expert weights at each time step.
        """

        # Check and normalize the latent-state shape. 
        assert isinstance(Z, (numpy.ndarray, torch.Tensor));
        assert isinstance(dZ_dt, (numpy.ndarray, torch.Tensor));
        assert type(Z) == type(dZ_dt);
        assert len(Z.shape)         == 2    and Z.shape[1]      == self.n_z;
        assert len(dZ_dt.shape)     == 2    and dZ_dt.shape[1]  == self.n_z;
        assert len(t_Grid.shape)    == 1;
        assert t_Grid.shape[0]      == Z.shape[0] == dZ_dt.shape[0];

        if isinstance(Z, numpy.ndarray):
            with torch.no_grad():
                weights_D, weights_V    = self._weights(t_Grid = t_Grid, params = params, t0 = t0, t_span = t_span);
                if Z.dtype == numpy.dtype(numpy.float64):
                    dtype = torch.float64;
                else:
                    dtype = torch.float32;
                K_bar, C_bar, b_bar     = self._effective_coefficients(weights_D, weights_V, torch.device("cpu"), dtype);
                K_np : numpy.ndarray    = K_bar.detach().cpu().numpy().astype(Z.dtype, copy = False);
                C_np : numpy.ndarray    = C_bar.detach().cpu().numpy().astype(Z.dtype, copy = False);
                b_np : numpy.ndarray    = b_bar.detach().cpu().numpy().astype(Z.dtype, copy = False);

            # For each time t, compute K_np[t] @ Z[t] + C_np[t] @ dZ_dt[t] + b_np. 
            # Shapes:
            #   K_np         : (n_t, n_z, n_z)
            #   C_np         : (n_t, n_z, n_z)
            #   Z[..., None] : (n_t, n_z, 1)
            # numpy.matmul returns (n_t, n_z, 1), then squeeze gives (n_t, n_z).
            RHS : numpy.ndarray = numpy.matmul(K_np, Z[..., None]).squeeze(-1) + numpy.matmul(C_np, dZ_dt[..., None]).squeeze(-1) + b_np;
            return RHS, weights_D, weights_V;

        else: 
            assert isinstance(Z, torch.Tensor);
            weights_D, weights_V    = self._weights(t_Grid = t_Grid, params = params, t0 = t0, t_span = t_span);
            K_bar, C_bar, b_bar     = self._effective_coefficients(weights_D, weights_V, Z.device, Z.dtype);

            # For each time t, compute K_bar[t] @ Z[t] + C_bar[t] @ dZ_dt[t] + b. 
            # Shapes:
            #   K_np         : (n_t, n_z, n_z)
            #   C_np         : (n_t, n_z, n_z)
            #   Z[..., None] : (n_t, n_z, 1)
            # torch.bmm returns (n_t, n_z, 1), then squeeze gives (n_t, n_z).
            RHS : torch.Tensor = torch.bmm(K_bar, Z.unsqueeze(-1)).squeeze(-1) + torch.bmm(C_bar, dZ_dt.unsqueeze(-1)).squeeze(-1) + b_bar;
            return RHS, weights_D, weights_V;
