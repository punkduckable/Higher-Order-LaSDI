# -------------------------------------------------------------------------------------------------
# Imports and Setup
# -------------------------------------------------------------------------------------------------

import  logging;
import  time;

import  torch;
import  numpy;

from    HLaSDI.Enums                       import  NextStep;  
from    HLaSDI.Trainer                     import  Trainer;
from    HLaSDI.EncoderDecoder              import  EncoderDecoder;
from    HLaSDI.Schemas                     import  FOMVarianceSamplerConfig
from    HLaSDI.Sample.Sampler              import  Sampler;


# Setup logger.
LOGGER : logging.Logger = logging.getLogger(__name__);





# -------------------------------------------------------------------------------------------------
# FOM_Variance class
# -------------------------------------------------------------------------------------------------

class FOM_Variance(Sampler):
    def __init__(self, config : FOMVarianceSamplerConfig):
        """
        Initializes a "FOM_Variance" Sampler object. This class defines the "worst" parameter 
        as the testing parameter combination (outside of the training set) whose (denormalized)
        FOM solutions have the largest maximum std (maximized across time values and nodal 
        locations). This std for a particular parameter combination computed empirically by 
        drawing several samples of the coefficient posterior distribution for a particular 
        parameter combination, solving the latent dynamics for each coefficient sample, decoding 
        the resulting trajectories, and then computing the std at each nodal location and time 
        value using these samples. 

        A FOM_Variance object has one setting: n_samples, which is an integer specifying the 
        number of samples we draw from the coefficient posterior distribution (see above). 

        

        -------------------------------------------------------------------------------------------
        Arguments:
        -------------------------------------------------------------------------------------------

        config: FOMVarianceSamplerConfig
            The 'sampler' portion of the .yml configuration file. Should contain a 'type' 
            attribute whose value is "FOM_Variance", as well as a "FOM_Variance" key whose value 
            is a dictionary with one key: `n_samples`.
        """
        
        # Schema validation happens at configuration load time, so this check is only a boundary
        # assertion that Initialize passed the right sampler schema object.
        assert isinstance(config, FOMVarianceSamplerConfig), "config object SamplerConfig, got %s" % str(type(config))

        super().__init__(requires_stochastic_LD = True, config = config);
        self.n_samples : int = int(config.FOM_Variance.n_samples);



    def Sample(self, trainer : Trainer) -> NextStep:
        """
        This function used greedy sampling to find the element of the trainer's testing set (excluding 
        the training set) whose corresponding latent dynamics gives the highest variance FOM time 
        series. 

        How does this work? The latent space coefficients change with parameter values. For each 
        coefficient, we fit a gaussian process whose input is the parameter values. Thus, for each 
        potential parameter value and coefficient, we can find a distribution for that coefficient 
        when we use that parameter value.

        With this in mind, for each combination of parameters in trainer.param_space's test space, 
        we draw a set of samples of the coefficients at that combination of parameter values. For
        each combination, we solve the latent dynamics forward in time (using the sampled set of
        coefficient values to define the latent dynamics). This gives us a time series of latent 
        states. We do this for each sample, for each testing parameter. 

        For each time step and parameter combination, we get a set of latent frames. We map that 
        set to a set of FOM frames and then find the STD of each component of those FOM frames 
        across the samples. This give us a number. We find the corresponding number for each time 
        step and combination of parameter values and then return the parameter combination that 
        gives the biggest number (for some time step). This becomes the new sample point.

        Thus, the sample point is ALWAYS an element of the testing set. 
        

        -----------------------------------------------------------------------------------------------
        Arguments
        -----------------------------------------------------------------------------------------------

        trainer : Trainer
            A Trainer object that we use for training. We sample a new training point 
            from this trainer.


        -----------------------------------------------------------------------------------------------
        Returns
        -----------------------------------------------------------------------------------------------

        NextStep.RunSample or NextStep.Train : NextStep
            indicates that we have a new sample and need to generate the FOM solution using the 
            corresponding parameter values for the IC/physics. Return NextStep.Train when
            every testing point is already in the training set.
        """

        # This only works if the latent dynamics is stochastic.
        assert trainer.latent_dynamics.stochastic == True, "Latent Dynamics must be stochastic to use FOM Variance sampling."

        new_sample_timer : float = time.perf_counter();
        assert len(trainer.U_Test)             >  0,                                    "len(trainer.U_Test) = %d" % len(trainer.U_Test);
        assert len(trainer.U_Test)             == trainer.param_space.n_test(),         "len(trainer.U_Test) = %d, trainer.param_space.n_test() = %d" % (len(trainer.U_Test), trainer.param_space.n_test());
        assert trainer.latent_dynamics.stochastic,                                      "This sampler requires a stochastic LD model, but got one that is not.";
        LOGGER.info('\n~~~~~~~ Finding New Point ~~~~~~~');

        n_test          : int               = trainer.param_space.n_test();
        n_train         : int               = trainer.param_space.n_train();


        # ---------------------------------------------------------------------------------------------
        # Find the candidate parameters. 

        # These are the elements of the testing set that are not already in the training set.
        candidate_parameters_list   : list[numpy.ndarray]   = [];
        t_Candidates                : list[torch.Tensor]    = [];
        for i in range(n_test):
            ith_Test_param = trainer.param_space.test_space[i, :];      # shape = (n_p)
            
            # Check if the i'th testing parameter is in the training set (all close returns True if
            # the two arrays are equal to within a tolerance)
            in_train : bool = False;
            for j in range(n_train):
                if numpy.allclose(trainer.param_space.train_space[j, :], ith_Test_param, rtol = 1e-12, atol = 1e-14):
                    in_train = True;
                    break;
            
            # If not, add it to the set of candidates
            if(in_train == False):
                candidate_parameters_list.append(ith_Test_param);
                t_Candidates.append(trainer.t_Test[i]);
        
        # Concatenate the candidates to form an array of shape (n_candidates, n_p).
        n_candidates : int = len(candidate_parameters_list);
        LOGGER.info("There are %d candidate testing parameters (%d in the testing space, %d in the training set)" % (n_candidates, n_test, n_train));
        # With no candidates left, keep training the current set until the iteration budget ends.
        if n_candidates == 0:
            LOGGER.info("The testing grid is fully trained; continuing without a new sample.");
            return NextStep.Train;

        # Move the encoder to the CPU only after a candidate is available.
        encoder_decoder_device : torch.device   = next(trainer.encoder_decoder.parameters()).device;
        encoder_decoder        : EncoderDecoder = trainer.encoder_decoder.cpu();
        candidate_parameters    = numpy.array(candidate_parameters_list);        # (n_candidates, n_p) 


        # ---------------------------------------------------------------------------------------------
        # Compute ROM ICs.
    
        # First, fetch the FOM ICs.
        FOM_IC : list[list[numpy.ndarray]] = []; # len = n_candidates; i'th element has n_IC elements
        has_norm : bool = (trainer is not None) and hasattr(trainer, "has_normalization") and trainer.has_normalization();
        for i in range(n_candidates):
            # Get the ICs for the i'th combination of parameter values.
            ith_FOM_IC : list[numpy.ndarray] = trainer.physics.initial_condition(candidate_parameters[i]);
            assert isinstance(ith_FOM_IC, list), "type(ith_FOM_IC) = %s, expected list" % str(type(ith_FOM_IC));
            assert len(ith_FOM_IC) == trainer.encoder_decoder.n_IC, "len(ith_FOM_IC) = %d, expected %d (=encoder_decoder.n_IC)" % (len(ith_FOM_IC), trainer.encoder_decoder.n_IC);

            # Apply normalization if available.    
            if has_norm:
                Normalized_FOM_IC : list[numpy.ndarray] = [];
                for k in range(len(ith_FOM_IC)):
                    Normalized_FOM_IC.append(trainer.normalize(ith_FOM_IC[k], k));
                ith_FOM_IC = Normalized_FOM_IC;

            # All done!
            FOM_IC.append(ith_FOM_IC);

        # Now encode them.
        ROM_IC : list[list[numpy.ndarray]] = encoder_decoder.latent_initial_conditions(FOM_IC);


        # -----------------------------------------------------------------------------------------
        # Generate the latent trajectories.

        # Setup; initialize LatentStates to hold n_samples trajectories for each candidate 
        # parameter. Thus, LatentStates will be an n_candidate list whose i'th element is
        # a n_IC element list of arrays of shape (n_samples, n_t(i), n_z).
        LatentStates    : list[list[numpy.ndarray]]     = [];  
        n_z             : int                           = trainer.latent_dynamics.n_z;
        for i in range(n_candidates):
            LatentStates_i  : list[numpy.ndarray]    = [];
            for j in range(trainer.n_IC):
                # Each candidate can have a different number of time samples (adaptive stepping,
                # truncated outputs, etc.), so allocate per-candidate.
                LatentStates_i.append(numpy.empty([self.n_samples, len(t_Candidates[i]), n_z], dtype = numpy.float32));
            LatentStates.append(LatentStates_i);

        # Draw n_samples samples of the LD for each candidate, solve the resulting IVPs forward 
        # using corresponding ROM IC.
        rollout_timer : float = time.perf_counter();
        for i in range(n_candidates):
            # Fetch the t_Grid for the i'th combination of parameter values.
            # Use a 1D time grid (shared across ICs). This avoids accidental shape/length
            # mismatches due to 2D handling downstream.
            t_Grid  : numpy.ndarray = t_Candidates[i].detach().cpu().numpy().reshape(-1);

            # Simulate one sample at a time; store the resulting frames.           
            for j in range(self.n_samples):
                LatentState_ij : list[list[numpy.ndarray]] = trainer.latent_dynamics.simulate( 
                                                                    IC          = [ROM_IC[i]], 
                                                                    t_Grid      = [t_Grid], 
                                                                    params      = candidate_parameters[i, :].reshape(1, -1),
                                                                    time_domain = [t_Grid],
                                                                    sample      = True);
                for k in range(trainer.n_IC):
                    LatentStates[i][k][j, :, :] = LatentState_ij[0][k];
        rollout_time : float = time.perf_counter() - rollout_timer;

        # Find the index of the parameter with the largest std.
        scoring_timer : float = time.perf_counter();
        m_index, Candidate_Scores, decode_time = get_FOM_max_std(encoder_decoder, LatentStates, candidate_parameters);


        # ---------------------------------------------------------------------------------------------
        # Wrap up.

        # Move the model back to its original device now that decoding is finished.
        trainer.encoder_decoder.to(encoder_decoder_device);

        # We have found the testing parameter we want to add to the training set. Fetch it, then
        # stop the timer and return the parameter. 
        new_sample : numpy.ndarray = candidate_parameters[m_index, :].reshape(1, -1);
        LOGGER.info('New param: ' + str(numpy.round(new_sample, 4)) + '\n');
        trainer._cache_metric("time/new_sample",        time.perf_counter() - new_sample_timer);
        trainer._cache_metric("sampler/n_candidates",   n_candidates);
        trainer._cache_metric("sampler/score/selected", Candidate_Scores[m_index]);
        trainer._cache_metric("sampler/score/max",      numpy.max(Candidate_Scores));
        trainer._cache_metric("sampler/score/mean",     numpy.mean(Candidate_Scores));
        trainer._cache_metric("sampler/score/std",      numpy.std(Candidate_Scores));
        trainer._cache_metric("sampler/score/min",      numpy.min(Candidate_Scores));
        trainer._cache_metric("time/sampler/rollout",   rollout_time);
        trainer._cache_metric("time/sampler/decode",    decode_time);
        trainer._cache_metric("time/sampler/scoring",   time.perf_counter() - scoring_timer);
        trainer._flush_metrics_cache(trainer.restart_iter);

        # Now, append the new sample to the training set
        trainer.param_space.appendTrainSpace(new_sample);

        # Now that we know the new points we need to generate simulations for, we need to get ready to
        # actually run those simulations.
        return NextStep.RunSample;




def get_FOM_max_std(encoder_decoder : EncoderDecoder, LatentStates : list[list[numpy.ndarray]], candidate_parameters : numpy.ndarray):
    r"""
    We find the combination of parameter values which produces with FOM solution with the greatest
    variance.

    To make that more precise, consider the set of all FOM frames generated by decoding the latent 
    trajectories in LatentStates. We assume these latent trajectories were generated as follows:
    For a combination of parameter values, we sampled the posterior coefficient distribution for 
    that combination of parameter values. For each set of coefficients, we solved the corresponding
    latent dynamics forward in time. We assume the user used the same time grid for all latent 
    trajectories for that combination of parameter values.
    
    After solving, we end up with a collection of latent trajectories for that parameter value. 
    We then decoded each latent trajectory, which gives us a collection of FOM trajectories for 
    that combination of parameter values. At each value in the time grid, we have a collection of
    frames. We can compute the variance of each component of the frames at that time value for that
    combination of parameter values. We do this for each time value and for each combination of
    parameter values and then return the index for the combination of parameter values that gives
    the largest variance (among all components at all time frames).

    Stated another way, we find the following:
        argmax_{i}[ STD[ { Decoder(LatentStates[i][0][p, q, :])_k : p \in {1, 2, ... , n_samples} } ]
                    |   k \in {1, 2, ... , n_{FOM}},
                        i \in {1, 2, ... , n_param},
                        q \in {1, 2, ... , n_t(i)} ]
    

    -----------------------------------------------------------------------------------------------
    Arguments
    -----------------------------------------------------------------------------------------------

    encoder_decoder : EncoderDecoder
        The encoder_decoder. We assume the solved dynamics (whose frames are stored in Zis) 
        take place in the encoder_decoder's latent space. We use this to decode the solution 
        frames.

    LatentStates : list[list[torch.Tensor]], len = n_param
        i'th element is an n_IC element list whose j'th element is a 3d tensor of shape 
        (n_samples, n_t(i), n_z) whose p, q, r element holds the r'th component of the j'th 
        component of the latent solution at the q'th time step when we solve the latent dynamics 
        using the p'th set of coefficients we got by sampling the posterior distribution for the 
        i'th combination of parameter values. 

    candidate_parameters : numpy.ndarray, shape = (n_param, n_p)
        An array holding the candidiate parameters. This is only used for debugging.
        
    
    -----------------------------------------------------------------------------------------------
    Returns:
    -----------------------------------------------------------------------------------------------

    m_index, candidate_scores, decode_time.

    m_index : int
        The index of the testing parameter that gives the largest standard deviation. See the 
        description above for details.
    candidate_scores : numpy.ndarray, [n_param]
        i'th element holds the score for the i'th candidate.
    decode_time : float
        The total time to decode all latent states back to the FOM space.
    """
    
    # Run checks.
    assert isinstance(LatentStates,         list),                  "type(LatentStates) = %s, expected list" % (type(LatentStates));
    assert isinstance(LatentStates[0],      list),                  "type(LatentStates[0]) = %s, expected list" % (type(LatentStates[0]));
    assert isinstance(LatentStates[0][0],   numpy.ndarray),         "type(LatentStates[0][0]) = %s, expected numpy.ndarray" % (type(LatentStates[0][0]));
    assert len(LatentStates[0][0].shape)    == 3,                   "len(LatentStates[0][0].shape) = %d, expected 3" % (len(LatentStates[0][0].shape));

    assert isinstance(candidate_parameters, numpy.ndarray),         "candidate_parameters must be an ndarray, not %s" % str(type(candidate_parameters));

    n_param : int   = len(LatentStates);
    n_IC    : int   = len(LatentStates[0]);
    n_z     : int   = LatentStates[0][0].shape[2];

    assert n_z  == encoder_decoder.n_z, "n_z = %d, expected %d" % (n_z, encoder_decoder.n_z);

    for i in range(n_param):
        assert isinstance(LatentStates[i], list),                   "type(LatentStates[%d]) = %s, expected list" % (i, type(LatentStates[i]));
        assert len(LatentStates[i]) == n_IC,                        "len(LatentStates[%d]) = %d, expected %d" % (i, len(LatentStates[i]), n_IC);

        assert isinstance(LatentStates[i][0],   numpy.ndarray),     "type(LatentStates[%d][0]) = %s, expected numpy.ndarray" % (i, type(LatentStates[i][0]));
        assert len(LatentStates[i][0].shape)    == 3,               "len(LatentStates[%d][0].shape) = %d, expected 3" % (i, len(LatentStates[i][0].shape));
        n_samples_i : int   = LatentStates[i][0].shape[0];
        n_t_i       : int   = LatentStates[i][0].shape[1];

        for j in range(1, n_IC):
            assert isinstance(LatentStates[i][j],   numpy.ndarray), "type(LatentStates[%d][%d]) = %s, expected numpy.ndarray" % (i, j, type(LatentStates[i][j]));
            assert len(LatentStates[i][j].shape)    == 3,           "len(LatentStates[%d][%d].shape) = %d, expected 3" % (i, j, len(LatentStates[i][j].shape));
            assert LatentStates[i][j].shape[0]      == n_samples_i, "LatentStates[%d][%d].shape = %s, expected %d" % (i, j, str(LatentStates[i][j].shape), n_samples_i);
            assert LatentStates[i][j].shape[1]      == n_t_i,       "LatentStates[%d][%d].shape = %s, expected %d" % (i, j, str(LatentStates[i][j].shape), n_t_i);
            assert LatentStates[i][j].shape[2]      == n_z,         "LatentStates[%d][%d].shape = %s, expected %d" % (i, j, str(LatentStates[i][j].shape), n_z);



    # ---------------------------------------------------------------------------------------------
    # Find parameter combination with the max STD.
    # ---------------------------------------------------------------------------------------------

    max_std             : float         = 0.0;
    m_index             : int           = 0;
    candidate_scores    : numpy.ndarray = numpy.zeros((n_param), dtype = numpy.float32);
    decode_time         : float         = 0.0;

    for i in range(n_param):
        # i'th parameter's latent trajectories:
        # LatentStates[i] is length n_IC; each entry is (n_samples_i, n_t_i, n_z).
        n_samples_i : int = LatentStates[i][0].shape[0];
        n_t_i       : int = LatentStates[i][0].shape[1];

        # First decode the 0'th sample for the i'th combination of parameters. This tells us the
        # shape of the outputs. We begin by converting the latent states for the 0'th sample and 
        # i'th combination of parameters into a tuple.
        Z0_list : list[torch.Tensor] = [];
        for k in range(n_IC):
            Z0_list.append(torch.from_numpy(LatentStates[i][k][0, :, :]));

        # Decode        
        decode_timer : float = time.perf_counter();
        U0_tuple : tuple[torch.Tensor, ...] = encoder_decoder.Decode(*Z0_list);
        decode_time += time.perf_counter() - decode_timer;
        assert len(U0_tuple) == n_IC, "Decode returned %d outputs; expected n_IC=%d" % (len(U0_tuple), n_IC);

        # Build an array to hold the predictions (for each sample) for the i'th combination of
        # parameters.
        U_Pred_i : list[numpy.ndarray] = [];
        for k in range(n_IC):
            U_Pred_i.append(numpy.empty((n_samples_i,) + tuple(U0_tuple[k].shape), dtype = numpy.float32));

        # Store sample 0.
        for k in range(n_IC):
            U_Pred_i[k][0, ...] = U0_tuple[k].detach().numpy();

        # Decode remaining samples.
        for j in range(1, n_samples_i):
            # Convert latent sates to tensors.
            Z_ij : list[torch.Tensor] = [];
            for k in range(n_IC):
                Z_ij.append(torch.from_numpy(LatentStates[i][k][j, :, :]));
            
            # Decode and store.
            decode_timer = time.perf_counter();
            U_ij : tuple[torch.Tensor, ...] = encoder_decoder.Decode(*Z_ij);
            decode_time += time.perf_counter() - decode_timer;
            for k in range(n_IC):
                U_Pred_i[k][j, ...] = U_ij[k].detach().numpy();

        # Compute STD across samples, then take the maximum across time + all FOM components and
        # across all decoded components (e.g., displacement + velocity for Autoencoder_Pair).
        max_std_i : float = 0.0;
        for k in range(n_IC):
            U_std_k : numpy.ndarray = U_Pred_i[k].std(axis = 0);
            if not numpy.all(numpy.isfinite(U_std_k)):
                LOGGER.warning(
                    "Parameter %d: STD for %d'th decoded component contains inf/nan values; "
                    "replacing with finite values." % (i, k)
                );
                
                U_std_k = numpy.nan_to_num(U_std_k, nan = 0.0, posinf = 1e10, neginf = 1e10);
            
            max_std_i = max(max_std_i, float(U_std_k.max()));

        candidate_scores[i] = max_std_i;

        # Check if the max from the i'th combination exceeds the current global maximum. If so, 
        # updated m_index.
        if max_std_i > max_std:
            LOGGER.info("Found new largest STD (%f) with parameter combination %s" % (max_std_i, str(candidate_parameters[i])));
            m_index = i;
            max_std = max_std_i;

    # All done!
    return m_index, candidate_scores, decode_time;
