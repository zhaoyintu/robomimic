"""
Config for Flow Matching V2 algorithm (RTC-inspired architecture).
"""

from robomimic.config.base_config import BaseConfig


class FlowMatchingV2Config(BaseConfig):
    ALGO_NAME = "flow_matching_v2"

    def algo_config(self):
        """
        This function populates the `config.algo` attribute of the config, and is given to the 
        `Algo` subclass (see `algo/algo.py` for the base `Algo` class) for each algorithm 
        through the `algo_config` argument to the constructor. Any parameter that an algorithm 
        needs to determine its training and test-time behavior should be populated here.
        """

        # optimization parameters
        self.algo.optim_params.policy.optimizer_type = "adamw"
        self.algo.optim_params.policy.learning_rate.initial = 1e-4      # policy learning rate
        self.algo.optim_params.policy.learning_rate.decay_factor = 0.1  # factor to decay LR by (if epoch schedule non-empty)
        self.algo.optim_params.policy.learning_rate.epoch_schedule = [] # epochs where LR decay occurs
        self.algo.optim_params.policy.learning_rate.scheduler_type = "multistep" # learning rate scheduler
        self.algo.optim_params.policy.learning_rate.do_not_lock_keys()
        self.algo.optim_params.policy.regularization.L2 = 0.00         # L2 regularization strength

        # loss weights
        self.algo.loss.l2_weight = 1.0          # L2 loss weight
        self.algo.loss.l1_weight = 0.0          # L1 loss weight
        self.algo.loss.cos_weight = 0.0         # cosine loss weight

        # horizon parameters (following diffusion policy structure)
        self.algo.horizon.observation_horizon = 2    # number of past observations to use
        self.algo.horizon.action_horizon = 8         # number of actions to execute
        self.algo.horizon.prediction_horizon = 16    # number of actions to predict
        
        # flow matching specific parameters
        self.algo.num_inference_steps = 10       # number of ODE integration steps during inference (increased from 5)
        
        # RTC-inspired network architecture parameters
        self.algo.channel_dim = 256              # main channel dimension (RTC uses 256)
        self.algo.channel_hidden_dim = 512       # hidden dimension for channel mixing
        self.algo.token_hidden_dim = 64          # hidden dimension for token mixing
        self.algo.num_layers = 4                 # number of MLPMixer layers (RTC uses 4)
        
        # RTC-inspired time embedding parameters
        self.algo.time_min_period = 4e-3         # minimum period for time embedding
        self.algo.time_max_period = 4.0          # maximum period for time embedding

        # advanced options
        self.algo.supervise_all_steps = False    # whether to supervise all action steps or just the last one

    def observation_config(self):
        """
        This function populates the `config.observation` attribute of the config, and is given to the 
        `Algo` subclass (see `algo/algo.py` for the base `Algo` class) for each algorithm 
        through the `obs_config` argument to the constructor.
        """

        # observation modalities to use for training
        self.observation.modalities.obs.low_dim = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
        self.observation.modalities.obs.rgb = []
        self.observation.modalities.obs.depth = []
        self.observation.modalities.obs.scan = []
        
        # goal observation modalities (required by base config)
        self.observation.modalities.goal.low_dim = []
        self.observation.modalities.goal.rgb = []
        self.observation.modalities.goal.depth = []
        self.observation.modalities.goal.scan = []
        
        # allow dynamic key addition
        self.observation.modalities.obs.do_not_lock_keys()
        self.observation.modalities.goal.do_not_lock_keys()

        # observation encoder architectures
        self.observation.encoder.low_dim.core_class = None
        self.observation.encoder.low_dim.core_kwargs = {}
        self.observation.encoder.low_dim.obs_randomizer_class = None
        self.observation.encoder.low_dim.obs_randomizer_kwargs = {}

        self.observation.encoder.rgb.core_class = "VisualCore"
        self.observation.encoder.rgb.core_kwargs = {}
        self.observation.encoder.rgb.obs_randomizer_class = None
        self.observation.encoder.rgb.obs_randomizer_kwargs = {}

        self.observation.encoder.depth.core_class = "VisualCore"
        self.observation.encoder.depth.core_kwargs = {}
        self.observation.encoder.depth.obs_randomizer_class = None
        self.observation.encoder.depth.obs_randomizer_kwargs = {}

        self.observation.encoder.scan.core_class = "ScanCore"
        self.observation.encoder.scan.core_kwargs = {}
        self.observation.encoder.scan.obs_randomizer_class = None
        self.observation.encoder.scan.obs_randomizer_kwargs = {}