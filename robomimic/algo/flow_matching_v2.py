"""
Flow Matching V2 algorithm for continuous control tasks.
RTC-inspired architecture with PyTorch implementation.

Key improvements over v1:
- RTC-inspired input processing (per-timestep obs+action concatenation)
- MLPMixer-like architecture with cross-attention
- AdaLN-style time conditioning  
- More sophisticated time embedding
"""
import numpy as np
from collections import deque, OrderedDict
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.models.obs_nets as ObsNets
from robomimic.algo import PolicyAlgo, register_algo_factory_func


def posemb_sincos_1d(pos, embedding_dim, min_period=1e-4, max_period=1e4, device='cuda'):
    """
    RTC-inspired positional embedding with configurable frequency range.
    
    Args:
        pos (torch.Tensor): positions [B]
        embedding_dim (int): embedding dimension (must be even)
        min_period (float): minimum period for sinusoidal encoding
        max_period (float): maximum period for sinusoidal encoding
        device (str): device for computation
    
    Returns:
        torch.Tensor: sinusoidal embeddings [B, embedding_dim]
    """
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")
    
    # Create frequency schedule (more flexible than standard implementation)
    fraction = torch.linspace(0.0, 1.0, embedding_dim // 2, device=device)
    period = min_period * (max_period / min_period) ** fraction
    
    # Compute sinusoidal inputs
    sinusoid_input = pos[:, None] * (1.0 / period * 2 * np.pi)
    
    # Return concatenated sin and cos
    return torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=-1)


class TimeEmbedding(nn.Module):
    """RTC-inspired time embedding with configurable frequency range."""
    
    def __init__(self, embed_dim=256, min_period=1e-4, max_period=1e4):
        super().__init__()
        self.embed_dim = embed_dim
        self.min_period = min_period
        self.max_period = max_period
        
        # Simpler MLP compared to v1 (following RTC philosophy)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
        )
    
    def forward(self, timesteps):
        """
        Create sinusoidal time embeddings with configurable frequency range.
        
        Args:
            timesteps (torch.Tensor): timesteps [B]
            
        Returns:
            torch.Tensor: time embeddings [B, embed_dim]
        """
        emb = posemb_sincos_1d(
            timesteps.float(), 
            self.embed_dim,
            self.min_period, 
            self.max_period, 
            device=timesteps.device
        )
        return self.mlp(emb)


class MLPMixerBlock(nn.Module):
    """
    RTC-inspired MLPMixer block with AdaLN conditioning.
    
    Key features:
    - Token mixing across time dimension
    - Channel mixing across feature dimension  
    - AdaLN time conditioning with scale, shift, and gate
    """
    
    def __init__(self, token_dim, token_hidden_dim, channel_dim, channel_hidden_dim):
        super().__init__()
        
        # Token mixing (across time dimension)
        self.token_mix_in = nn.Linear(token_dim, token_hidden_dim, bias=False)
        self.token_mix_out = nn.Linear(token_hidden_dim, token_dim, bias=False)
        
        # Channel mixing (across feature dimension)
        self.channel_mix_in = nn.Linear(channel_dim, channel_hidden_dim, bias=False)
        self.channel_mix_out = nn.Linear(channel_hidden_dim, channel_dim, bias=False)
        
        # Layer normalization
        self.norm_1 = nn.LayerNorm(channel_dim, elementwise_affine=False)
        self.norm_2 = nn.LayerNorm(channel_dim, elementwise_affine=False)
        
        # AdaLN conditioning (3 parameters: scale, shift, gate)
        self.adaln_1 = nn.Linear(channel_dim, 3 * channel_dim)
        self.adaln_2 = nn.Linear(channel_dim, 3 * channel_dim)
        
        # Initialize AdaLN to identity
        nn.init.zeros_(self.adaln_1.weight)
        nn.init.zeros_(self.adaln_1.bias)
        nn.init.zeros_(self.adaln_2.weight)
        nn.init.zeros_(self.adaln_2.bias)
    
    def forward(self, x, adaln_cond):
        """
        Forward pass with AdaLN conditioning.
        
        Args:
            x (torch.Tensor): input [B, T, C]
            adaln_cond (torch.Tensor): time conditioning [B, C]
            
        Returns:
            torch.Tensor: output [B, T, C]
        """
        # Get AdaLN parameters
        scale_1, shift_1, gate_1 = self.adaln_1(adaln_cond).chunk(3, dim=-1)  # [B, C]
        scale_2, shift_2, gate_2 = self.adaln_2(adaln_cond).chunk(3, dim=-1)  # [B, C]
        
        # Add singleton dimension for broadcasting: [B, C] -> [B, 1, C]
        scale_1, shift_1, gate_1 = scale_1[:, None], shift_1[:, None], gate_1[:, None]
        scale_2, shift_2, gate_2 = scale_2[:, None], shift_2[:, None], gate_2[:, None]
        
        # Token mixing with AdaLN
        residual = x
        x = self.norm_1(x) * (1 + scale_1) + shift_1  # Modulated normalization
        x = x.transpose(-2, -1)  # [B, T, C] -> [B, C, T] for token mixing
        x = self.token_mix_in(x)
        x = F.gelu(x)
        x = self.token_mix_out(x)
        x = x.transpose(-2, -1)  # [B, C, T] -> [B, T, C]
        x = residual + gate_1 * x  # Gated residual connection
        
        # Channel mixing with AdaLN
        residual = x
        x = self.norm_2(x) * (1 + scale_2) + shift_2  # Modulated normalization
        x = self.channel_mix_in(x)
        x = F.gelu(x)
        x = self.channel_mix_out(x)
        x = residual + gate_2 * x  # Gated residual connection
        
        return x


class FlowMatchingV2(PolicyAlgo):
    """
    Flow Matching V2 with RTC-inspired architecture.
    
    Key improvements:
    - RTC-style input processing (obs repeated to each timestep)
    - MLPMixer architecture with cross-temporal attention  
    - AdaLN time conditioning throughout the network
    - More sophisticated time embedding with configurable frequencies
    """
    
    def __init__(self, algo_config, obs_config, global_config, obs_key_shapes, ac_dim, device):
        """
        Args:
            algo_config (Config): algorithm-specific configuration
            obs_config (Config): observation configuration  
            global_config (Config): global configuration
            obs_key_shapes (OrderedDict): dictionary that maps observation keys to shapes
            ac_dim (int): dimension of action space
            device: torch device
        """
        # horizon parameters (must be set BEFORE calling super().__init__)
        self.observation_horizon = algo_config.horizon.observation_horizon
        self.action_horizon = algo_config.horizon.action_horizon 
        self.prediction_horizon = algo_config.horizon.prediction_horizon
        self.num_inference_steps = algo_config.num_inference_steps
        
        super(FlowMatchingV2, self).__init__(
            algo_config=algo_config,
            obs_config=obs_config, 
            global_config=global_config,
            obs_key_shapes=obs_key_shapes,
            ac_dim=ac_dim,
            device=device,
        )
        
        # action chunking for temporal consistency
        self.action_queue = deque(maxlen=self.action_horizon)
        # observation history for temporal consistency during rollout
        self.obs_queue = deque(maxlen=self.observation_horizon)
        
    def _create_networks(self):
        """
        Create networks with RTC-inspired architecture.
        """
        # set up observation group shapes for encoder
        observation_group_shapes = OrderedDict()
        observation_group_shapes["obs"] = OrderedDict(self.obs_shapes)
        encoder_kwargs = ObsUtils.obs_encoder_kwargs_from_config(self.obs_config.encoder)
        
        # create observation encoder
        obs_encoder = ObsNets.ObservationGroupEncoder(
            observation_group_shapes=observation_group_shapes,
            encoder_kwargs=encoder_kwargs,
        )
        obs_dim = obs_encoder.output_shape()[0]
        
        # Network dimensions following RTC design
        channel_dim = getattr(self.algo_config, 'channel_dim', 256)
        channel_hidden_dim = getattr(self.algo_config, 'channel_hidden_dim', 512)  
        token_hidden_dim = getattr(self.algo_config, 'token_hidden_dim', 64)
        num_layers = getattr(self.algo_config, 'num_layers', 4)
        
        # RTC-style input projection: (action_dim + obs_dim) -> channel_dim
        # Unlike v1 which concatenates all features, we process action+obs per timestep
        input_proj = nn.Linear(self.ac_dim + obs_dim * self.observation_horizon, channel_dim)
        
        # MLPMixer stack (RTC-inspired)
        mixer_layers = nn.ModuleList([
            MLPMixerBlock(
                token_dim=self.prediction_horizon,
                token_hidden_dim=token_hidden_dim, 
                channel_dim=channel_dim,
                channel_hidden_dim=channel_hidden_dim
            )
            for _ in range(num_layers)
        ])
        
        # Time embedding with configurable frequency range
        time_embedding = TimeEmbedding(
            embed_dim=channel_dim,
            min_period=getattr(self.algo_config, 'time_min_period', 4e-3),
            max_period=getattr(self.algo_config, 'time_max_period', 4.0)
        )
        
        # Final processing with AdaLN
        final_norm = nn.LayerNorm(channel_dim, elementwise_affine=False)
        final_adaln = nn.Linear(channel_dim, 2 * channel_dim)
        nn.init.zeros_(final_adaln.weight)
        nn.init.zeros_(final_adaln.bias)
        
        # Output projection
        output_proj = nn.Linear(channel_dim, self.ac_dim)
        
        # create network structure
        self.nets = nn.ModuleDict({
            "policy": nn.ModuleDict({
                "obs_encoder": obs_encoder,
                "input_proj": input_proj,
                "mixer_layers": mixer_layers,
                "time_embedding": time_embedding,
                "final_norm": final_norm,
                "final_adaln": final_adaln,
                "output_proj": output_proj,
            })
        })
        
        self.nets = self.nets.float().to(self.device)

    def _forward_policy(self, obs, x_t, time):
        """
        Forward pass through the policy network.
        
        Args:
            obs (torch.Tensor): observations [B, obs_dim * observation_horizon]
            x_t (torch.Tensor): noisy actions [B, T, A]  
            time (torch.Tensor): time steps [B]
            
        Returns:
            torch.Tensor: predicted velocity [B, T, A]
        """
        batch_size = x_t.shape[0]
        
        # Create time embeddings
        time_emb = self.nets["policy"]["time_embedding"](time)  # [B, channel_dim]
        
        # RTC-style input processing: repeat obs to each timestep, concat with actions
        # obs: [B, obs_dim * obs_horizon] -> [B, T, obs_dim * obs_horizon]  
        obs_repeated = einops.repeat(obs, "b e -> b t e", t=self.prediction_horizon)
        
        # Concatenate actions and observations per timestep
        # x_t: [B, T, A], obs_repeated: [B, T, obs_dim * obs_horizon]
        # -> x: [B, T, A + obs_dim * obs_horizon]
        x = torch.cat([x_t, obs_repeated], dim=-1)
        
        # Input projection: [B, T, A + obs_dim * obs_horizon] -> [B, T, channel_dim]
        x = self.nets["policy"]["input_proj"](x)
        
        # Apply MLPMixer layers with time conditioning
        for mixer_layer in self.nets["policy"]["mixer_layers"]:
            x = mixer_layer(x, time_emb)  # [B, T, channel_dim]
        
        # Final processing with AdaLN
        scale, shift = self.nets["policy"]["final_adaln"](time_emb).chunk(2, dim=-1)  # [B, channel_dim]
        scale, shift = scale[:, None], shift[:, None]  # [B, 1, channel_dim]
        
        x = self.nets["policy"]["final_norm"](x) * (1 + scale) + shift
        
        # Output projection: [B, T, channel_dim] -> [B, T, A]
        x = self.nets["policy"]["output_proj"](x)
        
        return x

    def process_batch_for_training(self, batch):
        """
        Processes input batch from a data loader to filter out
        relevant information and prepare the batch for training.

        Args:
            batch (dict): dictionary with torch.Tensors sampled
                from a data loader

        Returns:
            input_batch (dict): processed and filtered batch that
                will be used for training
        """
        input_batch = dict()
        
        # Use observation_horizon for observation sequence length
        input_batch["obs"] = {k: batch["obs"][k][:, :self.observation_horizon] for k in batch["obs"]}
        input_batch["goal_obs"] = batch.get("goal_obs", None)

        # Use prediction_horizon for action sequences during training
        input_batch["actions"] = batch["actions"][:, :self.prediction_horizon]
        
        # actions should be normalized to a reasonable range for flow matching
        actions = input_batch["actions"]
        if torch.any(torch.isnan(actions)) or torch.any(torch.isinf(actions)):
            raise ValueError("Actions contain NaN or Inf values!")
            
        return input_batch

    def train_on_batch(self, batch, epoch, validate=False):
        """
        Training on a single batch of data.

        Args:
            batch (dict): dictionary with torch.Tensors sampled
                from a data loader and filtered by @process_batch_for_training

            epoch (int): epoch number - required by some Algos that need
                to perform staged training and early stopping

            validate (bool): if True, don't perform any learning updates.

        Returns:
            info (dict): dictionary of relevant inputs, outputs, and losses
                that might be relevant for logging
        """
        with TorchUtils.maybe_no_grad(no_grad=validate):
            info = super(FlowMatchingV2, self).train_on_batch(batch, epoch, validate=validate)
            
            # forward pass
            predictions = self._forward_training(batch)
            
            # compute losses
            losses = self._compute_losses(predictions, batch)
            
            # optionally take training step
            if not validate:
                step_info = self._train_step(losses)
                info.update(step_info)
            
            # store losses
            info["losses"] = losses
            
        return info

    def _compute_losses(self, predictions, batch):
        """
        Helper function for computing losses for flow matching.

        Args:
            predictions (dict): dictionary containing network outputs, from @_forward_training
            batch (dict): dictionary with torch.Tensors sampled
                from a data loader and filtered by @process_batch_for_training

        Returns:
            losses (dict): dictionary of losses computed over the batch
        """
        losses = OrderedDict()
        
        # sample random timesteps
        bz = batch["actions"].shape[0]
        t = torch.rand(bz, device=self.device)
        
        # ensure actions are on the correct device and float32
        actions = batch["actions"].to(self.device).float()
        
        # sample noise 
        noise = torch.randn_like(actions)
        
        # linear interpolation: x_t = (1-t) * noise + t * action
        t_expand = t.view(-1, 1, 1)  # [B, 1, 1] for broadcasting
        x_t = (1 - t_expand) * noise + t_expand * actions
        
        # target velocity: u_t = action - noise
        u_t = actions - noise
        
        # Encode observations and concatenate across observation_horizon
        all_obs_feats = []
        for t_idx in range(self.observation_horizon):
            obs_dict_t = {}
            for k in batch["obs"]:
                obs_t = batch["obs"][k][:, t_idx].to(self.device).float()
                obs_dict_t[k] = obs_t
            
            obs_feats_t = self.nets["policy"]["obs_encoder"](obs=obs_dict_t)
            all_obs_feats.append(obs_feats_t)
        
        # Concatenate features from all timesteps: [B, obs_dim * observation_horizon]
        obs_feats = torch.cat(all_obs_feats, dim=-1)
        
        # Forward pass through policy
        pred_velocity = self._forward_policy(obs_feats, x_t, t)
        
        # flow matching loss: ||v_θ(x_t, t) - u_t||²
        flow_loss = F.mse_loss(pred_velocity, u_t)
        
        losses["flow_loss"] = flow_loss
        losses["action_loss"] = flow_loss  # for compatibility with other algos
        
        return losses

    def _train_step(self, losses):
        """
        Internal helper function for FlowMatching algo class. Perform backpropagation on the
        loss tensors in @losses to update networks.

        Args:
            losses (dict): dictionary of losses computed over the batch, from @_compute_losses
        """
        # gradient step
        info = OrderedDict()
        policy_grad_norms = TorchUtils.backprop_for_loss(
            net=self.nets["policy"],
            optim=self.optimizers["policy"],
            loss=losses["action_loss"],
            max_grad_norm=self.global_config.train.max_grad_norm,
        )
        info["policy_grad_norms"] = policy_grad_norms
        return info

    def _forward_training(self, batch):
        """
        Internal helper function for FlowMatching algo class. Compute forward pass
        and return network outputs in @predictions dict.

        Args:
            batch (dict): dictionary with torch.Tensors sampled
                from a data loader and filtered by @process_batch_for_training

        Returns:
            predictions (dict): dictionary containing network outputs
        """
        predictions = OrderedDict()
        
        # we don't need to return predictions for flow matching during training
        # loss computation is handled in _compute_losses
        
        return predictions

    def log_info(self, info):
        """
        Process info dictionary from @train_on_batch to summarize
        information to pass to tensorboard for logging.

        Args:
            info (dict): dictionary of info

        Returns:
            loss_log (dict): name -> summary statistic
        """
        loss_log = super(FlowMatchingV2, self).log_info(info)
        
        # extract losses from the standard losses dict
        if "losses" in info:
            if "flow_loss" in info["losses"]:
                loss_log["Flow_Loss"] = info["losses"]["flow_loss"].item()
            if "action_loss" in info["losses"]:
                loss_log["Action_Loss"] = info["losses"]["action_loss"].item()
            
        return loss_log

    def get_action(self, obs_dict, goal_dict=None):
        """
        Get policy action outputs with ODE solving for flow matching.

        Args:
            obs_dict (dict): current observation
            goal_dict (dict): (optional) goal

        Returns:
            action (torch.Tensor): action tensor
        """
        assert not self.nets.training
        
        # update observation queue with current observation
        self.obs_queue.append(obs_dict)
        
        # if observation queue is not full, pad with the first observation
        if len(self.obs_queue) < self.observation_horizon:
            # For first few steps, repeat the first observation to fill the queue
            obs_to_repeat = self.obs_queue[0]
            while len(self.obs_queue) < self.observation_horizon:
                self.obs_queue.appendleft(obs_to_repeat)
        
        # use action chunking for temporal consistency
        if len(self.action_queue) == 0:
            # generate new action chunk using ODE solver with observation history
            action_chunk = self._solve_ode(self.obs_queue, goal_dict)
            # add actions to queue (only up to action_horizon for execution)
            for i in range(min(self.action_horizon, action_chunk.shape[1])):
                if len(self.action_queue) < self.action_horizon:
                    self.action_queue.append(action_chunk[:, i])
        
        # return next action from queue
        if len(self.action_queue) > 0:
            return self.action_queue.popleft()
        else:
            # fallback: generate single action
            return self._solve_ode(self.obs_queue, goal_dict)[:, 0]

    def _solve_ode(self, obs_queue, goal_dict=None):
        """
        Solve ODE using Euler method to generate actions from noise.
        
        Args:
            obs_queue (deque): queue of observations with history
            goal_dict (dict): goals (optional)
            
        Returns:
            actions (torch.Tensor): generated action sequence [B, T, A]
        """
        # Get batch size from the most recent observation
        batch_size = list(obs_queue[-1].values())[0].shape[0]
        
        # start from random noise
        x_t = torch.randn(
            batch_size, self.prediction_horizon, self.ac_dim, 
            device=self.device, dtype=torch.float32
        )
        
        dt = 1.0 / self.num_inference_steps
        
        # Process observation queue - encode and concatenate observations
        all_obs_feats = []
        for t_idx in range(self.observation_horizon):
            obs_dict_t = {}
            obs_at_t = obs_queue[t_idx]
            
            for k in self.obs_shapes:
                if k in obs_at_t:
                    obs_dict_t[k] = obs_at_t[k].to(self.device).float()
            
            obs_feats_t = self.nets["policy"]["obs_encoder"](obs=obs_dict_t)
            all_obs_feats.append(obs_feats_t)
        
        # Concatenate features: [B, obs_dim * observation_horizon]
        obs_feats = torch.cat(all_obs_feats, dim=-1)
        
        # Euler integration: x_{t+dt} = x_t + dt * v_θ(x_t, t)
        for step in range(self.num_inference_steps):
            t = step * dt
            t_tensor = torch.full((batch_size,), t, device=self.device)
            
            with torch.no_grad():
                # predict velocity using the policy network
                velocity = self._forward_policy(obs_feats, x_t, t_tensor)
                
            x_t = x_t + dt * velocity
            
        return x_t

    def reset(self):
        """
        Reset the action queue, observation queue, and any other stateful components.
        """
        super(FlowMatchingV2, self).reset()
        self.action_queue.clear()
        self.obs_queue = deque(maxlen=self.observation_horizon)


@register_algo_factory_func("flow_matching_v2")
def algo_config_to_class(algo_config):
    """
    Maps algo config to the FlowMatching V2 algo class to instantiate, along with additional algo kwargs.

    Args:
        algo_config (Config instance): algo config

    Returns:
        algo_class: subclass of Algo
        algo_kwargs (dict): dictionary of additional kwargs to pass to algorithm
    """
    return FlowMatchingV2, {}