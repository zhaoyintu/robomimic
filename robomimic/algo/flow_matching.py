"""
Flow Matching algorithm for continuous control tasks.
Based on "Flow Matching for Generative Modeling" by Lipman et al.
"""
import numpy as np
from collections import deque, OrderedDict
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F

import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.models.obs_nets as ObsNets
from robomimic.algo import PolicyAlgo, register_algo_factory_func, ValueAlgo


class TimeEmbedding(nn.Module):
    """Simple time embedding for flow matching."""
    def __init__(self, embed_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
        )
    
    def forward(self, timesteps):
        """Create sinusoidal time embeddings."""
        timesteps = timesteps.float()
        half_dim = self.embed_dim // 2
        
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        
        return self.mlp(emb)


class FlowMatching(PolicyAlgo):
    """
    Flow Matching algorithm implementation for robomimic.
    
    Flow Matching learns a continuous normalizing flow from noise to data,
    providing faster inference than diffusion models.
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
        
        super(FlowMatching, self).__init__(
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
        Create networks for flow matching, following diffusion policy pattern.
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
        
        # create velocity prediction network (simple MLP)
        input_dim = (
            self.ac_dim * self.prediction_horizon +  # actions
            obs_dim * self.observation_horizon +     # observations  
            256                                       # time embedding
        )
        
        # simple MLP for velocity prediction
        velocity_net = nn.Sequential(
            nn.Linear(input_dim, self.algo_config.actor_layer_dims[0]),
            nn.ReLU(),
            nn.Linear(self.algo_config.actor_layer_dims[0], self.algo_config.actor_layer_dims[1]),
            nn.ReLU(), 
            nn.Linear(self.algo_config.actor_layer_dims[1], self.algo_config.actor_layer_dims[2]),
            nn.ReLU(),
            nn.Linear(self.algo_config.actor_layer_dims[2], self.ac_dim * self.prediction_horizon)
        )
        
        # time embedding network
        time_embedding_net = TimeEmbedding(256)
        
        # create network structure like diffusion policy
        self.nets = nn.ModuleDict({
            "policy": nn.ModuleDict({
                "obs_encoder": obs_encoder,
                "velocity_net": velocity_net,
                "time_embedding": time_embedding_net
            })
        })
        
        self.nets = self.nets.float().to(self.device)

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
        # we don't require strict [-1,1] like diffusion policy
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
            info = super(FlowMatching, self).train_on_batch(batch, epoch, validate=validate)
            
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
        
        # For observation encoding, we need to handle the temporal stacking properly
        # The encoder expects observations from a single timestep, but we have observation_horizon timesteps
        # We'll encode each timestep separately and concatenate the features
        
        all_obs_feats = []
        for t_idx in range(self.observation_horizon):
            obs_dict_t = {}
            for k in batch["obs"]:
                # Extract observation at timestep t_idx
                obs_t = batch["obs"][k][:, t_idx].to(self.device).float()
                obs_dict_t[k] = obs_t
            
            # Encode this timestep's observations
            obs_feats_t = self.nets["policy"]["obs_encoder"](obs=obs_dict_t)
            all_obs_feats.append(obs_feats_t)
        
        # Concatenate features from all timesteps
        obs_feats = torch.cat(all_obs_feats, dim=-1)  # [B, obs_dim * observation_horizon]
        
        # create time embeddings
        time_emb = self.nets["policy"]["time_embedding"](t)  # [B, 256]
        
        # flatten actions and observations for processing - ensure float32
        actions_flat = x_t.view(bz, -1).float()  # [B, T*A]
        obs_flat = obs_feats.view(bz, -1).float()  # [B, obs_features * observation_horizon] 
        time_emb = time_emb.float()  # ensure time embedding is float32
        
        # concatenate features: [actions, observations, time]
        features = torch.cat([actions_flat, obs_flat, time_emb], dim=-1)  # [B, input_dim]
        
        # predict velocity with the velocity network
        pred_velocity_flat = self.nets["policy"]["velocity_net"](features)  # [B, T*A]
        
        # reshape to action sequence
        pred_velocity = pred_velocity_flat.view(bz, self.prediction_horizon, self.ac_dim)
        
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
        Internal helper function for BC algo class. Compute forward pass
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
        loss_log = super(FlowMatching, self).log_info(info)
        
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
        
        # Process observation queue - each element in queue is a dict of observations at that timestep
        all_obs_feats = []
        for t_idx in range(self.observation_horizon):
            obs_dict_t = {}
            # Get observation at this timestep from the queue
            obs_at_t = obs_queue[t_idx]
            
            # Filter and prepare observations for this timestep
            for k in self.obs_shapes:
                if k in obs_at_t:
                    obs_dict_t[k] = obs_at_t[k].to(self.device).float()
            
            # Encode this timestep's observations
            obs_feats_t = self.nets["policy"]["obs_encoder"](obs=obs_dict_t)
            all_obs_feats.append(obs_feats_t)
        
        # Concatenate features from all timesteps
        obs_feats = torch.cat(all_obs_feats, dim=-1)  # [B, obs_dim * observation_horizon]
        obs_flat = obs_feats.view(batch_size, -1)
        
        # Euler integration: x_{t+dt} = x_t + dt * v_θ(x_t, t)
        for step in range(self.num_inference_steps):
            t = step * dt
            t_tensor = torch.full((batch_size,), t, device=self.device)
            
            with torch.no_grad():
                # create time embeddings
                time_emb = self.nets["policy"]["time_embedding"](t_tensor).float()  # [B, 256]
                
                # flatten actions for processing
                actions_flat = x_t.view(batch_size, -1).float()  # [B, T*A]
                
                # concatenate features: [actions, observations, time]
                features = torch.cat([actions_flat, obs_flat, time_emb], dim=-1)  # [B, input_dim]
                
                # predict velocity
                velocity_flat = self.nets["policy"]["velocity_net"](features)  # [B, T*A]
                
                # reshape to action sequence
                velocity = velocity_flat.view(batch_size, self.prediction_horizon, self.ac_dim)
                
            x_t = x_t + dt * velocity
            
        return x_t

    def reset(self):
        """
        Reset the action queue, observation queue, and any other stateful components.
        """
        super(FlowMatching, self).reset()
        self.action_queue.clear()
        self.obs_queue = deque(maxlen=self.observation_horizon)


@register_algo_factory_func("flow_matching")
def algo_config_to_class(algo_config):
    """
    Maps algo config to the BC algo class to instantiate, along with additional algo kwargs.

    Args:
        algo_config (Config instance): algo config

    Returns:
        algo_class: subclass of Algo
        algo_kwargs (dict): dictionary of additional kwargs to pass to algorithm
    """
    return FlowMatching, {}