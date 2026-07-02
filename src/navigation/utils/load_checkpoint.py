import os
import functools
from datetime import datetime
from pathlib import Path
from typing import Tuple, Callable, Any, Dict, Optional
import json

import jax
import jax.numpy as jp

import optax
from brax.training.agents.ppo import train as ppo
from brax.training.agents.ppo import networks as ppo_networks
from brax.envs.base import Env

from orbax import checkpoint as ocp
from ml_collections import config_dict
from mujoco_playground import wrapper, locomotion

import navigation.envs
from navigation.networks.policy_network import PolicyNetwork
from navigation.networks.student_policy_network import StudentPolicyNetwork, TrajectoryPolicyNetwork, LIDARAttentionTrajectoryNetwork, LIDARAttentionControlNetwork
from navigation.networks.actor_networks import GaussianActor, LIDARAttentionGaussianActor
from navigation.imitation.forest.trajectory_to_velocity_wrapper import (
    trajectory_to_velocity_jit,
    safe_trajectory_to_velocity_jit,
    extract_robot_state_from_env
)

EPSILON = 1e-6  # Small constant to avoid division by zero

def load_checkpoint(checkpoint: str, batched_fn=False, policy_type="velocity", trajectory_config=None, pil_mode=False) -> Any:
    """
    Load pretrained policy.

    Args:
        checkpoint: Absolute path to the policy checkpoint.
        pil_mode: If True, apply action scaling for PIL/BC checkpoints (vx→[0,1.5], vy→[-0.6,0.6], vyaw→[-1.2,1.2])
        batched_fn: Whether to return batched function.
        policy_type: "velocity" for direct velocity commands, "trajectory" for waypoint prediction.
        trajectory_config: Configuration for trajectory policies (horizon, scale, etc.).
    """
    print(f"Loading policy from: {checkpoint}")

    checkpointer = ocp.PyTreeCheckpointer()
    try:
        checkpoint_data = checkpointer.restore(checkpoint)
    except ValueError as e:
        msg = f"Error loading checkpoint: {e}.\n"
        msg += "Please ensure you're loading the checkpoint with the same GPU on which it was trained."
        raise ValueError(msg)
    # Extract components - handle both old and new checkpoint formats
    is_iql_checkpoint = False  # Flag to handle IQL-specific loading
    
    if isinstance(checkpoint_data, dict) and 'params' in checkpoint_data:
        # New format: {'params': ..., 'optimizer_state': ..., 'step': ...}
        network_params = checkpoint_data['params']
        policy_params = {'params': network_params}
        
        # Create dummy normalizer params (BC models don't use normalization)
        # We'll determine the correct state size after finding the network structure
        normalizer_params = None
    elif isinstance(checkpoint_data, dict) and 'policy_params' in checkpoint_data:
        # IQL format: {'policy_params': ..., 'q_params': ..., 'v_params': ..., etc.}
        network_params = checkpoint_data['policy_params']
        policy_params = {'params': network_params}
        
        # Create dummy normalizer params (IQL models don't use normalization)
        normalizer_params = None
        
        # For IQL checkpoints, we need to handle the parameter structure differently
        # since they come from Brax/PPO networks, not our custom PolicyNetwork
        is_iql_checkpoint = True
    else:
        # Old format: [normalizer_params, policy_params]
        normalizer_params = checkpoint_data[0] # contains statistics computed during training to normalize observations.
        policy_params = checkpoint_data[1]
    
    # Navigate to the actual network parameters
    params = policy_params['params']
    if 'params' in params:
        # Double nested structure: policy_params['params']['params']
        params = params['params']

    # Check for LIDAR Attention architecture FIRST by looking at checkpoint metadata
    # This affects how we parse the layer structure
    checkpoint_path = Path(checkpoint)
    best_info_path = checkpoint_path / "best_info.json"
    architecture_type = "mlp"  # Default
    checkpoint_info = {}

    if best_info_path.exists():
        try:
            with open(best_info_path, 'r') as f:
                checkpoint_info = json.load(f)
            architecture_type = checkpoint_info.get('architecture_type', 'mlp')
            print(f"  Architecture type from metadata: {architecture_type}")
        except Exception as e:
            print(f"  Warning: Could not read best_info.json: {e}")

    # IQL checkpoints embed their architecture in the orbax 'config' dict (saved by the
    # offline-RL trainer). For metadata-less step_* checkpoints (no best_info.json — common
    # for mixed-quality / seed-unstable IQL runs, e.g. the k0_f21 anchor) this is the ONLY
    # architecture source; without it we silently build a plain MLP for a LIDAR-attention
    # actor. Mirror eval_offline_rl.load_iql_policy so evaluator.py loads these correctly.
    if is_iql_checkpoint and isinstance(checkpoint_data, dict):
        _emb_cfg = checkpoint_data.get('config') or {}
        if _emb_cfg:
            architecture_type = _emb_cfg.get('architecture_type', architecture_type)
            checkpoint_info.setdefault('architecture_type', architecture_type)
            if 'actor_hidden_sizes' in _emb_cfg:
                # the IQL actor's fusion/MLP widths == actor_hidden_sizes, NOT the
                # velocity-attention default (512,512,256,128).
                checkpoint_info.setdefault('fusion_hidden_sizes', list(_emb_cfg['actor_hidden_sizes']))
            for _k in ('lidar_hidden_size', 'num_attention_heads', 'use_layer_norm'):
                if _k in _emb_cfg:
                    checkpoint_info.setdefault(_k, _emb_cfg[_k])
            # action_history_dim: infer from the restored fusion_0 input width (192 = no
            # history, >192 = consumes the 9-dim action-history block). Robust for step_*
            # checkpoints that have no best_info.json.
            if 'action_history_dim' not in checkpoint_info:
                def _fusion_in(_tree):
                    if isinstance(_tree, dict):
                        for _k2, _v in _tree.items():
                            if 'fusion_0' in str(_k2) and isinstance(_v, dict) and 'kernel' in _v:
                                return _v['kernel'].shape[0]
                            _r = _fusion_in(_v)
                            if _r is not None:
                                return _r
                    return None
                _fin = _fusion_in(params)
                if _fin is not None and _fin > 192:
                    checkpoint_info['action_history_dim'] = 9
            print(f"  IQL embedded-config architecture: {architecture_type} "
                  f"(fusion={checkpoint_info.get('fusion_hidden_sizes')}, "
                  f"action_history_dim={checkpoint_info.get('action_history_dim', 0)})")

    # For trajectory policies with LIDAR Attention, skip standard layer parsing
    if policy_type == "trajectory" and architecture_type == "lidar_attention":
        # LIDAR Attention architecture has different layer names
        # Get architecture parameters from checkpoint info
        lidar_hidden_size = checkpoint_info.get('lidar_hidden_size', 64)
        num_attention_heads = checkpoint_info.get('num_attention_heads', 4)
        goal_hidden_sizes = tuple(checkpoint_info.get('goal_hidden_sizes', [64, 64]))
        fusion_hidden_sizes = tuple(checkpoint_info.get('fusion_hidden_sizes', [256, 128]))

        # Infer trajectory horizon from output layer
        if 'trajectory_out' in params:
            output_dim = params['trajectory_out']['kernel'].shape[1]
            inferred_horizon = output_dim // 2
        else:
            inferred_horizon = trajectory_config.get('trajectory_horizon', 10) if trajectory_config else 10

        # Infer goal_dim from the goal branch first layer (Dense_0) input size
        # Dense_0 may be at top level or nested under feature_extractor
        fe_params = params.get('feature_extractor', params)
        if 'Dense_0' in fe_params:
            goal_dim = fe_params['Dense_0']['kernel'].shape[0]
        elif 'Dense_0' in params:
            goal_dim = params['Dense_0']['kernel'].shape[0]
        else:
            goal_dim = checkpoint_info.get('obs_dim', 69) - 64  # Infer from obs_dim if available
            print(f"  Warning: Could not find Dense_0 in params, inferred goal_dim={goal_dim}")

        # Action history support
        action_history_dim = checkpoint_info.get('action_history_dim', 0)

        # State size = goal_dim + 64 LIDAR beams + action_history_dim
        num_lidar_beams = 64
        state_size = goal_dim + num_lidar_beams + action_history_dim

        if normalizer_params is None:
            normalizer_params = {
                'mean': {'state': jp.zeros(state_size)},
                'std': {'state': jp.ones(state_size)}
            }

        policy_network = LIDARAttentionTrajectoryNetwork(
            goal_dim=goal_dim,
            num_lidar_beams=num_lidar_beams,
            goal_hidden_sizes=goal_hidden_sizes,
            lidar_hidden_size=lidar_hidden_size,
            num_attention_heads=num_attention_heads,
            fusion_hidden_sizes=fusion_hidden_sizes,
            trajectory_horizon=inferred_horizon,
            trajectory_scale=trajectory_config.get('trajectory_scale', 5.0) if trajectory_config else 5.0,
            action_history_dim=action_history_dim,
        )
        print(f"  ✓ Created LIDAR Attention network (horizon={inferred_horizon}, goal_dim={goal_dim})")
        if action_history_dim > 0:
            print(f"    Action history: {action_history_dim}D (K={action_history_dim // 3})")

        # Skip to apply_fn creation
        dense_layers = []
        layer_sizes = []
    elif policy_type == "velocity" and architecture_type == "lidar_attention":
        # LIDAR Attention velocity policy (PIL Control Attention or IQL Attention)
        lidar_hidden_size = checkpoint_info.get('lidar_hidden_size', 64)
        num_attention_heads = checkpoint_info.get('num_attention_heads', 4)
        goal_hidden_sizes = tuple(checkpoint_info.get('goal_hidden_sizes', [64, 64]))
        fusion_hidden_sizes = tuple(checkpoint_info.get('fusion_hidden_sizes', [512, 512, 256, 128]))

        # Infer goal_dim from the goal branch first layer input size
        # Look inside feature_extractor params if present
        fe_params = params.get('feature_extractor', params)
        if 'Dense_0' in fe_params:
            goal_dim = fe_params['Dense_0']['kernel'].shape[0]
        else:
            goal_dim = checkpoint_info.get('obs_dim', 69) - 64  # Infer from obs_dim if available
            print(f"  Warning: Could not find Dense_0 in params, inferred goal_dim={goal_dim}")

        # Action history support
        action_history_dim = checkpoint_info.get('action_history_dim', 0)

        num_lidar_beams = 64
        # state_size is what the network's INTERNAL extractor reads.
        state_size = goal_dim + num_lidar_beams + action_history_dim

        # The runtime env may produce a wider obs than what the extractor
        # internally reads. For example V5 IQL Attention: env produces 75D
        # (2 goal + 64 lidar + 9 action_history) but the LIDARAttention
        # extractor only slices the first 66D. The normalizer must be sized
        # to match the runtime obs (otherwise `obs - mean` shape-mismatches).
        # Prefer checkpoint's obs_dim when present; fallback to state_size.
        normalizer_state_size = checkpoint_info.get('obs_dim', state_size)

        if normalizer_params is None:
            normalizer_params = {
                'mean': {'state': jp.zeros(normalizer_state_size)},
                'std': {'state': jp.ones(normalizer_state_size)}
            }

        if is_iql_checkpoint:
            # IQL Attention: LIDARAttentionGaussianActor
            policy_network = LIDARAttentionGaussianActor(
                goal_dim=goal_dim,
                num_lidar_beams=num_lidar_beams,
                goal_hidden_sizes=goal_hidden_sizes,
                lidar_hidden_size=lidar_hidden_size,
                num_attention_heads=num_attention_heads,
                fusion_hidden_sizes=fusion_hidden_sizes,
                action_size=3,
                normalize_pooling=False,  # Backward compat: old checkpoints used weighted sum
                action_history_dim=action_history_dim,  # 0 for old ckpts (history-ignored), k*3 for new
            )
            print(f"  ✓ Created LIDAR Attention IQL actor (goal_dim={goal_dim}, "
                  f"action_history_dim={action_history_dim}, normalize_pooling=False)")
        else:
            # PIL Control Attention: LIDARAttentionControlNetwork
            policy_network = LIDARAttentionControlNetwork(
                goal_dim=goal_dim,
                num_lidar_beams=num_lidar_beams,
                goal_hidden_sizes=goal_hidden_sizes,
                lidar_hidden_size=lidar_hidden_size,
                num_attention_heads=num_attention_heads,
                fusion_hidden_sizes=fusion_hidden_sizes,
                normalize_pooling=True,  # Fix: use weighted mean to prevent magnitude explosion
                action_history_dim=action_history_dim,
            )
            print(f"  ✓ Created LIDAR Attention control network (goal_dim={goal_dim}, normalize_pooling=True)")
            if action_history_dim > 0:
                print(f"    Action history: {action_history_dim}D (K={action_history_dim // 3})")

        dense_layers = []
        layer_sizes = []
    elif policy_type == "velocity" and architecture_type == "pointnet":
        # PointNet velocity/control policy
        from navigation.networks.student_policy_network import PointNetControlNetwork

        goal_dim = params.get('goal_0', {}).get('kernel', jp.zeros((2, 64))).shape[0]
        num_lidar_beams = 64
        state_size = goal_dim + num_lidar_beams

        pointnet_feature_dim = 128
        if 'pointnet_out' in params:
            pointnet_feature_dim = params['pointnet_out']['kernel'].shape[1]

        if normalizer_params is None:
            normalizer_params = {
                'mean': {'state': jp.zeros(state_size)},
                'std': {'state': jp.ones(state_size)}
            }

        policy_network = PointNetControlNetwork(
            goal_dim=goal_dim,
            action_size=3,
            pointnet_feature_dim=pointnet_feature_dim,
        )
        print(f"  ✓ Created PointNet control network (goal_dim={goal_dim}, feat_dim={pointnet_feature_dim})")

        dense_layers = []
        layer_sizes = []
    elif policy_type == "trajectory" and architecture_type in ("pointnet", "pointnet_attention", "density_pointnet", "circular_cnn", "histogram", "fourier", "multi_resolution", "goal_conditioned_pointnet"):
        # Custom LIDAR architecture (PointNet, Density-Aware PointNet, or Circular CNN)
        if architecture_type == "circular_cnn":
            from navigation.networks.student_policy_network import CircularCNNTrajectoryNetwork as CustomNetwork
        elif architecture_type == "pointnet_attention":
            from navigation.networks.student_policy_network import PointNetAttentionTrajectoryNetwork as CustomNetwork
        elif architecture_type == "fourier":
            from navigation.networks.student_policy_network import FourierLIDARTrajectoryNetwork as CustomNetwork
        elif architecture_type == "histogram":
            from navigation.networks.student_policy_network import HistogramTrajectoryNetwork as CustomNetwork
        elif architecture_type == "density_pointnet":
            from navigation.networks.student_policy_network import DensityAwarePointNetTrajectoryNetwork as CustomNetwork
        elif architecture_type == "multi_resolution":
            from navigation.networks.student_policy_network import MultiResolutionPointNetTrajectoryNetwork as CustomNetwork
        elif architecture_type == "goal_conditioned_pointnet":
            from navigation.networks.student_policy_network import GoalConditionedPointNetTrajectoryNetwork as CustomNetwork
        else:
            from navigation.networks.student_policy_network import PointNetTrajectoryNetwork as CustomNetwork

        # Infer trajectory horizon from output layer
        if 'trajectory_out' in params:
            output_dim = params['trajectory_out']['kernel'].shape[1]
            inferred_horizon = output_dim // 2
        else:
            inferred_horizon = trajectory_config.get('trajectory_horizon', 10) if trajectory_config else 10

        # Infer goal_dim from goal branch input
        goal_dim = params.get('goal_0', {}).get('kernel', jp.zeros((2, 64))).shape[0]
        num_lidar_beams = 64
        state_size = goal_dim + num_lidar_beams

        if normalizer_params is None:
            normalizer_params = {
                'mean': {'state': jp.zeros(state_size)},
                'std': {'state': jp.ones(state_size)}
            }

        # Infer pointnet_feature_dim from checkpoint params if available
        pointnet_feature_dim = 128  # default
        if 'pointnet_out' in params:
            pointnet_feature_dim = params['pointnet_out']['kernel'].shape[1]

        # Infer pointnet_hidden_sizes from checkpoint params
        pointnet_hidden_sizes = (64, 64)  # default
        pn_hidden_layers = sorted([k for k in params if k.startswith('pointnet_') and k != 'pointnet_out'])
        if pn_hidden_layers:
            pointnet_hidden_sizes = tuple(params[k]['kernel'].shape[1] for k in pn_hidden_layers)

        # Build kwargs — only pass pointnet_feature_dim if the network accepts it
        net_kwargs = dict(
            trajectory_horizon=inferred_horizon,
            trajectory_scale=trajectory_config.get('trajectory_scale', 5.0) if trajectory_config else 5.0,
            scale_outputs=True,
            goal_dim=goal_dim,
            num_lidar_beams=num_lidar_beams,
        )
        if architecture_type in ("pointnet", "pointnet_attention", "multi_resolution", "goal_conditioned_pointnet") and pointnet_feature_dim != 128:
            net_kwargs['pointnet_feature_dim'] = pointnet_feature_dim
        if pointnet_hidden_sizes != (64, 64) and architecture_type in ("pointnet", "multi_resolution", "goal_conditioned_pointnet"):
            net_kwargs['pointnet_hidden_sizes'] = pointnet_hidden_sizes
            print(f"  Detected non-default pointnet_hidden_sizes: {pointnet_hidden_sizes}")
        policy_network = CustomNetwork(**net_kwargs)
        print(f"  ✓ Created custom LIDAR network (horizon={inferred_horizon}, goal_dim={goal_dim}, feat_dim={pointnet_feature_dim})")

        dense_layers = []
        layer_sizes = []
    else:
        # Standard layer parsing for MLP architectures
        # Get the ordered list of dense layers from the params
        dense_layers = [k for k in params.keys() if k.startswith('hidden_') or k.startswith('Dense_')]

        if not dense_layers:
            # Fallback: try to find any layer-like keys
            all_keys = list(params.keys())
            raise ValueError(f"No dense layers found. Available keys: {all_keys}")

        dense_layers.sort(key=lambda x: int(x.split('_')[-1]))  # Sort by layer index

        # Get output size for each layer from kernel shape
        layer_sizes = []
        for layer_name in dense_layers:
            kernel = params[layer_name]['kernel']
            layer_sizes.append(kernel.shape[1])

        # Determine state size from first layer input size if normalizer_params is None
        if normalizer_params is None:
            first_layer = dense_layers[0]
            state_size = params[first_layer]['kernel'].shape[0]
            normalizer_params = {
                'mean': {'state': jp.zeros(state_size)},
                'std': {'state': jp.ones(state_size)}
            }

    mean = normalizer_params['mean']['state']

    if architecture_type in ("lidar_attention", "pointnet", "pointnet_attention", "density_pointnet", "circular_cnn", "histogram", "fourier", "multi_resolution", "goal_conditioned_pointnet"):
        # Network already created above for custom architecture variants, skip
        pass
    elif policy_type == "trajectory":
        # Create standard MLP trajectory policy network
        if trajectory_config is None:
            raise ValueError("trajectory_config required when policy_type='trajectory'")

        policy_network = TrajectoryPolicyNetwork(
            hidden_layer_sizes=tuple(layer_sizes[:-1]),  # Exclude output layer
            trajectory_horizon=trajectory_config.get('trajectory_horizon', 10),
            scale_outputs=True,
            trajectory_scale=trajectory_config.get('trajectory_scale', 5.0)
        )
        print(f"  ✓ Created MLP trajectory network (horizon={trajectory_config.get('trajectory_horizon', 10)})")
    else:
        # Create velocity policy network
        if is_iql_checkpoint:
            # For IQL checkpoints, we need to determine action_size first
            # This will be calculated later after we extract it from parameters
            pass  # Network creation will happen after action_size is determined
        else:
            # For PIL/BC checkpoints, use the original PolicyNetwork
            # Action scaling is applied in the apply function
            policy_network = PolicyNetwork(layer_sizes=layer_sizes, dense_layers=dense_layers)
    
    # Extract output size from the last layer's kernel shape
    # Skip for LIDAR Attention policies (network already created with correct action_size)
    if architecture_type in ("lidar_attention", "pointnet", "pointnet_attention", "density_pointnet", "circular_cnn", "histogram", "fourier", "multi_resolution", "goal_conditioned_pointnet"):
        action_size = 3
        output_size = 3 if policy_type == "velocity" else 20
    elif is_iql_checkpoint:
        # For IQL checkpoints, infer action size from the policy network parameters
        # Find the output layer in the policy parameters
        policy_params = network_params
        if 'params' in policy_params:
            policy_params = policy_params['params']

        # Look for output layer (usually the last Dense layer)
        output_layer_key = None
        for key in policy_params.keys():
            if 'Dense' in key or 'output' in key.lower():
                output_layer_key = key

        if output_layer_key and 'kernel' in policy_params[output_layer_key]:
            # IQL uses Gaussian policy with mean and log_std outputs
            output_size = policy_params[output_layer_key]['kernel'].shape[1]
            action_size = int(output_size / 2)  # Gaussian actor outputs 2 * action_size
        else:
            # Fallback to default
            print("Warning: Could not find output layer in IQL policy parameters. Using default action size of 3.")
            action_size = 3
            output_size = 6

        # Now create the IQL network with the correct action size
        if 'config' in checkpoint_data and 'actor_hidden_sizes' in checkpoint_data['config']:
            hidden_layer_sizes = tuple(checkpoint_data['config']['actor_hidden_sizes'])
        else:
            # Fallback: infer from parameter shapes
            hidden_layer_sizes = tuple(layer_sizes[:-1]) if layer_sizes else (256, 256)

        # Match eval_offline_rl.py exactly - hardcode action_size=3 and thread
        # use_layer_norm (from best_info or the embedded IQL config) so a LayerNorm-trained
        # MLP IQL actor isn't loaded into a no-LayerNorm module -> saturated output.
        policy_network = GaussianActor(
            hidden_layer_sizes=hidden_layer_sizes,
            action_size=3,  # Hardcode like eval_offline_rl.py
            use_layer_norm=bool(checkpoint_info.get('use_layer_norm', False)),
        )
    else:
        last_layer_name = dense_layers[-1]
        output_size = params[last_layer_name]['kernel'].shape[1]

        if pil_mode:
            # PIL/BC checkpoints use StudentPolicyNetwork which outputs exactly action_size values
            # (no mean + log_std pairs like PPO networks)
            action_size = output_size
        else:
            # NOTE: PPO policy network outputs both the mean and log standard deviation for each action,
            # so the output size is expected to be 2 * action_size.
            # The policy used ppo_networks.make_ppo_networks to make the
            # policy network. It defaulted to using a network with a normal tanh distribution
            action_size = int(output_size / 2)

    def apply_fn(_, obs, env_state=None):
            """Apply policy.

            The first argument '_' is required by the interface (e.g., for compatibility with JAX transformations),
            but is unused in this function.
            """
            # Normalize observations
            mean = normalizer_params['mean']['state']
            std = normalizer_params['std']['state']
            normalized_obs = (obs - mean) / (std + EPSILON)

            # Apply policy network
            network_output = policy_network.apply({'params': params}, normalized_obs)
            
            if policy_type == "trajectory":
                # Convert trajectory predictions to velocity commands
                if env_state is None:
                    raise ValueError("env_state required for trajectory policies")

                # Extract robot state from environment
                robot_pos, robot_vel, robot_heading = extract_robot_state_from_env(env_state)

                # Check if LIDAR safety is enabled (default: False to maintain backward compatibility)
                use_lidar_safety = trajectory_config.get('use_lidar_safety', False)
                safety_threshold = trajectory_config.get('safety_threshold', 0.7)

                if use_lidar_safety and obs.shape[-1] >= 69:
                    # Extract LIDAR from observation (indices 5:69 in 69D V2 observation)
                    lidar = obs[5:69]
                    actions = safe_trajectory_to_velocity_jit(
                        trajectory=network_output,
                        robot_pos=robot_pos,
                        robot_vel=robot_vel,
                        robot_heading=robot_heading,
                        lidar=lidar,
                        lookahead_index=trajectory_config.get('lookahead_index', 5),
                        max_speed=trajectory_config.get('max_speed', 0.75),
                        max_yaw_rate=trajectory_config.get('max_yaw_rate', 0.75),
                        goal_threshold=trajectory_config.get('goal_threshold', 0.5),
                        safety_threshold=safety_threshold,
                        min_alignment_factor=trajectory_config.get('min_alignment_factor', 0.3),
                    )
                else:
                    # Fallback to original (no safety check)
                    actions = trajectory_to_velocity_jit(
                        trajectory=network_output,
                        robot_pos=robot_pos,
                        robot_vel=robot_vel,
                        robot_heading=robot_heading,
                        lookahead_index=trajectory_config.get('lookahead_index', 5),
                        max_speed=trajectory_config.get('max_speed', 0.75),
                        max_yaw_rate=trajectory_config.get('max_yaw_rate', 0.75),
                        goal_threshold=trajectory_config.get('goal_threshold', 0.5),
                        min_alignment_factor=trajectory_config.get('min_alignment_factor', 0.3),
                    )
            else:
                if is_iql_checkpoint:
                    # For IQL: GaussianActor returns (mean, log_std), take mean
                    # No tanh needed as GaussianActor already applies it internally
                    mean, _ = network_output
                    actions = mean
                elif pil_mode and architecture_type == "lidar_attention":
                    # LIDARAttentionControlNetwork is used at both train and eval time
                    # and applies tanh + action scaling internally (scale_outputs=True),
                    # so pass the network output through directly.
                    #
                    # NOTE: For MLP PIL velocity, eval uses PolicyNetwork (NOT the
                    # StudentPolicyNetwork used at train time). PolicyNetwork outputs
                    # raw pre-activation logits — the else branch below applies
                    # tanh + scale here to reproduce the training-time StudentPolicyNetwork
                    # output (tanh(logits) * scales + offsets). Do not widen this
                    # pass-through to MLP without also replacing PolicyNetwork with
                    # StudentPolicyNetwork at load time.
                    actions = network_output
                else:
                    # For PIL/BC: Take only first N outputs (joint actions) and apply tanh
                    # Range of tanh is (-1, 1)
                    actions = jp.tanh(network_output[..., :action_size])

                    if pil_mode:
                        # Apply action scaling to match expert action ranges:
                        # vx: [-1, 1] → [0, 1.5]  (scale=0.75, offset=0.75)
                        # vy: [-1, 1] → [-0.6, 0.6]  (scale=0.6, offset=0.0)
                        # vyaw: [-1, 1] → [-1.2, 1.2]  (scale=1.2, offset=0.0)
                        scales = jp.array([0.75, 0.6, 1.2])
                        offsets = jp.array([0.75, 0.0, 0.0])
                        actions = actions * scales + offsets

            return actions

    if batched_fn:
        def apply_fn_batched(obs, keys, env_states=None):
            """Batched apply policy."""
            # Normalize observations
            mean = normalizer_params['mean']['state']
            std = normalizer_params['std']['state']
            normalized_obs = (obs - mean) / (std + EPSILON)

            # Apply policy network
            network_output = policy_network.apply({'params': params}, normalized_obs)

            if policy_type == "trajectory":
                # Convert trajectory predictions to velocity commands
                if env_states is None:
                    raise ValueError("env_states required for trajectory policies")

                # Check if LIDAR safety is enabled (default: False to maintain backward compatibility)
                use_lidar_safety = trajectory_config.get('use_lidar_safety', False)
                safety_threshold = trajectory_config.get('safety_threshold', 0.7)

                if use_lidar_safety:
                    # LIDAR safety mode: use 3-argument vmap with obs for LIDAR extraction
                    def convert_single_with_lidar(trajectory, env_state, single_obs):
                        robot_pos, robot_vel, robot_heading = extract_robot_state_from_env(env_state)
                        # Extract LIDAR from observation (indices 5:69 in 69D V2 observation)
                        lidar = single_obs[5:69]
                        return safe_trajectory_to_velocity_jit(
                            trajectory=trajectory,
                            robot_pos=robot_pos,
                            robot_vel=robot_vel,
                            robot_heading=robot_heading,
                            lidar=lidar,
                            lookahead_index=trajectory_config.get('lookahead_index', 5),
                            max_speed=trajectory_config.get('max_speed', 0.75),
                            max_yaw_rate=trajectory_config.get('max_yaw_rate', 0.75),
                            goal_threshold=trajectory_config.get('goal_threshold', 0.5),
                            safety_threshold=safety_threshold,
                            min_alignment_factor=trajectory_config.get('min_alignment_factor', 0.3),
                        )
                    actions = jax.vmap(convert_single_with_lidar)(network_output, env_states, obs)
                else:
                    # Original mode (pre-19609aa9): use 2-argument vmap without obs
                    def convert_single(trajectory, env_state):
                        robot_pos, robot_vel, robot_heading = extract_robot_state_from_env(env_state)
                        return trajectory_to_velocity_jit(
                            trajectory=trajectory,
                            robot_pos=robot_pos,
                            robot_vel=robot_vel,
                            robot_heading=robot_heading,
                            lookahead_index=trajectory_config.get('lookahead_index', 5),
                            max_speed=trajectory_config.get('max_speed', 0.75),
                            max_yaw_rate=trajectory_config.get('max_yaw_rate', 0.75),
                            goal_threshold=trajectory_config.get('goal_threshold', 0.5),
                            min_alignment_factor=trajectory_config.get('min_alignment_factor', 0.3),
                        )
                    actions = jax.vmap(convert_single)(network_output, env_states)
            else:
                if is_iql_checkpoint:
                    # For IQL: GaussianActor returns (mean, log_std), take mean
                    # No tanh needed as GaussianActor already applies it internally
                    mean, _ = network_output
                    actions = mean
                elif pil_mode and architecture_type == "lidar_attention":
                    # LIDARAttentionControlNetwork is used at both train and eval time
                    # and applies tanh + action scaling internally (scale_outputs=True),
                    # so pass the network output through directly.
                    #
                    # NOTE: For MLP PIL velocity, eval uses PolicyNetwork (NOT the
                    # StudentPolicyNetwork used at train time). PolicyNetwork outputs
                    # raw pre-activation logits — the else branch below applies
                    # tanh + scale here to reproduce the training-time StudentPolicyNetwork
                    # output (tanh(logits) * scales + offsets). Do not widen this
                    # pass-through to MLP without also replacing PolicyNetwork with
                    # StudentPolicyNetwork at load time.
                    actions = network_output
                else:
                    # For PIL/BC: Take only first N outputs (joint actions) and apply tanh
                    # Range of tanh is (-1, 1)
                    actions = jp.tanh(network_output[..., :action_size])

                    if pil_mode:
                        # Apply action scaling to match expert action ranges:
                        # vx: [-1, 1] → [0, 1.5]  (scale=0.75, offset=0.75)
                        # vy: [-1, 1] → [-0.6, 0.6]  (scale=0.6, offset=0.0)
                        # vyaw: [-1, 1] → [-1.2, 1.2]  (scale=1.2, offset=0.0)
                        scales = jp.array([0.75, 0.6, 1.2])
                        offsets = jp.array([0.75, 0.0, 0.0])
                        actions = actions * scales + offsets

            return actions

        apply_fn = apply_fn_batched
    
    if architecture_type == "lidar_attention":
        print(f"✓ Policy loaded successfully (LIDAR Attention architecture, {policy_type})")
    else:
        print(f"✓ Policy loaded successfully (layers: {layer_sizes})")
    # Return the corrected policy_params structure
    corrected_policy_params = {'params': params}
    return apply_fn, (normalizer_params, corrected_policy_params)
