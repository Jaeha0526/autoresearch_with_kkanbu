"""Utilities for working with checkpoints and their metadata."""

import json
import os
from typing import List, Tuple, Optional


def read_architecture_from_checkpoint(checkpoint_path: str) -> Tuple[List[int], List[int]]:
    """
    Read neural network architecture from checkpoint metadata.
    
    Args:
        checkpoint_path: Path to checkpoint directory
        
    Returns:
        Tuple of (policy_layers, value_layers) where each is a list of layer sizes
    """
    metadata_path = os.path.join(checkpoint_path, "_METADATA")
    
    if not os.path.exists(metadata_path):
        # Fallback to default if metadata doesn't exist
        print(f"Warning: No _METADATA found in {checkpoint_path}, using default architecture")
        return [128, 128], [128, 128]
    
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Extract policy network architecture (component 1)
        policy_layers = []
        value_layers = []
        
        # Parse policy network layers
        for key in sorted(metadata['tree_metadata'].keys()):
            if key.startswith("('1', 'params'"):
                if 'kernel' in key:
                    # Extract shape from kernel to determine layer size
                    shape = metadata['tree_metadata'][key]['value_metadata']['write_shape']
                    if 'hidden_0' in key:
                        # Input layer: shape is [input_dim, hidden_dim]
                        policy_layers.append(shape[1])
                    elif 'hidden_1' in key:
                        # Hidden layer: shape is [hidden_dim, hidden_dim]
                        policy_layers.append(shape[1])
                    # hidden_2 is output layer, we don't include it in hidden_layers
        
        # Parse value network layers
        for key in sorted(metadata['tree_metadata'].keys()):
            if key.startswith("('2', 'params'"):
                if 'kernel' in key:
                    shape = metadata['tree_metadata'][key]['value_metadata']['write_shape']
                    if 'hidden_0' in key:
                        value_layers.append(shape[1])
                    elif 'hidden_1' in key:
                        value_layers.append(shape[1])
                    # hidden_2 is output layer (single value)
        
        # If we couldn't parse, use defaults
        if not policy_layers:
            policy_layers = [128, 128]
        if not value_layers:
            value_layers = [128, 128]
            
        return policy_layers, value_layers
        
    except Exception as e:
        print(f"Warning: Error reading metadata from {checkpoint_path}: {e}")
        return [128, 128], [128, 128]


def get_architecture_from_config_or_metadata(checkpoint_path: str) -> Tuple[List[int], List[int]]:
    """
    Try to get architecture from training_config.json first, then fall back to _METADATA.
    
    Args:
        checkpoint_path: Path to checkpoint directory
        
    Returns:
        Tuple of (policy_layers, value_layers)
    """
    # First try training_config.json (more reliable if present)
    config_path = os.path.join(os.path.dirname(checkpoint_path), "training_config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            if 'network_architecture' in config and 'navigation' in config['network_architecture']:
                nav_arch = config['network_architecture']['navigation']
                if 'hidden_layers' in nav_arch:
                    hidden_layers = nav_arch['hidden_layers']
                    # Assume policy and value networks have same architecture
                    return hidden_layers, hidden_layers
        except Exception:
            pass
    
    # Fall back to reading from _METADATA
    return read_architecture_from_checkpoint(checkpoint_path)