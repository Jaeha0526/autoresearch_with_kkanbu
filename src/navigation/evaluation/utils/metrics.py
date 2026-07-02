import os
import json
import time
import importlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

import jax
import jax.numpy as jp
import numpy as np
from flax import linen as nn
from orbax import checkpoint as ocp
import matplotlib.pyplot as plt
import seaborn as sns
from ml_collections import config_dict

def calculate_time_to_goal(
    successes: jp.ndarray, 
    steps_to_goal: jp.ndarray
) -> Dict[str, float]:
    """Calculate time to goal statistics for successful episodes."""
    successful_times = steps_to_goal[successes > 0]
    if len(successful_times) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    
    return {
        "mean": float(jp.mean(successful_times)),
        "std": float(jp.std(successful_times)),
        "min": float(jp.min(successful_times)),
        "max": float(jp.max(successful_times))
    }

def calculate_path_efficiency(
    trajectories: jp.ndarray,
    successes: jp.ndarray
) -> Dict[str, float]:
    """Calculate path efficiency (actual path / optimal straight-line distance)."""
    efficiencies = []
    
    for i, (traj, success) in enumerate(zip(trajectories, successes)):
        if not success:
            continue
            
        # Calculate actual path length
        path_segments = jp.diff(traj[:, :2], axis=0)
        actual_distance = jp.sum(jp.linalg.norm(path_segments, axis=1))
        
        # Calculate optimal distance (straight line)
        start_pos = traj[0, :2]
        goal_pos = traj[-1, :2]  # Assuming last position is close to goal
        optimal_distance = jp.linalg.norm(goal_pos - start_pos)
        
        if optimal_distance > 0.1:  # Avoid division by very small numbers
            efficiency = optimal_distance / actual_distance
            efficiencies.append(float(efficiency))
    
    if not efficiencies:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    
    efficiencies = jp.array(efficiencies)
    return {
        "mean": float(jp.mean(efficiencies)),
        "std": float(jp.std(efficiencies)),
        "min": float(jp.min(efficiencies)),
        "max": float(jp.max(efficiencies))
    }

def calculate_position_stats(all_trajectories: jp.ndarray) -> Dict[str, float]:
    """
    Args:
        all_trajectories ((M, N, 2)-shape jp.array): 
            M: number of trajectories (episodes)
            N: number of timesteps per trajectory
            2: (x, y) position in 2D plane

    Returns:
        Dictionary with spatial coverage statistics.
    """
    # Flatten trajectories to (M*N, 2) then compute stats
    positions = jp.reshape(all_trajectories, (-1, 2))  # (M*N, 2)

    min_x = jp.min(positions[:, 0])
    max_x = jp.max(positions[:, 0])
    min_y = jp.min(positions[:, 1])
    max_y = jp.max(positions[:, 1])

    return {
        "min_x": float(min_x),
        "max_x": float(max_x),
        "min_y": float(min_y),
        "max_y": float(max_y),
    }

def calculate_initial_distance_stats(
    initial_distances: jp.ndarray
) -> Dict[str, float]:
    """Calculate statistics of initial distances to goal."""
    return {
        "mean": float(jp.mean(initial_distances)),
        "std": float(jp.std(initial_distances)),
        "min": float(jp.min(initial_distances)),
        "max": float(jp.max(initial_distances))
    }
    
def calculate_success_by_distance(
    initial_distances: jp.ndarray,
    successes: jp.ndarray,
    distance_bins: List[float]
) -> Dict[str, Dict[str, float]]:
    """Calculate success rate for different initial distance ranges."""
    results = {}
    
    # Add 0 at the beginning for the first bin
    bins = [0.0] + list(distance_bins)
    
    for i in range(len(bins) - 1):
        min_dist = bins[i]
        max_dist = bins[i + 1]
        
        # Find episodes in this distance range
        mask = (initial_distances >= min_dist) & (initial_distances < max_dist)
        bin_successes = successes[mask]
        
        if len(bin_successes) > 0:
            success_rate = float(jp.mean(bin_successes) * 100)
            count = int(jp.sum(mask))
            successful = int(jp.sum(bin_successes))
        else:
            success_rate = 0.0
            count = 0
            successful = 0
        
        bin_name = f"{min_dist:.0f}-{max_dist:.0f}m"
        results[bin_name] = {
            "success_rate": success_rate,
            "total": count,
            "successful": successful
        }
    return results

def calculate_command_smoothness(commands: jp.ndarray) -> Dict[str, float]:
    """Calculate smoothness of velocity commands."""
    # Calculate changes in commands
    command_diffs = jp.diff(commands, axis=1)
    
    # Calculate smoothness metrics for each dimension
    smoothness = {}
    dims = ["vx", "vy", "vyaw"]
    
    for i, dim in enumerate(dims):
        dim_diffs = command_diffs[:, :, i]
        smoothness[f"{dim}_variation"] = float(jp.mean(jp.std(dim_diffs, axis=1)))
        smoothness[f"{dim}_max_change"] = float(jp.max(jp.abs(dim_diffs)))
    
    # Overall smoothness (lower is smoother)
    overall = jp.mean(jp.std(command_diffs, axis=1))
    smoothness["overall"] = float(overall)
    
    return smoothness



        

