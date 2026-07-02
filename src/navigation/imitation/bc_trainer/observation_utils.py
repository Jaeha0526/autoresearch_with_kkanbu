"""
Observation Masking Utilities for Ablation Studies.

Provides utilities to mask/select subsets of observations for training
and evaluation. This enables ablation studies to test which observation
components are necessary for generalization.

Observation Format (70D total):
    [0:2]   goal_direction (2D)     - Unit vector toward goal
    [2]     norm_distance (1D)      - Distance to goal / room_diagonal
    [3:5]   norm_robot_pos (2D)     - Robot position normalized by room dims
    [5]     heading (1D)            - Robot yaw angle in radians
    [6:70]  lidar (64D)             - Normalized LIDAR readings

Predefined Masks:
    67d: [0,1,5,6:70] - Remove distance & position (goal_dir + heading + lidar)
    66d: [0,1,6:70]   - Remove distance, position & heading (goal_dir + lidar)
    70d/all: [0:70]   - Full observations (default)
"""

from typing import List, Optional, Union
import jax.numpy as jnp
import numpy as np


# Predefined observation masks
OBS_MASK_67D = [0, 1, 5] + list(range(6, 70))  # Remove distance & position
OBS_MASK_66D = [0, 1] + list(range(6, 70))     # Remove distance, position & heading
OBS_MASK_70D = list(range(70))                  # Full observations

# Alias mapping
MASK_ALIASES = {
    "67d": OBS_MASK_67D,
    "66d": OBS_MASK_66D,
    "70d": OBS_MASK_70D,
    "all": OBS_MASK_70D,
}


def parse_obs_mask(mask_str: str, obs_dim: int = 70) -> List[int]:
    """
    Parse observation mask string into list of indices.

    Supports two formats:
    1. Predefined aliases: "67d", "66d", "70d", "all"
    2. Explicit indices: "0,1,5,6:70" (comma-separated, with optional ranges)

    Args:
        mask_str: Mask specification string
        obs_dim: Total observation dimension (default: 70)

    Returns:
        List of observation indices to keep

    Examples:
        >>> parse_obs_mask("67d")
        [0, 1, 5, 6, 7, ..., 69]

        >>> parse_obs_mask("0,1,5,6:70")
        [0, 1, 5, 6, 7, ..., 69]

        >>> parse_obs_mask("0:6")
        [0, 1, 2, 3, 4, 5]
    """
    mask_str = mask_str.strip().lower()

    # Check for predefined aliases
    if mask_str in MASK_ALIASES:
        return MASK_ALIASES[mask_str].copy()

    # Parse explicit indices
    indices = []
    parts = mask_str.split(",")

    for part in parts:
        part = part.strip()
        if ":" in part:
            # Range notation: "6:70" means indices 6 through 69
            start, end = part.split(":")
            start = int(start) if start else 0
            end = int(end) if end else obs_dim
            indices.extend(range(start, end))
        else:
            # Single index
            indices.append(int(part))

    # Remove duplicates and sort
    indices = sorted(list(set(indices)))

    # Validate indices
    if indices and (min(indices) < 0 or max(indices) >= obs_dim):
        raise ValueError(
            f"Observation indices must be in range [0, {obs_dim}), "
            f"got range [{min(indices)}, {max(indices)}]"
        )

    return indices


def apply_obs_mask(
    observations: Union[jnp.ndarray, np.ndarray],
    mask_indices: List[int]
) -> Union[jnp.ndarray, np.ndarray]:
    """
    Apply observation mask to select specific indices.

    Args:
        observations: Observation array with shape (..., obs_dim)
        mask_indices: List of indices to keep

    Returns:
        Masked observations with shape (..., len(mask_indices))
    """
    return observations[..., mask_indices]


def get_mask_description(mask_indices: List[int]) -> str:
    """
    Get human-readable description of an observation mask.

    Args:
        mask_indices: List of observation indices

    Returns:
        String description of what the mask keeps/removes
    """
    all_indices = set(range(70))
    kept = set(mask_indices)
    removed = all_indices - kept

    # Component names
    components = {
        0: "goal_dir_x",
        1: "goal_dir_y",
        2: "norm_distance",
        3: "norm_robot_x",
        4: "norm_robot_y",
        5: "heading",
    }

    removed_names = []
    for idx in sorted(removed):
        if idx in components:
            removed_names.append(components[idx])
        elif 6 <= idx < 70:
            if "lidar" not in removed_names:
                removed_names.append("lidar")

    if not removed_names:
        return f"Full observations ({len(mask_indices)}D)"
    else:
        return f"{len(mask_indices)}D (removed: {', '.join(removed_names)})"


def mask_to_string(mask_indices: List[int]) -> str:
    """
    Convert mask indices to compact string representation.

    Args:
        mask_indices: List of observation indices

    Returns:
        Compact string like "0,1,5,6:70"
    """
    if not mask_indices:
        return ""

    # Check if it matches a predefined alias
    for alias, predefined in MASK_ALIASES.items():
        if mask_indices == predefined:
            return alias

    # Convert to compact range notation
    parts = []
    i = 0
    while i < len(mask_indices):
        start = mask_indices[i]
        end = start

        # Find consecutive range
        while i + 1 < len(mask_indices) and mask_indices[i + 1] == end + 1:
            end = mask_indices[i + 1]
            i += 1

        if end - start >= 2:
            # Use range notation for 3+ consecutive indices
            parts.append(f"{start}:{end + 1}")
        elif end > start:
            # Two consecutive indices
            parts.append(str(start))
            parts.append(str(end))
        else:
            # Single index
            parts.append(str(start))

        i += 1

    return ",".join(parts)
