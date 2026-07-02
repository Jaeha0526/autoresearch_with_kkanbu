"""
Augment trajectory dataset with action history.

Takes an existing trajectory HDF5 and the raw demo HDF5 (which has expert velocity
commands), and produces a new HDF5 where observations are widened by appending the
last K expert commands.

Observation format:
    Original:  [goal(goal_dim), lidar(64)]              = obs_dim
    Augmented: [goal(goal_dim), lidar(64), cmd_{t-K}..cmd_{t-1}] = obs_dim + K*3

At episode boundaries (first K steps), missing commands are zero-padded.

Usage:
    python augment_trajectory_with_action_history.py \
        experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_trajectories_h10.hdf5 \
        experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_with_positions.hdf5 \
        experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_trajectories_h10_actionhist3.hdf5 \
        --history-k 3
"""

import sys
import os
import h5py
import typer
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

app = typer.Typer(help="Augment trajectory dataset with action history")


@app.command()
def augment(
    trajectory_dataset: str = typer.Argument(..., help="Path to trajectory HDF5 (has observations + trajectories)"),
    raw_dataset: str = typer.Argument(..., help="Path to raw demo HDF5 (has actions + episode_starts)"),
    output_dataset: str = typer.Argument(..., help="Path for output augmented HDF5"),
    history_k: int = typer.Option(3, "--history-k", "-k", help="Number of previous commands to append"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite output if exists"),
):
    """Augment trajectory dataset observations with K previous expert commands."""

    traj_path = Path(trajectory_dataset)
    raw_path = Path(raw_dataset)
    out_path = Path(output_dataset)

    if not traj_path.exists():
        print(f"Error: Trajectory dataset not found: {traj_path}")
        raise typer.Exit(1)
    if not raw_path.exists():
        print(f"Error: Raw demo dataset not found: {raw_path}")
        raise typer.Exit(1)
    if out_path.exists() and not overwrite:
        print(f"Error: Output already exists: {out_path}. Use --overwrite to replace.")
        raise typer.Exit(1)

    print(f"Action History Augmentation (K={history_k})")
    print(f"  Trajectory dataset: {traj_path}")
    print(f"  Raw demo dataset:   {raw_path}")
    print(f"  Output:             {out_path}")
    print()

    # Load trajectory dataset
    with h5py.File(traj_path, 'r') as f:
        observations = np.array(f['observations'][:])
        trajectories = np.array(f['trajectories'][:])
        episode_starts_traj = np.array(f['episode_starts'][:])
        traj_attrs = dict(f.attrs)

    # Load raw dataset (for actions and episode_starts)
    with h5py.File(raw_path, 'r') as f:
        actions = np.array(f['actions'][:])
        episode_starts_raw = np.array(f['episode_starts'][:])

    num_samples = len(observations)
    obs_dim = observations.shape[1]
    print(f"  Samples: {num_samples:,}")
    print(f"  Original obs dim: {obs_dim}")
    print(f"  Actions shape: {actions.shape}")
    print(f"  Episodes (traj): {len(episode_starts_traj)}")
    print(f"  Episodes (raw):  {len(episode_starts_raw)}")

    # Validate alignment
    assert num_samples == len(actions), \
        f"Sample count mismatch: traj={num_samples}, raw={len(actions)}"
    assert np.array_equal(episode_starts_traj, episode_starts_raw), \
        "Episode starts mismatch between trajectory and raw datasets"

    episode_starts = episode_starts_traj
    print(f"  Datasets aligned.")
    print()

    # Build action history matrix
    # For each timestep t, we want [cmd_{t-K}, cmd_{t-K+1}, ..., cmd_{t-1}] (oldest to newest)
    # Each cmd is 3D (vx, vy, vyaw), so total = K*3
    print(f"Building action history (K={history_k})...")
    action_history = np.zeros((num_samples, history_k * 3), dtype=np.float32)

    # Build episode membership for boundary checking
    # episode_id[i] = which episode timestep i belongs to
    num_episodes = len(episode_starts) - 1
    episode_id = np.zeros(num_samples, dtype=np.int64)
    for ep in range(num_episodes):
        start = episode_starts[ep]
        end = episode_starts[ep + 1]
        episode_id[start:end] = ep

    for k in range(history_k):
        offset = history_k - k  # t-K, t-K+1, ..., t-1
        # Shift actions by offset steps
        shifted = np.zeros_like(actions)
        shifted[offset:] = actions[:-offset]

        # Zero out cross-episode references
        for ep in range(num_episodes):
            start = episode_starts[ep]
            # First `offset` steps of each episode have incomplete history
            end_zero = min(start + offset, episode_starts[ep + 1])
            shifted[start:end_zero] = 0.0

        action_history[:, k*3:(k+1)*3] = shifted

    # Validate: first step of each episode should be all zeros
    for ep in range(min(5, num_episodes)):
        start = episode_starts[ep]
        assert np.all(action_history[start] == 0), \
            f"Episode {ep} first step should have zero history"
    print(f"  Action history shape: {action_history.shape}")

    # Stats on action history
    nonzero_mask = np.any(action_history != 0, axis=1)
    print(f"  Steps with non-zero history: {nonzero_mask.sum():,} / {num_samples:,} "
          f"({nonzero_mask.mean()*100:.1f}%)")
    print(f"  Action history stats (non-zero only):")
    if nonzero_mask.sum() > 0:
        for k in range(history_k):
            for c, name in enumerate(['vx', 'vy', 'vyaw']):
                col = action_history[nonzero_mask, k*3+c]
                print(f"    cmd_t-{history_k-k} {name}: mean={col.mean():.4f}, std={col.std():.4f}")
    print()

    # Augment observations
    augmented_obs = np.concatenate([observations, action_history], axis=1)
    new_obs_dim = augmented_obs.shape[1]
    print(f"  Augmented obs dim: {new_obs_dim} ({obs_dim} + {history_k}*3)")
    print()

    # Save output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {out_path}...")
    with h5py.File(out_path, 'w') as f:
        f.create_dataset('observations', data=augmented_obs, compression='gzip')
        f.create_dataset('trajectories', data=trajectories, compression='gzip')
        f.create_dataset('episode_starts', data=episode_starts, compression='gzip')

        # Copy original attrs and add new ones
        for k, v in traj_attrs.items():
            f.attrs[k] = v
        f.attrs['action_history_k'] = history_k
        f.attrs['original_obs_dim'] = obs_dim
        f.attrs['augmented_obs_dim'] = new_obs_dim
        f.attrs['raw_dataset'] = str(raw_path)

    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  Saved ({size_mb:.1f} MB)")
    print()
    print("Done! Train with:")
    print(f"  python src/navigation/imitation/forest/train_trajectory_student.py \\")
    print(f"    {out_path} --attention --action-history-k {history_k}")


if __name__ == "__main__":
    app()
