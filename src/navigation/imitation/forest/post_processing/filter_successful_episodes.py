"""
Filter dataset to keep only successful episodes (reached goal).

Extracts episodes where the robot reached within goal threshold of the goal,
creating a high-quality dataset for training.

IMPORTANT - Discretization Issue:
The environment's goal_radius is 0.5m, but due to discrete timesteps, the robot
cannot stop exactly at 0.5m. It typically overshoots to 0.50-0.51m. These are
genuinely successful episodes that should be included in training data.

The default threshold of 0.51m accounts for this discretization overshoot while
remaining conservative. Use --show-stats to see your dataset's final distance
distribution and choose an appropriate threshold.
"""

import h5py
import numpy as np
import typer
from pathlib import Path

def filter_successful_episodes(
    dataset_path: str = typer.Argument(..., help="Path to HDF5 dataset to filter"),
    output_path: str = typer.Option(None, "--output", "-o", help="Output path (default: adds _success_only suffix)"),
    goal_threshold: float = typer.Option(0.51, "--threshold", "-t", help="Distance threshold for success (meters). Default 0.51m accounts for discretization."),
    show_distance_stats: bool = typer.Option(False, "--show-stats", help="Show final distance statistics to help choose threshold")
):
    """
    Filter dataset to keep only successful episodes.

    An episode is considered successful if the final observation shows
    the robot within goal_threshold meters of the goal.

    IMPORTANT: The environment's goal_radius is 0.5m, but due to discrete
    timesteps, the robot cannot stop exactly at 0.5m. It typically overshoots
    to 0.50-0.51m. The default threshold of 0.51m accounts for this discretization
    overshoot while still being conservative.

    Use --show-stats to see the distribution of final distances and choose an
    appropriate threshold for your dataset.
    """
    print("="*70)
    print("Filter Successful Episodes")
    print("="*70)
    print(f"Input dataset: {dataset_path}")
    print(f"Goal threshold: {goal_threshold}m")
    print()

    # Load dataset
    with h5py.File(dataset_path, 'r') as f:
        observations = np.array(f['observations'][:])
        actions = np.array(f['actions'][:])
        episode_starts = np.array(f['episode_starts'][:])

    num_episodes = len(episode_starts) - 1
    print(f"Original dataset:")
    print(f"  Episodes: {num_episodes}")
    print(f"  Total steps: {len(observations):,}")
    print()

    # Show distance statistics if requested
    if show_distance_stats:
        print("Final Distance Statistics:")
        print("-" * 70)

        final_distances = []
        for i in range(num_episodes):
            start_idx = episode_starts[i]
            end_idx = episode_starts[i + 1]
            final_obs = observations[end_idx - 1]
            normalized_distance = final_obs[2]
            actual_distance = normalized_distance * 67.0  # max_distance
            final_distances.append(actual_distance)

        final_distances = np.array(final_distances)

        print(f"  Min:    {final_distances.min():.4f}m")
        print(f"  50th percentile: {np.percentile(final_distances, 50):.4f}m")
        print(f"  90th percentile: {np.percentile(final_distances, 90):.4f}m")
        print(f"  95th percentile: {np.percentile(final_distances, 95):.4f}m")
        print(f"  99th percentile: {np.percentile(final_distances, 99):.4f}m")
        print(f"  Max:    {final_distances.max():.4f}m")
        print()

        print("Success rate by threshold:")
        for t in [0.50, 0.51, 0.52, 0.55, 0.60, 1.00]:
            count = np.sum(final_distances <= t)
            pct = count / num_episodes * 100
            print(f"  ≤ {t:.2f}m: {count:5d} ({pct:5.1f}%)")
        print()

    # Filter successful episodes
    successful_observations = []
    successful_actions = []
    new_episode_starts = [0]

    successful_count = 0
    collision_count = 0
    timeout_count = 0

    successful_episode_lengths = []

    for i in range(num_episodes):
        start_idx = episode_starts[i]
        end_idx = episode_starts[i + 1]

        episode_length = end_idx - start_idx

        # Get final observation
        final_obs = observations[end_idx - 1]

        # Extract normalized distance (index 2 in observation)
        normalized_distance = final_obs[2]

        # Reconstruct actual distance
        max_distance = 67.0  # sqrt(30^2 + 60^2) for 30x60 room
        actual_distance = normalized_distance * max_distance

        # Check if goal was reached
        # Use <= to handle discretization edge cases (episodes at exactly threshold)
        if actual_distance <= goal_threshold:
            # SUCCESS - Add this episode
            successful_count += 1

            episode_obs = observations[start_idx:end_idx]
            episode_actions = actions[start_idx:end_idx]

            successful_observations.extend(episode_obs)
            successful_actions.extend(episode_actions)
            new_episode_starts.append(len(successful_observations))

            successful_episode_lengths.append(episode_length)
        else:
            # Failed to reach goal
            # Note: This classification is just for statistics and doesn't affect filtering
            if episode_length >= 1000:
                # Likely timeout (ran for long time but didn't reach goal)
                timeout_count += 1
            else:
                # Likely collision (early termination)
                collision_count += 1

    # Convert to numpy arrays
    successful_observations = np.array(successful_observations)
    successful_actions = np.array(successful_actions)
    new_episode_starts = np.array(new_episode_starts)

    # Statistics
    print("Filtering Results:")
    print("-" * 70)
    print(f"  Successful episodes: {successful_count:5d} ({successful_count/num_episodes:6.1%})")
    print(f"  Collision episodes:  {collision_count:5d} ({collision_count/num_episodes:6.1%})")
    print(f"  Timeout episodes:    {timeout_count:5d} ({timeout_count/num_episodes:6.1%})")
    print("-" * 70)
    print(f"  Total:               {num_episodes:5d} (100.0%)")
    print()

    # Warn if success rate is suspiciously low
    success_rate = successful_count / num_episodes
    if success_rate < 0.5 and goal_threshold < 0.51:
        print()
        print("⚠ WARNING: Success rate is low (<50%) with threshold < 0.51m")
        print("  Due to discrete timesteps, the robot overshoots the 0.5m goal radius")
        print("  and typically ends at 0.50-0.51m. These are successful episodes!")
        print()
        print("  Recommendation:")
        print("  1. Use --show-stats to see the final distance distribution")
        print("  2. Set --threshold 0.51 (or higher) to include discretization overshoot")
        print()

    print("Filtered Dataset:")
    print("-" * 70)
    print(f"  Episodes: {successful_count}")
    print(f"  Total steps: {len(successful_observations):,}")
    print(f"  Average steps per episode: {np.mean(successful_episode_lengths):.1f}")
    print(f"  Median steps per episode: {np.median(successful_episode_lengths):.1f}")
    print(f"  Min steps: {np.min(successful_episode_lengths)}")
    print(f"  Max steps: {np.max(successful_episode_lengths)}")
    print()

    # Determine output path
    if output_path is None:
        input_path = Path(dataset_path)
        output_path = str(input_path.parent / f"{input_path.stem}_success_only{input_path.suffix}")

    # Save filtered dataset
    print(f"Saving filtered dataset to: {output_path}")
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('observations', data=successful_observations, compression='gzip')
        f.create_dataset('actions', data=successful_actions, compression='gzip')
        f.create_dataset('episode_starts', data=new_episode_starts)

    print("✓ Filtered dataset saved!")
    print("="*70)

    # Return statistics
    return {
        'original_episodes': num_episodes,
        'original_steps': len(observations),
        'filtered_episodes': successful_count,
        'filtered_steps': len(successful_observations),
        'success_rate': successful_count / num_episodes,
        'output_path': output_path
    }

if __name__ == "__main__":
    typer.run(filter_successful_episodes)
