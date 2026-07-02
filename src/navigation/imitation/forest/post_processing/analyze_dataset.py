"""
Analyze expert demonstration dataset to determine true success rate.

Checks if episodes actually reached the goal vs ended due to collision/timeout.
"""

import h5py
import numpy as np
import typer

def analyze_dataset(dataset_path: str = typer.Argument(..., help="Path to HDF5 dataset")):
    """
    Analyze dataset and report true success statistics.

    For each episode, we check the final observation to determine if the
    robot was close enough to the goal to be considered successful.
    """
    print("="*70)
    print("Dataset Analysis")
    print("="*70)
    print(f"Loading: {dataset_path}")
    print()

    # Load dataset
    with h5py.File(dataset_path, 'r') as f:
        observations = np.array(f['observations'][:])
        actions = np.array(f['actions'][:])
        episode_starts = np.array(f['episode_starts'][:])

    num_episodes = len(episode_starts) - 1
    total_steps = len(observations)

    print(f"Total episodes: {num_episodes}")
    print(f"Total steps: {total_steps:,}")
    print(f"Average steps per episode: {total_steps / num_episodes:.1f}")
    print()

    # Analyze each episode
    goal_reached_count = 0
    collision_count = 0
    timeout_count = 0

    episode_lengths = []

    for i in range(num_episodes):
        start_idx = episode_starts[i]
        end_idx = episode_starts[i + 1]

        episode_length = end_idx - start_idx
        episode_lengths.append(episode_length)

        # Get final observation
        final_obs = observations[end_idx - 1]

        # Observation format: [goal_direction_x, goal_direction_y, normalized_distance,
        #                      robot_pos_x, robot_pos_y, robot_heading, ...LIDAR...]
        # We need to check the actual distance to goal

        # Extract goal direction (unit vector)
        goal_dir_x = final_obs[0]
        goal_dir_y = final_obs[1]
        normalized_distance = final_obs[2]

        # Robot position
        robot_x = final_obs[3]
        robot_y = final_obs[4]

        # Reconstruct goal position
        # goal_direction is unit vector pointing to goal
        # normalized_distance is distance / max_distance
        # max_distance is typically room diagonal
        max_distance = 67.0  # sqrt(30^2 + 60^2) for 30x60 room
        actual_distance = normalized_distance * max_distance

        # Goal position = robot position + direction * distance
        goal_x = robot_x + goal_dir_x * actual_distance
        goal_y = robot_y + goal_dir_y * actual_distance

        # Check if goal was reached (distance < 0.5m threshold)
        goal_threshold = 0.5
        if actual_distance < goal_threshold:
            goal_reached_count += 1
        elif episode_length >= 500:  # Likely timeout
            timeout_count += 1
        else:  # Early termination but not at goal = collision
            collision_count += 1

    # Statistics
    print("Episode Outcomes:")
    print("-" * 70)
    print(f"  Goal reached:  {goal_reached_count:5d} ({goal_reached_count/num_episodes:6.1%})")
    print(f"  Collision:     {collision_count:5d} ({collision_count/num_episodes:6.1%})")
    print(f"  Timeout:       {timeout_count:5d} ({timeout_count/num_episodes:6.1%})")
    print("-" * 70)
    print(f"  Total:         {num_episodes:5d} (100.0%)")
    print()

    # Episode length distribution
    episode_lengths = np.array(episode_lengths)
    print("Episode Length Statistics:")
    print("-" * 70)
    print(f"  Mean:   {np.mean(episode_lengths):.1f} steps")
    print(f"  Median: {np.median(episode_lengths):.1f} steps")
    print(f"  Min:    {np.min(episode_lengths)} steps")
    print(f"  Max:    {np.max(episode_lengths)} steps")
    print(f"  Std:    {np.std(episode_lengths):.1f} steps")
    print()

    # Data quality
    success_steps = sum([episode_lengths[i] for i in range(num_episodes)
                        if i < goal_reached_count])
    failure_steps = total_steps - success_steps

    print("Data Composition:")
    print("-" * 70)
    print(f"  Steps from successful episodes: {success_steps:7,} ({success_steps/total_steps:6.1%})")
    print(f"  Steps from failed episodes:     {failure_steps:7,} ({failure_steps/total_steps:6.1%})")
    print()

    print("="*70)

if __name__ == "__main__":
    typer.run(analyze_dataset)
