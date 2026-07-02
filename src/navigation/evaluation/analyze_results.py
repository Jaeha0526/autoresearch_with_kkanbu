import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Update DIR to point to your evaluation results directory
DIR = "data/navigation/evaluation/REPLACE_WITH_YOUR_EVAL_DIR"
distance_bins = [2 * i for i in range(1, 7)]
distance_bins = [0] + distance_bins
# DIR = "data/navigation/Go1NavigationForestEnv_20251101_033019/evaluation/20251101_041734/room_30_60/episode_length_3000"

# Load in trajectories.npy file
trajectories = np.load(f"{DIR}/trajectories.npy")
# Load in steps_to_goal.npy file
steps_to_goal = np.load(f"{DIR}/steps_to_goal.npy")
goal_positions = np.load(f"{DIR}/goal_positions.npy")
rewards = np.load(f"{DIR}/rewards.npy")

goal_radius = 0.05
TRAJ_INDEX = 5
traj = trajectories[TRAJ_INDEX]
steps = int(steps_to_goal[TRAJ_INDEX])
reward = rewards[TRAJ_INDEX]

print(traj)
print(steps)
print(len(traj) - 1)
print(trajectories[TRAJ_INDEX, steps:])
print(f"{reward = }")
print(f"{len(rewards) = }")
print(f"{np.mean(rewards) = }")
goal = goal_positions[TRAJ_INDEX]
    
# # Plot trajectories
# plt.scatter(traj[1:steps, 0], traj[1:steps, 1], color="b", label="Before reaching goal")
# plt.scatter(traj[steps:, 0], traj[steps:, 1], color="k", label="After reaching goal")
# # for i in range(steps, len(traj) - 1):
# #     plt.scatter(traj[i, 0], traj[i, 1], color="b", alpha=i / (len(traj) - 1), s=1)
# plt.scatter(traj[0, 0], traj[0, 1], color="r", label="Initial Position")
# plt.scatter(traj[-1, 0], traj[-1, 1], color="g", label="Final Position")

# # Plot goal
# plt.scatter(goal[0], goal[1], color="cyan", label="Goal")

# # Plot a circle with radius `goal_radius` about the goal
# thetas = np.linspace(0, 2 * np.pi, 50)
# x = np.cos(thetas) * goal_radius + goal[0]
# y = np.sin(thetas) * goal_radius + goal[1]
# plt.scatter(x, y, c="y", s=1, label="Goal radius")

# plt.xlim(-5, 5) 
# plt.ylim(-5, 5) 

# plt.legend()
full_dir = Path(f"{DIR}/plots/trajectories")
full_dir.mkdir(parents=True, exist_ok=True)

# filepath = f"{full_dir}/traj_{TRAJ_INDEX}.png"
# # plt.savefig(filepath)
# plt.close()


# print(f"Saved plot to {filepath}")