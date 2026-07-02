# Qualitative Trajectory Behavior Analysis

Visual comparison of trajectory plots across 6 methods in two evaluation scenarios:
- **Room size**: 10x10 (small room, trained on 30x30)
- **Obstacle density**: intensity_0_16 (high density, 30x30 default room)

Methods compared:
1. PIL Control (MLP) -- imitation learning, control-level commands
2. PIL Trajectory (MLP) -- imitation learning, trajectory-level waypoints
3. PIL Trajectory Attention -- imitation learning, trajectory-level with attention
4. IQL (MLP) -- implicit Q-learning, offline RL
5. Pure RL -- online RL without privileged info
6. Privileged RL -- online RL with privileged observations

---

## 1. Room Size 10x10 -- Aggregate Trajectory Overview

### PIL Control (MLP)
- **Path character**: Mix of green (successful) and red (failed) paths. Several trajectories show smooth, direct paths to goal (e.g., Trajectories 2, 3, 7, 9). However, multiple trajectories fail: Trajectory 1 goes in the wrong direction (red path heading left/up away from goal), Trajectory 5 also moves away from goal. Trajectory 11 exhibits a large looping pattern -- the agent curves up and around before heading back, suggesting poor heading control.
- **Obstacle avoidance**: Generally navigates around obstacles in successful cases with gentle curves. The S-shaped path in Trajectory 4 shows the agent maneuvering between obstacles.
- **Failures**: Trajectories 1, 5, 10, 12 are red (failed). The failed cases show the robot moving in a straight line away from the goal, suggesting that the control-level policy sometimes picks the wrong heading and cannot correct. Trajectory 10 barely moves at all.

### PIL Trajectory (MLP)
- **Path character**: Visually very similar to PIL Control. Same set of green/red trajectory patterns. Successful trajectories (2, 3, 4, 6, 7, 8, 9) follow smooth, well-curved paths. The paths appear nearly identical to PIL Control in shape and endpoint.
- **Obstacle avoidance**: Comparable to PIL Control -- smooth arcs around obstacles.
- **Failures**: Same failure episodes (1, 5, 10, 12) with red paths. The failure modes look nearly identical: the robot moves away from the goal in a straight line. Trajectory 5 shows a slightly different failure shape (shorter red segment) but still does not reach the goal.

### PIL Trajectory Attention
- **Path character**: Most trajectories are green (successful). Notably, Trajectory 1 is now GREEN instead of red -- the attention model successfully navigates this episode that both MLP models fail. Trajectory 5 is also green, reaching the goal. The paths tend to be slightly longer/more curved than the MLP versions, suggesting the attention model takes more exploratory arcs but ultimately succeeds more often.
- **Obstacle avoidance**: Good obstacle clearance. Trajectory 8 shows a wide sweeping curve that avoids obstacles effectively.
- **Failures**: Trajectory 10 still shows a red/pink failed path (small loop near start). Trajectory 12 shows the agent moving toward the goal with a green path but the path is longer. Overall fewer failures than MLP variants.

### IQL (MLP)
- **Path character**: Most trajectories are green. However, several show notably erratic behavior. Trajectory 5 is the most striking -- the agent performs large circular/spiral loops around the room before eventually heading toward the goal, indicating severe inefficiency. Trajectory 4 shows a wandering path with a large detour. Trajectory 9 also has a looping pattern near the goal area.
- **Obstacle avoidance**: Generally avoids obstacles, but the looping behavior means the agent passes near obstacles multiple times, increasing collision risk. Trajectory 11 shows a path that veers upward in a large arc before curving back.
- **Failures**: Trajectory 10 (red, barely moves) and Trajectory 12 (red, moves away from goal). But the main weakness is not outright failure -- it is extreme path inefficiency with spiral/looping trajectories, indicating the Q-value landscape has local optima that trap the agent.

### Pure RL
- **Path character**: Smooth, direct green paths in most cases. Trajectories 1, 2, 3, 4, 6, 7, 8, 9, 11 all show efficient, well-curved paths. The paths appear among the most direct of all methods. No looping or spiraling. The agent consistently takes the shortest feasible route around obstacles.
- **Obstacle avoidance**: Good clearance around obstacles with gentle curved deviations. Trajectory 8 takes a smooth S-curve that neatly threads between obstacles.
- **Failures**: Trajectory 10 (barely moves, stays near start) and Trajectory 5 show limited movement (short red segment). Trajectory 12 is green but reaches the goal. Overall very few failures and the successful paths are highly efficient.

### Privileged RL
- **Path character**: Very similar to Pure RL but with slight differences. Most paths are green and smooth. Trajectory 3 shows a slight wobble/S-shape near the goal that is not present in Pure RL. Trajectory 4 takes a wider arc compared to Pure RL. Trajectory 5 is red (short segment, fails).
- **Obstacle avoidance**: Good obstacle clearance. The agent maintains safe distances from obstacles.
- **Failures**: Trajectory 5 (red, short), Trajectory 10 (barely moves), Trajectory 12 shows the agent heading toward goal with a green smooth path. Very similar failure profile to Pure RL.

---

## 2. Obstacle Density intensity_0_16 -- Aggregate Trajectory Overview

This is a much harder scenario with many small obstacles scattered densely across the 30x30 room.

### PIL Control (MLP)
- **Path character**: A notable mix of green, red, and ORANGE trajectories. The orange paths (Trajectories 5, 7) indicate a distinct behavior mode -- these are long, wandering paths that do not terminate at the goal. The green paths (2, 4, 6, 8) show reasonable navigation through dense obstacles. Trajectory 1 is red (fails, moves away from goal).
- **Obstacle avoidance**: In successful cases, the agent weaves through obstacles with gentle curves. However, the orange/wandering paths suggest the agent sometimes gets "stuck" navigating around dense obstacle clusters and cannot find a direct route.
- **Failures**: Trajectories 1, 9, 12 are red (collisions or timeouts). Trajectory 9 shows a long meandering red path that wanders extensively without reaching the goal. Trajectory 10 barely moves. The high density clearly stresses this method.

### PIL Trajectory (MLP)
- **Path character**: More red failures than PIL Control. Trajectories 1, 5, 8, 9 are red. The green paths (4, 6, 7, 11) show reasonable but sometimes indirect routes. Trajectory 12 has a looping green/blue pattern near the goal. Trajectory 4 shows a large sweeping green curve through dense obstacles.
- **Obstacle avoidance**: When successful, weaves through obstacles. But more failures suggest the trajectory-level waypoints may not adapt well to dense obstacle fields at inference time.
- **Failures**: More outright failures (red paths) compared to PIL Control in the same density. Several trajectories show the robot heading in roughly the right direction but failing along the way, suggesting collision with obstacles.

### PIL Trajectory Attention
- **Path character**: Mix of green, red, and some shorter paths. Trajectory 5 is red but shorter than in MLP variant. Several green paths (4, 6, 7, 12) are reasonably direct. Trajectory 9 shows a long green/wandering path. Trajectory 11 is red.
- **Obstacle avoidance**: The attention mechanism appears to help with local obstacle avoidance in some cases but does not eliminate failures in dense settings. Trajectory 4 shows a large looping green curve navigating around a dense obstacle cluster.
- **Failures**: Fewer red paths than PIL Trajectory MLP, but still significant failure rate. The failures tend to be collisions rather than heading away from goal.

### IQL (MLP)
- **Path character**: Many red failures. Trajectories 1, 4, 5, 7, 8, 12 are red. The green paths (6, 11) show some success but are often indirect. Trajectory 3 shows a green path with some wobble. IQL appears to struggle significantly with high density.
- **Obstacle avoidance**: Weak in dense environments. The agent frequently collides or times out. Even successful paths are less efficient than other methods.
- **Failures**: Highest failure rate among all methods in this density condition. Multiple trajectories show the robot barely moving or heading in the wrong direction entirely.

### Pure RL
- **Path character**: Operates in a MUCH LARGER room (axes show -20 to +20 instead of -15 to +15), so the scale is different from the imitation methods. Many green paths are long and sweeping. Trajectory 2 shows a green path with a dashed-line overlay (possibly expert comparison). Several orange paths (4, 12) show wandering behavior. Trajectories are generally longer-range.
- **Obstacle avoidance**: The agent navigates through dense obstacles over longer distances. Path smoothness is reasonable. Trajectory 8 shows a clean diagonal-like path through dense obstacles.
- **Failures**: Trajectories 1, 5, 9, 11 are red/short (failures). Trajectory 5 shows a long red path that wanders without reaching the goal. Overall moderate failure rate.

### Privileged RL
- **Path character**: Same large room scale. Very similar to Pure RL. Green paths (4, 6, 8, 10) show smooth navigation through dense obstacles. Trajectory 2 has a green path with slight waviness. The trajectories appear slightly smoother than Pure RL in some cases.
- **Obstacle avoidance**: Comparable to Pure RL. The privileged information does not appear to provide a dramatic advantage in this high-density scenario visually.
- **Failures**: Trajectories 1, 5, 7, 9, 11 show red/failed paths. Similar failure rate to Pure RL. The failed trajectories show the agent either barely moving or wandering.

---

## 3. Individual Episode Comparison: Episode 015 (Room 10x10)

This episode starts at position (4.0, 3.9) with the goal at approximately (0.2, 2.0). Initial distance: 4.0m. Obstacles are scattered primarily in the left/center of the room.

### PIL Control (MLP)
- **Outcome**: COLLISION (failed)
- **Steps**: 3000 (max), Final distance: 5.23m (moved FARTHER from goal)
- **Behavior**: The red path shows the robot moving in a nearly straight line to the upper-right, directly away from the goal. It exits the room area entirely. The robot never turns toward the goal. This indicates a fundamental heading error -- the policy outputs commands that drive the robot in the wrong direction and never corrects.

### PIL Trajectory Attention
- **Outcome**: COLLISION (failed)
- **Steps**: 3000 (max), Final distance: 2.33m (closer than start but still failed)
- **Behavior**: The red path shows the robot moving right and then curving upward in a wide arc. Unlike PIL Control MLP, the robot at least curves somewhat back toward the goal direction, ending closer (2.33m vs 5.23m). The trajectory arcs to the right and up before time runs out. The attention mechanism provides some directional correction but not enough to reach the goal before collision/timeout.

### IQL (MLP)
- **Outcome**: COLLISION (failed)
- **Steps**: 3000 (max), Final distance: 5.36m (moved FARTHER from goal)
- **Behavior**: Nearly identical to PIL Control -- a straight red line heading upper-right, away from the goal. The robot never attempts to turn. Final distance is even worse than PIL Control (5.36m vs 5.23m). This suggests IQL has learned a similarly poor policy for this particular starting configuration.

### Pure RL
- **Outcome**: SUCCESS
- **Steps**: 158 (very fast), Final distance: 0.50m
- **Behavior**: A smooth green curve from start directly to goal. The path arcs slightly downward then curves left toward the goal, navigating cleanly between obstacles. Completed in only 158 steps -- over 18x faster than the timeout. The path is efficient and smooth with no unnecessary detours. This is the clear winner for this episode.

---

## 4. Summary of Key Qualitative Findings

### Path Efficiency
- **Pure RL and Privileged RL** produce the most direct, efficient paths with smooth curves and minimal wasted movement.
- **PIL Control and PIL Trajectory (MLP)** produce moderately efficient paths when they succeed, but failures involve the robot heading entirely in the wrong direction.
- **PIL Trajectory Attention** produces slightly longer but more successful paths than MLP variants, showing the attention mechanism adds adaptive correction.
- **IQL** produces the least efficient paths, with frequent looping/spiraling behavior even in successful episodes.

### Failure Modes
| Method | Primary Failure Mode |
|--------|---------------------|
| PIL Control MLP | Heading error -- robot moves away from goal in a straight line, never corrects |
| PIL Trajectory MLP | Same as PIL Control -- wrong heading, no correction |
| PIL Trajectory Attention | Partial correction -- curves in right direction but insufficient to reach goal |
| IQL MLP | Looping/spiraling in successful cases; heading error in failures |
| Pure RL | Rare failures -- usually the robot barely moves (stuck near start) |
| Privileged RL | Same as Pure RL -- rare, typically stuck near start |

### Obstacle Avoidance Quality
- **Online RL methods** (Pure RL, Privileged RL): Best obstacle avoidance -- smooth, confident curves around obstacles.
- **PIL methods**: Decent avoidance when heading is correct, but obstacle-related failures increase sharply at high density.
- **IQL**: Weakest obstacle avoidance -- the looping behavior increases collision risk and high-density environments cause frequent failures.

### Effect of Attention
- The attention mechanism (PIL Trajectory Attention) provides a measurable improvement over MLP variants:
  - Trajectory 1 in room_10x10: MLP fails, Attention succeeds
  - Trajectory 5 in room_10x10: MLP fails, Attention succeeds
  - Episode 015: Attention gets closer to goal (2.33m) vs MLP (5.23m)
- However, attention does not fully close the gap with online RL methods.

### Density Stress Test
- High density (intensity_0_16) degrades ALL methods, but the degree varies:
  - IQL degrades the most, with the highest failure count
  - PIL methods show moderate degradation with more wandering/collision
  - Online RL methods maintain relatively clean paths but operate at larger room scales, making direct comparison complex
