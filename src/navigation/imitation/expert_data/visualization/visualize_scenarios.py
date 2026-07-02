"""
Visualize A* planned scenarios from pkl files.

Shows:
- Room boundaries
- Obstacle positions
- Spawn and goal positions
- A* planned path (waypoints)

Usage:
    python src/navigation/imitation/forest/visualize_scenarios.py \
        experiment_for_paper/data/scenarios_30x30.pkl \
        --output-dir experiment_for_paper/data/visualization/from_scenario/30x30 \
        --num-samples 5
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import typer
from typing import Optional

app = typer.Typer()


def visualize_scenario(
    scenario: dict,
    scenario_idx: int,
    output_path: Path,
    room_xdim: float,
    room_ydim: float,
):
    """Visualize a single scenario."""
    # Room is centered at origin: x from -xdim/2 to +xdim/2, y from -ydim/2 to +ydim/2
    x_min, x_max = -room_xdim / 2, room_xdim / 2
    y_min, y_max = -room_ydim / 2, room_ydim / 2

    fig, ax = plt.subplots(1, 1, figsize=(10, 10 * room_ydim / room_xdim))

    # Room boundaries
    ax.plot([x_min, x_max, x_max, x_min, x_min],
            [y_min, y_min, y_max, y_max, y_min],
            'k-', linewidth=2, label='Room boundary')

    # Obstacles - use 'obstacle_positions' field
    obstacles = scenario.get('obstacle_positions', [])
    if len(obstacles) > 0:
        obstacles = np.array(obstacles)
        ax.scatter(obstacles[:, 0], obstacles[:, 1],
                  c='brown', s=50, alpha=0.6, label=f'Obstacles ({len(obstacles)})')
        # Draw obstacle circles (assuming radius 0.3m)
        for obs in obstacles:
            circle = plt.Circle(obs, 0.3, color='brown', alpha=0.3)
            ax.add_patch(circle)

    # Spawn position - use 'start_pos' field
    spawn = scenario.get('start_pos')
    if spawn is not None:
        spawn = np.array(spawn)
        ax.scatter(spawn[0], spawn[1], c='green', s=200, marker='^',
                  edgecolors='black', linewidths=2, label='Spawn', zorder=10)

    # Goal position - use 'goal_pos' field
    goal = scenario.get('goal_pos')
    if goal is not None:
        goal = np.array(goal)
        ax.scatter(goal[0], goal[1], c='red', s=200, marker='*',
                  edgecolors='black', linewidths=2, label='Goal', zorder=10)

    # A* path (waypoints) - use 'planned_waypoints' field
    waypoints = scenario.get('planned_waypoints', [])
    if len(waypoints) > 0:
        waypoints = np.array(waypoints)
        ax.plot(waypoints[:, 0], waypoints[:, 1],
               'b-', linewidth=2, alpha=0.7, label=f'A* path ({len(waypoints)} waypoints)')
        # Mark waypoints with small dots
        ax.scatter(waypoints[::5, 0], waypoints[::5, 1],  # Every 5th waypoint
                  c='blue', s=15, alpha=0.7)

    # Calculate path statistics
    path_length = scenario.get('path_length', 0)
    if spawn is not None and goal is not None:
        straight_line = np.linalg.norm(goal - spawn)
        efficiency = straight_line / path_length if path_length > 0 else 0
        title_extra = f'\nPath: {path_length:.1f}m, Straight: {straight_line:.1f}m, Efficiency: {efficiency:.2f}'
    else:
        title_extra = f'\nPath: {path_length:.1f}m'

    # Set axis limits with small margin
    margin = 1.0
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'Scenario {scenario_idx} - {room_xdim}m × {room_ydim}m room{title_extra}')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


@app.command()
def main(
    scenario_file: str = typer.Argument(..., help="Path to scenarios pkl file"),
    output_dir: str = typer.Option(
        None,
        "--output-dir", "-o",
        help="Output directory for visualizations"
    ),
    num_samples: int = typer.Option(
        5,
        "--num-samples", "-n",
        help="Number of scenarios to visualize"
    ),
    indices: Optional[str] = typer.Option(
        None,
        "--indices", "-i",
        help="Specific indices to visualize (comma-separated, e.g., '0,10,100')"
    ),
):
    """Visualize A* planned scenarios from pkl files."""

    # Load scenarios
    print(f"Loading scenarios from: {scenario_file}")
    with open(scenario_file, 'rb') as f:
        data = pickle.load(f)

    scenarios = data.get('scenarios', data)
    metadata = data.get('metadata', {})

    # Get room dimensions from metadata
    room_xdim = metadata.get('room_xdim', 30.0)
    room_ydim = metadata.get('room_ydim', 30.0)

    print(f"  Total scenarios: {len(scenarios)}")
    print(f"  Room size: {room_xdim}m × {room_ydim}m (centered at origin)")
    print(f"  Room range: x=[{-room_xdim/2}, {room_xdim/2}], y=[{-room_ydim/2}, {room_ydim/2}]")

    # Filter successful scenarios only
    successful = [s for s in scenarios if s.get('planning_success', True)]
    print(f"  Successful scenarios: {len(successful)}")

    # Determine output directory
    if output_dir is None:
        scenario_path = Path(scenario_file)
        scenario_name = scenario_path.stem
        output_dir = scenario_path.parent / "visualization" / "from_scenario" / scenario_name

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"  Output directory: {output_path}")

    # Determine which scenarios to visualize
    if indices:
        selected_indices = [int(i.strip()) for i in indices.split(',')]
    else:
        # Sample evenly across successful scenarios
        if len(successful) <= num_samples:
            selected_indices = list(range(len(successful)))
        else:
            selected_indices = np.linspace(0, len(successful) - 1, num_samples, dtype=int).tolist()

    print(f"\nVisualizing {len(selected_indices)} scenarios...")

    for i, idx in enumerate(selected_indices):
        if idx >= len(successful):
            print(f"  Warning: Index {idx} out of range, skipping")
            continue

        scenario = successful[idx]
        output_file = output_path / f"scenario_{idx:05d}.png"

        visualize_scenario(
            scenario=scenario,
            scenario_idx=idx,
            output_path=output_file,
            room_xdim=room_xdim,
            room_ydim=room_ydim,
        )
        print(f"  [{i+1}/{len(selected_indices)}] Saved: {output_file.name}")

    print(f"\n✓ Visualizations saved to: {output_path}")


if __name__ == "__main__":
    app()
