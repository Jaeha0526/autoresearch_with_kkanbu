#!/usr/bin/env python3
"""Generate navigation video with physical walls visible in the scene."""

import os
import sys
import argparse
from pathlib import Path

# Set environment before importing mujoco
os.environ['MUJOCO_GL'] = os.environ.get('MUJOCO_GL', 'osmesa')
os.environ['PYOPENGL_PLATFORM'] = os.environ.get('PYOPENGL_PLATFORM', 'osmesa')

def main(nav_checkpoint=None, locomotion_checkpoint=None, output_path=None, num_episodes=1):
    """Generate navigation video with physical walls.
    
    Args:
        nav_checkpoint: Path to navigation checkpoint (relative or absolute)
        locomotion_checkpoint: Path to locomotion checkpoint (optional, uses default if not provided)
        output_path: Output video path (optional, auto-generates if not provided)
        num_episodes: Number of episodes to run
    """
    print("=== Navigation Video Generation with Physical Walls ===\n")
    
    # CUDA setup
    if 'nvidia/cuda_runtime/lib' not in os.environ.get('LD_LIBRARY_PATH', ''):
        import subprocess
        setup_script = Path(__file__).parent.parent.parent.parent / 'setup_cuda12_env.sh'
        if setup_script.exists():
            result = subprocess.run(['bash', '-c', f'source {setup_script} && env'], 
                                  capture_output=True, text=True)
            for line in result.stdout.strip().split('\n'):
                if '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key] = value
    
    import jax
    import jax.numpy as jp
    from flax import linen as nn
    from orbax import checkpoint as ocp
    from datetime import datetime
    import numpy as np
    import cv2
    import mediapy as media
    import mujoco
    from mujoco import mjx
    
    # Add project root to path for imports
    project_root = Path(__file__).parent.parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    from mujoco_playground import registry, locomotion
    from src.locomotion_training.envs.go1_simple_navigation import Go1SimpleNavigation, navigation_config
    from src.locomotion_training.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
    from src.locomotion_training.utils.video import VideoRenderer, create_joystick_command_overlay
    
    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}\n")
    
    # Create a navigation environment class that uses our physical walls XML
    class Go1NavigationWithWalls(Go1SimpleNavigation):
        """Navigation environment with physical walls visible."""
        
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Look for XML in assets directory
            xml_path = project_root / "src" / "navigation_training" / "assets" / "go1_navigation_with_physical_walls.xml"
            
            if xml_path.exists():
                # Read and update the XML with correct meshdir path
                import xml.etree.ElementTree as ET
                tree = ET.parse(xml_path)
                root = tree.getroot()
                
                # Find the correct mesh directory
                mesh_dir = project_root / "venv/lib/python3.11/site-packages/mujoco_playground/external_deps/mujoco_menagerie/unitree_go1/assets"
                if not mesh_dir.exists():
                    mesh_dir = project_root / "venv/lib/python3.10/site-packages/mujoco_playground/external_deps/mujoco_menagerie/unitree_go1/assets"
                
                # Update compiler meshdir attribute
                compiler = root.find('compiler')
                if compiler is not None:
                    compiler.set('meshdir', str(mesh_dir))
                
                # Convert tree back to string
                xml_string = ET.tostring(root, encoding='unicode')
                
                # Create MuJoCo model from string
                self._mj_model = mujoco.MjModel.from_xml_string(xml_string)
                self._mjx_model = mjx.put_model(self._mj_model)
            else:
                print(f"Warning: Wall XML not found at {xml_path}, using default environment")
    
    # Load policies
    print("1. Loading checkpoints...")
    checkpointer = ocp.PyTreeCheckpointer()
    
    # Locomotion checkpoint - use provided or default
    if locomotion_checkpoint:
        loc_checkpoint_path = Path(locomotion_checkpoint)
    else:
        # Default path (relative to project root)
        loc_checkpoint_path = project_root / "examples/checkpoints/Go1JoystickFlatTerrain_20250630_224046/best"
    
    if not loc_checkpoint_path.exists():
        print(f"Error: Locomotion checkpoint not found at {loc_checkpoint_path}")
        return False
    
    print(f"Loading locomotion checkpoint: {loc_checkpoint_path}")
    loc_data = checkpointer.restore(str(loc_checkpoint_path))
    normalizer_params = loc_data[0]
    policy_params = loc_data[1]
    
    class LocomotionPolicyNetwork(nn.Module):
        @nn.compact
        def __call__(self, x):
            x = nn.Dense(512, name='hidden_0')(x)
            x = nn.swish(x)
            x = nn.Dense(256, name='hidden_1')(x)
            x = nn.swish(x)
            x = nn.Dense(128, name='hidden_2')(x)
            x = nn.swish(x)
            x = nn.Dense(24, name='hidden_3')(x)
            return x
    
    locomotion_network = LocomotionPolicyNetwork()
    
    def locomotion_apply_fn(full_params, obs):
        mean = normalizer_params['mean']['state']
        summed_var = normalizer_params['summed_variance']['state']
        count = normalizer_params['count']
        
        normalized_obs = (obs - mean) / jp.sqrt(summed_var / count + 1e-5)
        actions = locomotion_network.apply({'params': policy_params['params']}, normalized_obs)
        return jp.tanh(actions[..., :12])
    
    # Navigation checkpoint - use provided or default
    if nav_checkpoint:
        nav_checkpoint_path = Path(nav_checkpoint)
    else:
        # Default path (relative to project root)
        nav_checkpoint_path = project_root / "examples/checkpoints/navigation_binary_20250902_081528/final"
        
        # Try some fallback paths if default doesn't exist
        if not nav_checkpoint_path.exists():
            fallbacks = [
                project_root / "checkpoints/navigation_binary_20250805_224633/best",
                project_root / "checkpoints/navigation_binary_20250802_000325/best",
                project_root / "checkpoints/navigation_binary_20250801_223535/best"
            ]
            for fallback in fallbacks:
                if fallback.exists():
                    nav_checkpoint_path = fallback
                    print(f"Using fallback checkpoint: {nav_checkpoint_path}")
                    break
    
    if not nav_checkpoint_path.exists():
        print(f"Error: Navigation checkpoint not found at {nav_checkpoint_path}")
        return False
    
    print(f"Loading navigation checkpoint: {nav_checkpoint_path}")
    nav_data = checkpointer.restore(str(nav_checkpoint_path))
    print(f"Navigation checkpoint structure: {nav_data.keys() if hasattr(nav_data, 'keys') else 'Not a dict'}")
    
    # Handle different checkpoint formats
    if isinstance(nav_data, dict):
        if 'params' in nav_data:
            # New format from training script
            nav_params = nav_data['params']
            nav_normalizer = nav_params[0]
            nav_policy_params = nav_params[1]
        else:
            # Try direct keys
            nav_normalizer = nav_data.get('normalizer_params', nav_data.get('0'))
            nav_policy_params = nav_data.get('policy_params', nav_data.get('1'))
    else:
        # Old format - direct list
        nav_normalizer = nav_data[0]
        nav_policy_params = nav_data[1]
    
    print("✓ Checkpoints loaded\n")
    
    # Create environment with walls
    print("2. Creating environment with physical walls...")
    locomotion.register_environment(
        env_name="Go1NavigationWithWalls",
        env_class=Go1NavigationWithWalls,
        cfg_class=navigation_config
    )
    
    base_env = registry.load("Go1NavigationWithWalls")
    env = HierarchicalNavigationWrapper(
        env=base_env,
        locomotion_apply_fn=locomotion_apply_fn,
        locomotion_params=(normalizer_params, policy_params),
        locomotion_obs_size=48
    )
    print("✓ Environment created with physical walls\n")
    print(f"  Room size: {base_env._room_size}m x {base_env._room_size}m")
    print(f"  Wall boundaries: ±4.5m (red walls)")
    print(f"  Goal radius: {base_env._goal_radius}m\n")
    
    # Create navigation network
    class NavigationPolicyNetwork(nn.Module):
        @nn.compact
        def __call__(self, x):
            x = nn.Dense(128, name='hidden_0')(x)
            x = nn.swish(x)
            x = nn.Dense(128, name='hidden_1')(x)
            x = nn.swish(x)
            x = nn.Dense(6, name='hidden_2')(x)
            return x
    
    navigation_network = NavigationPolicyNetwork()
    
    @jax.jit
    def navigation_inference_fn(obs, key):
        mean = nav_normalizer['mean']
        std = nav_normalizer['std']
        normalized_obs = (obs - mean) / (std + 1e-8)
        
        dist_params = navigation_network.apply({'params': nav_policy_params['params']}, normalized_obs)
        mean_action = dist_params[..., :3]
        log_std = dist_params[..., 3:]
        
        # Deterministic action for evaluation
        action = jp.tanh(mean_action)
        
        # Scale actions to match locomotion policy's expected command range
        action_scale = jp.array([3.0, 3.0, 2.0])  # Conservative scale factors for [vx, vy, vyaw]
        scaled_action = action * action_scale
        
        # Clip to safe locomotion ranges  
        max_limits = jp.array([1.2, 0.6, 0.8])  # Slightly conservative limits
        final_action = jp.clip(scaled_action, -max_limits, max_limits)
        
        return final_action
    
    print("3. Running evaluation episode...")
    
    video_renderer = VideoRenderer(
        camera="track",
        width=640,
        height=480,
        render_every=2,
        show_contacts=False  # Hide contact force visualizations for cleaner video
    )
    
    # Run episode with different seed
    rng = jax.random.PRNGKey(12345)
    rng, reset_rng = jax.random.split(rng)
    
    print("   Resetting environment...")
    reset_fn = jax.jit(env.reset)
    state = reset_fn(reset_rng)
    print("   ✓ Reset complete")
    
    # Get goal info
    goal_pos = state.info['goal_position']
    initial_robot_pos = state.data.xpos[base_env._torso_body_id]
    initial_distance = jp.sqrt((goal_pos[0] - initial_robot_pos[0])**2 + 
                              (goal_pos[1] - initial_robot_pos[1])**2)
    print(f"   Goal position: ({float(goal_pos[0]):.2f}, {float(goal_pos[1]):.2f})")
    print(f"   Initial distance: {float(initial_distance):.2f}m")
    
    rollout = []
    overlays = []
    distances = []
    robot_positions = []
    success = False
    
    step_fn = jax.jit(env.step)
    
    print("\n   Running episode steps...")
    max_steps = 500  # Longer episode to give robot more time to reach goal
    for step in range(max_steps):
        rng, act_rng = jax.random.split(rng)
        
        action = navigation_inference_fn(state.obs, act_rng)
        
        state = step_fn(state, action)
        rollout.append(state)
        
        # Track robot position and distance
        robot_pos = state.data.xpos[base_env._torso_body_id]
        robot_positions.append([float(robot_pos[0]), float(robot_pos[1])])
        distance = jp.sqrt((goal_pos[0] - robot_pos[0])**2 + (goal_pos[1] - robot_pos[1])**2)
        distances.append(float(distance))
        
        # Create joystick overlay
        overlay = create_joystick_command_overlay(state, base_env, action, 1.0)
        overlays.append(overlay)
        
        if hasattr(state.info, 'goal_reached') and bool(state.info['goal_reached']):
            success = True
            print(f"   ✓ Goal reached at step {step}!")
            break
        
        if state.done:
            print(f"   Episode terminated at step {step}")
            break
        
        if step % 50 == 0 and step > 0:
            print(f"   Step {step}/{max_steps} - Distance to goal: {distance:.2f}m")
    
    final_distance = distances[-1] if distances else initial_distance
    print(f"\n   Episode complete:")
    print(f"   - Success: {'Yes' if success else 'No'}")
    print(f"   - Final distance: {final_distance:.2f}m")
    print(f"   - Distance improvement: {float(initial_distance - final_distance):.2f}m")
    
    # Generate video
    print("\n4. Generating video with physical walls...")
    
    # Determine output path
    if output_path:
        video_path = Path(output_path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_dir = project_root / "videos"
        video_dir.mkdir(exist_ok=True)
        video_path = video_dir / f"navigation_walls_{timestamp}.mp4"
    
    # Render frames
    frames = video_renderer.render(
        env=base_env,
        trajectory=rollout,
        modify_scene_fns=overlays,
        save_path=None  # Don't save yet, we'll add overlay first
    )
    
    print(f"   Adding information overlay...")
    
    # Add text overlay to frames
    annotated_frames = []
    for i, frame in enumerate(frames):
        # Create a copy to modify
        frame_copy = frame.copy()
        
        # Add semi-transparent background for text
        overlay = frame_copy.copy()
        cv2.rectangle(overlay, (10, 10), (320, 140), (0, 0, 0), -1)
        frame_copy = cv2.addWeighted(frame_copy, 0.7, overlay, 0.3, 0)
        
        # Add text
        step_num = i * 2  # render_every=2
        distance = distances[min(step_num, len(distances)-1)]
        robot_x, robot_y = robot_positions[min(step_num, len(robot_positions)-1)]
        
        cv2.putText(frame_copy, f"Navigation with Physical Walls", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame_copy, f"Goal: ({float(goal_pos[0]):.1f}, {float(goal_pos[1]):.1f})", 
                    (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame_copy, f"Robot: ({robot_x:.1f}, {robot_y:.1f})", 
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame_copy, f"Distance: {distance:.2f}m", 
                    (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame_copy, f"Step: {step_num}", 
                    (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame_copy, f"Walls at: +/-4.5m", 
                    (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 1)
        
        # Add success indicator if reached
        if success and step_num >= len(rollout) - 2:
            cv2.putText(frame_copy, "GOAL REACHED!", (200, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        
        # Add wall info
        cv2.putText(frame_copy, "Red walls visible at boundaries", (420, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 100, 100), 1)
        
        annotated_frames.append(frame_copy)
    
    # Save video with annotations
    media.write_video(str(video_path), annotated_frames, fps=video_renderer.fps)
    
    print(f"\n✓ Video saved successfully!")
    print(f"  Path: {video_path}")
    print(f"  Frames: {len(frames)}")
    print(f"  Duration: {len(frames) / video_renderer.fps:.1f}s")
    print(f"  Resolution: {video_renderer.width}x{video_renderer.height}")
    print(f"\n🎉 Navigation video with physical walls complete!")
    print("\nThe video shows:")
    print("- Red physical walls at ±4.5m boundaries")
    print("- Green goal marker at the target location")
    print("- Robot navigating while avoiding the walls")
    
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate navigation video with physical walls")
    parser.add_argument('--nav_checkpoint', type=str, help='Path to navigation checkpoint')
    parser.add_argument('--locomotion_checkpoint', type=str, help='Path to locomotion checkpoint')
    parser.add_argument('--output', type=str, help='Output video path')
    parser.add_argument('--num_episodes', type=int, default=1, help='Number of episodes to run')
    
    args = parser.parse_args()
    
    success = main(
        nav_checkpoint=args.nav_checkpoint,
        locomotion_checkpoint=args.locomotion_checkpoint,
        output_path=args.output,
        num_episodes=args.num_episodes
    )
    
    sys.exit(0 if success else 1)