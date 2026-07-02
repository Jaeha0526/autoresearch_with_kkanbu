#!/usr/bin/env python3
"""
Master script to generate all comparison plots for density, room size, and obstacle radius.

This script runs all three plotting scripts in sequence:
1. plot_density_comparison.py
2. plot_room_size_comparison.py  
3. plot_obstacle_radius_comparison.py

Output directories:
- experiment_for_paper/round4-V3-env/generalizability/comparison/density/
- experiment_for_paper/round4-V3-env/generalizability/comparison/room_size/
- experiment_for_paper/round4-V3-env/generalizability/comparison/obstacle_radius/
"""
import subprocess
import sys
from pathlib import Path
import time

def run_script(script_path, description):
    """Run a Python script and handle any errors."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Script: {script_path}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Run the script and capture output
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=Path.cwd(),
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        # Print the output
        if result.stdout:
            print("Output:")
            print(result.stdout)
        
        if result.stderr:
            print("Warnings/Errors:")
            print(result.stderr)
        
        if result.returncode == 0:
            elapsed = time.time() - start_time
            print(f"✅ {description} completed successfully in {elapsed:.1f}s")
            return True
        else:
            print(f"❌ {description} failed with return code {result.returncode}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {description} timed out after 5 minutes")
        return False
    except Exception as e:
        print(f"💥 {description} failed with exception: {e}")
        return False

def main():
    """Run all comparison plotting scripts."""
    print("🚀 Starting generation of all comparison plots...")
    print(f"Working directory: {Path.cwd()}")
    
    # Define scripts to run
    scripts = [
        {
            "path": "experiment_for_paper/round4-V3-env/generalizability/comparison/plot_density_comparison.py",
            "description": "Density comparison plots (V2 vs V3, MAF0 variants, Pure vs Privileged RL)"
        },
        {
            "path": "experiment_for_paper/round4-V3-env/generalizability/comparison/plot_room_size_comparison.py", 
            "description": "Room size comparison plots (V3 methods, Pure vs Privileged RL, V2 vs V3)"
        },
        {
            "path": "experiment_for_paper/round4-V3-env/generalizability/comparison/plot_obstacle_radius_comparison.py",
            "description": "Obstacle radius comparison plots (V2 vs V3, V3 variants, Pure vs Privileged RL)"
        }
    ]
    
    # Track results
    results = []
    total_start_time = time.time()
    
    # Run each script
    for script_info in scripts:
        script_path = Path(script_info["path"])
        
        # Check if script exists
        if not script_path.exists():
            print(f"❌ Script not found: {script_path}")
            results.append(False)
            continue
            
        # Run the script
        success = run_script(script_path, script_info["description"])
        results.append(success)
    
    # Summary
    total_elapsed = time.time() - total_start_time
    successful = sum(results)
    total = len(results)
    
    print(f"\n{'='*60}")
    print("📊 FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Total scripts run: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {total - successful}")
    print(f"Total time: {total_elapsed:.1f}s")
    
    if successful == total:
        print("🎉 All comparison plots generated successfully!")
        print("\n📁 Generated plot directories:")
        print("   • experiment_for_paper/round4-V3-env/generalizability/comparison/density/")
        print("   • experiment_for_paper/round4-V3-env/generalizability/comparison/room_size/")
        print("   • experiment_for_paper/round4-V3-env/generalizability/comparison/obstacle_radius/")
    else:
        print("⚠️  Some scripts failed. Check the output above for details.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)