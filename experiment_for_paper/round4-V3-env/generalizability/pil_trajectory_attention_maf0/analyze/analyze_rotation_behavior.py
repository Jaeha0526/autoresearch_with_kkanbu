"""
Analyze in-place rotation vs oscillatory indecision in MAF0 attention model.

Definitions:
- "In-place rotation": vx < 0.1 AND |vyaw| > 0.3 (robot nearly stopped, turning)
- "Deliberate rotation": in-place rotation where vyaw sign is consistent over a window
- "Oscillatory indecision": in-place rotation where vyaw sign flips rapidly

We use a sliding window to detect sign changes in vyaw.
"""

import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path("experiment_for_paper/round4-V3-env/generalizability")
MAF0 = BASE / "pil_trajectory_attention_maf0"
ORIG = BASE / "pil_trajectory_attention"
OUT = MAF0 / "analyze"

CTRL_DT = 0.02
VX_THRESH = 0.1        # "near zero" forward speed
VYAW_THRESH = 0.3      # "significant" angular velocity
SIGN_WINDOW = 25       # 0.5s window for sign-change detection
SIGN_FLIP_THRESH = 3   # >=3 sign flips in window = oscillatory

DENSITIES = ["intensity_0_01", "intensity_0_02", "intensity_0_08", "intensity_0_16"]
DENSITY_LABELS = {
    "intensity_0_01": "0.01",
    "intensity_0_02": "0.02",
    "intensity_0_08": "0.08",
    "intensity_0_16": "0.16",
}


def count_sign_flips(vyaw, window_size):
    """For each timestep, count vyaw sign flips in surrounding window."""
    n = len(vyaw)
    signs = np.sign(vyaw)
    # Replace 0 with previous sign
    for i in range(1, n):
        if signs[i] == 0:
            signs[i] = signs[i-1]
    flips = np.zeros(n, dtype=int)
    sign_changes = np.abs(np.diff(signs)) > 0  # True where sign flips
    # Cumulative sum for fast windowed counting
    cum = np.concatenate([[0], np.cumsum(sign_changes)])
    half = window_size // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n - 1, i + half)
        flips[i] = cum[hi] - cum[lo]
    return flips


def analyze_density(density, condition_path):
    """Analyze rotation behavior for one density condition."""
    cmd_path = condition_path / "density" / density / "commands.npy"
    steps_path = condition_path / "density" / density / "steps_to_goal.npy"
    metrics_path = condition_path / "density" / density / "metrics.json"

    if not cmd_path.exists():
        return None

    commands = np.load(cmd_path)       # (num_episodes, episode_length, 3)
    steps = np.load(steps_path)        # (num_episodes,)
    with open(metrics_path) as f:
        metrics = json.load(f)

    num_episodes, episode_length, _ = commands.shape
    successes = steps < episode_length

    results = {
        "density": DENSITY_LABELS[density],
        "num_episodes": int(num_episodes),
        "success_rate": float(metrics["metrics"]["success_rate"]),
        "episodes": [],
    }

    # Aggregate counters
    total_steps = 0
    total_inplace = 0
    total_deliberate = 0
    total_oscillatory = 0
    total_normal = 0  # not in-place rotation

    for ep in range(num_episodes):
        ep_steps = int(steps[ep]) if successes[ep] else episode_length
        vx = commands[ep, :ep_steps, 0]
        vy = commands[ep, :ep_steps, 1]
        vyaw = commands[ep, :ep_steps, 2]

        # In-place rotation mask
        inplace_mask = (vx < VX_THRESH) & (np.abs(vyaw) > VYAW_THRESH)
        n_inplace = int(np.sum(inplace_mask))

        # Sign flips in vyaw for in-place timesteps
        sign_flips = count_sign_flips(vyaw, SIGN_WINDOW)

        # Classify in-place rotation timesteps
        oscillatory_mask = inplace_mask & (sign_flips >= SIGN_FLIP_THRESH)
        deliberate_mask = inplace_mask & (sign_flips < SIGN_FLIP_THRESH)

        n_oscillatory = int(np.sum(oscillatory_mask))
        n_deliberate = int(np.sum(deliberate_mask))
        n_normal = ep_steps - n_inplace

        total_steps += ep_steps
        total_inplace += n_inplace
        total_deliberate += n_deliberate
        total_oscillatory += n_oscillatory
        total_normal += n_normal

        # Detect contiguous in-place rotation segments
        segments = []
        if n_inplace > 0:
            # Find contiguous segments of in-place rotation
            diff = np.diff(np.concatenate([[0], inplace_mask.astype(int), [0]]))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for s, e in zip(starts, ends):
                seg_len = e - s
                seg_oscillatory = int(np.sum(oscillatory_mask[s:e]))
                seg_deliberate = int(np.sum(deliberate_mask[s:e]))
                seg_type = "oscillatory" if seg_oscillatory > seg_deliberate else "deliberate"
                segments.append({
                    "start_step": int(s),
                    "end_step": int(e),
                    "duration_steps": int(seg_len),
                    "duration_sec": round(seg_len * CTRL_DT, 2),
                    "type": seg_type,
                    "oscillatory_frac": round(seg_oscillatory / seg_len, 3) if seg_len > 0 else 0,
                })

        ep_result = {
            "episode": ep + 1,
            "success": bool(successes[ep]),
            "total_steps": ep_steps,
            "inplace_steps": n_inplace,
            "inplace_frac": round(n_inplace / ep_steps, 4) if ep_steps > 0 else 0,
            "deliberate_steps": n_deliberate,
            "oscillatory_steps": n_oscillatory,
            "oscillatory_of_inplace_frac": round(n_oscillatory / n_inplace, 4) if n_inplace > 0 else 0,
            "num_segments": len(segments),
            "longest_segment_sec": max((s["duration_sec"] for s in segments), default=0),
            "segments": segments,
        }
        results["episodes"].append(ep_result)

    # Aggregate
    results["aggregate"] = {
        "total_steps": total_steps,
        "inplace_steps": total_inplace,
        "inplace_frac": round(total_inplace / total_steps, 4) if total_steps > 0 else 0,
        "deliberate_steps": total_deliberate,
        "deliberate_frac_of_inplace": round(total_deliberate / total_inplace, 4) if total_inplace > 0 else 0,
        "oscillatory_steps": total_oscillatory,
        "oscillatory_frac_of_inplace": round(total_oscillatory / total_inplace, 4) if total_inplace > 0 else 0,
        "normal_steps": total_normal,
        "normal_frac": round(total_normal / total_steps, 4) if total_steps > 0 else 0,
    }

    # Per-episode summary for success vs failure
    success_eps = [e for e in results["episodes"] if e["success"]]
    failure_eps = [e for e in results["episodes"] if not e["success"]]

    for label, eps in [("success_episodes", success_eps), ("failure_episodes", failure_eps)]:
        if eps:
            results["aggregate"][label] = {
                "count": len(eps),
                "mean_inplace_frac": round(np.mean([e["inplace_frac"] for e in eps]), 4),
                "mean_oscillatory_of_inplace": round(
                    np.mean([e["oscillatory_of_inplace_frac"] for e in eps if e["inplace_steps"] > 0]), 4
                ) if any(e["inplace_steps"] > 0 for e in eps) else 0,
                "mean_longest_segment_sec": round(np.mean([e["longest_segment_sec"] for e in eps]), 2),
            }

    return results


def plot_summary(all_results):
    """Create summary plots."""
    densities = []
    inplace_fracs = []
    deliberate_fracs = []
    oscillatory_fracs = []
    normal_fracs = []

    for r in all_results:
        densities.append(r["density"])
        agg = r["aggregate"]
        inplace_fracs.append(agg["inplace_frac"])
        total = agg["total_steps"]
        deliberate_fracs.append(agg["deliberate_steps"] / total if total > 0 else 0)
        oscillatory_fracs.append(agg["oscillatory_steps"] / total if total > 0 else 0)
        normal_fracs.append(agg["normal_frac"])

    # Plot 1: Stacked bar - fraction of time in each behavior
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    ax = axes[0]
    x = np.arange(len(densities))
    width = 0.5
    ax.bar(x, normal_fracs, width, label='Normal driving', color='#4CAF50', alpha=0.8)
    ax.bar(x, deliberate_fracs, width, bottom=normal_fracs, label='Deliberate rotation', color='#2196F3', alpha=0.8)
    bottoms = [n + d for n, d in zip(normal_fracs, deliberate_fracs)]
    ax.bar(x, oscillatory_fracs, width, bottom=bottoms, label='Oscillatory indecision', color='#F44336', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(densities)
    ax.set_xlabel('Obstacle Density (trees/m²)', fontsize=12)
    ax.set_ylabel('Fraction of Total Timesteps', fontsize=12)
    ax.set_title('Time Budget Allocation', fontsize=13, fontweight='bold')
    ax.legend(loc='upper left')
    ax.set_ylim(0, 1.05)
    for i, (d, o) in enumerate(zip(deliberate_fracs, oscillatory_fracs)):
        if d + o > 0.01:
            ax.text(i, bottoms[i] + oscillatory_fracs[i] + 0.01,
                    f'{(d+o)*100:.1f}%', ha='center', fontsize=10, fontweight='bold')

    # Plot 2: Of in-place rotation time, what fraction is oscillatory vs deliberate
    ax = axes[1]
    osc_of_inplace = []
    del_of_inplace = []
    for r in all_results:
        agg = r["aggregate"]
        if agg["inplace_steps"] > 0:
            osc_of_inplace.append(agg["oscillatory_frac_of_inplace"])
            del_of_inplace.append(agg["deliberate_frac_of_inplace"])
        else:
            osc_of_inplace.append(0)
            del_of_inplace.append(0)

    ax.bar(x, del_of_inplace, width, label='Deliberate', color='#2196F3', alpha=0.8)
    ax.bar(x, osc_of_inplace, width, bottom=del_of_inplace, label='Oscillatory', color='#F44336', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(densities)
    ax.set_xlabel('Obstacle Density (trees/m²)', fontsize=12)
    ax.set_ylabel('Fraction of In-Place Rotation Time', fontsize=12)
    ax.set_title('Composition of In-Place Rotation', fontsize=13, fontweight='bold')
    ax.legend()
    ax.set_ylim(0, 1.05)
    for i, o in enumerate(osc_of_inplace):
        total_ip = osc_of_inplace[i] + del_of_inplace[i]
        if total_ip > 0:
            ax.text(i, total_ip + 0.02, f'{o*100:.0f}% osc', ha='center', fontsize=10, color='#F44336')

    # Plot 3: Per-episode in-place rotation fraction, success vs failure
    ax = axes[2]
    for r in all_results:
        d = float(r["density"])
        for ep in r["episodes"]:
            color = '#4CAF50' if ep["success"] else '#F44336'
            marker = 'o' if ep["success"] else 'x'
            alpha = 0.6
            ax.scatter(d, ep["inplace_frac"], c=color, marker=marker, alpha=alpha, s=40)

    # Add means
    for r in all_results:
        d = float(r["density"])
        success_fracs = [e["inplace_frac"] for e in r["episodes"] if e["success"]]
        failure_fracs = [e["inplace_frac"] for e in r["episodes"] if not e["success"]]
        if success_fracs:
            ax.scatter(d - 0.003, np.mean(success_fracs), c='#2E7D32', marker='D', s=120,
                       edgecolors='black', linewidths=1.5, zorder=5, label='Success mean' if d == 0.01 else '')
        if failure_fracs:
            ax.scatter(d + 0.003, np.mean(failure_fracs), c='#C62828', marker='D', s=120,
                       edgecolors='black', linewidths=1.5, zorder=5, label='Failure mean' if d == 0.01 else '')

    ax.set_xlabel('Obstacle Density (trees/m²)', fontsize=12)
    ax.set_ylabel('In-Place Rotation Fraction', fontsize=12)
    ax.set_title('Per-Episode Rotation vs Outcome', fontsize=13, fontweight='bold')
    ax.legend(loc='upper left')
    ax.set_xscale('log')

    plt.tight_layout()
    plt.savefig(OUT / "rotation_behavior_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUT / 'rotation_behavior_summary.png'}")

    # Plot 4: Segment duration histogram
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, r in enumerate(all_results):
        ax = axes[idx // 2][idx % 2]
        delib_durations = []
        osc_durations = []
        for ep in r["episodes"]:
            for seg in ep["segments"]:
                if seg["type"] == "deliberate":
                    delib_durations.append(seg["duration_sec"])
                else:
                    osc_durations.append(seg["duration_sec"])

        bins = np.linspace(0, max(max(delib_durations + osc_durations, default=1), 1), 30)
        if delib_durations:
            ax.hist(delib_durations, bins=bins, alpha=0.7, color='#2196F3',
                    label=f'Deliberate (n={len(delib_durations)})')
        if osc_durations:
            ax.hist(osc_durations, bins=bins, alpha=0.7, color='#F44336',
                    label=f'Oscillatory (n={len(osc_durations)})')
        ax.set_xlabel('Segment Duration (s)')
        ax.set_ylabel('Count')
        ax.set_title(f'Density {r["density"]}')
        ax.legend()

    plt.suptitle('Duration of In-Place Rotation Segments', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT / "segment_duration_histogram.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUT / 'segment_duration_histogram.png'}")


def print_report(all_results):
    """Print text summary report."""
    print("\n" + "="*80)
    print("MAF0 ROTATION BEHAVIOR ANALYSIS")
    print("="*80)
    print(f"\nDefinitions:")
    print(f"  In-place rotation: vx < {VX_THRESH} m/s AND |vyaw| > {VYAW_THRESH} rad/s")
    print(f"  Oscillatory: >= {SIGN_FLIP_THRESH} vyaw sign flips in {SIGN_WINDOW}-step ({SIGN_WINDOW*CTRL_DT}s) window")
    print(f"  Deliberate: in-place rotation without rapid sign flips")
    print()

    print(f"{'Density':>8} | {'In-place':>10} | {'Deliberate':>10} | {'Oscillatory':>12} | {'Osc/InPlace':>11} | {'Success':>8}")
    print("-" * 80)
    for r in all_results:
        agg = r["aggregate"]
        print(f"{r['density']:>8} | "
              f"{agg['inplace_frac']*100:>9.1f}% | "
              f"{agg['deliberate_steps']/agg['total_steps']*100:>9.1f}% | "
              f"{agg['oscillatory_steps']/agg['total_steps']*100:>11.1f}% | "
              f"{agg['oscillatory_frac_of_inplace']*100:>10.1f}% | "
              f"{r['success_rate']*100:>7.1f}%")

    print()
    print("Success vs Failure breakdown:")
    print(f"{'Density':>8} | {'Group':>10} | {'N':>3} | {'Mean InPlace%':>14} | {'Mean Osc/IP%':>13} | {'Mean Longest Seg':>16}")
    print("-" * 85)
    for r in all_results:
        agg = r["aggregate"]
        for label in ["success_episodes", "failure_episodes"]:
            if label in agg:
                info = agg[label]
                group = "Success" if "success" in label else "Failure"
                print(f"{r['density']:>8} | {group:>10} | {info['count']:>3} | "
                      f"{info['mean_inplace_frac']*100:>13.1f}% | "
                      f"{info['mean_oscillatory_of_inplace']*100:>12.1f}% | "
                      f"{info['mean_longest_segment_sec']:>14.2f}s")


if __name__ == "__main__":
    all_results = []
    for density in DENSITIES:
        print(f"Analyzing {density}...")
        result = analyze_density(density, MAF0)
        if result:
            all_results.append(result)

    # Save full JSON
    with open(OUT / "rotation_analysis.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {OUT / 'rotation_analysis.json'}")

    print_report(all_results)
    plot_summary(all_results)
