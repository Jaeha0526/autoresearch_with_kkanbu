"""Numerical comparison of velocity commands: Original (MAF=0.3) vs MAF0 (MAF=0.0)."""

import numpy as np
import json
import os
from scipy import stats

BASE = "experiment_for_paper/round4-V3-env/generalizability"
ORIG = f"{BASE}/pil_trajectory_attention/density"
MAF0 = f"{BASE}/pil_trajectory_attention_maf0/density"
DENSITIES = ["intensity_0_01", "intensity_0_02", "intensity_0_08", "intensity_0_16"]
LABELS = {"intensity_0_01": "0.01", "intensity_0_02": "0.02", "intensity_0_08": "0.08", "intensity_0_16": "0.16"}

def load_commands(path):
    return np.load(os.path.join(path, "commands.npy"))

def load_steps(path):
    return np.load(os.path.join(path, "steps_to_goal.npy"))

def load_metrics(path):
    with open(os.path.join(path, "metrics.json")) as f:
        return json.load(f)

def compute_stats(cmds):
    """cmds: (num_episodes, episode_length, 3)"""
    # Flatten to (N, 3)
    flat = cmds.reshape(-1, 3)
    vx, vy, vyaw = flat[:, 0], flat[:, 1], flat[:, 2]

    results = {}
    for name, arr in [("vx", vx), ("vy", vy), ("vyaw", vyaw)]:
        results[name] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "median": float(np.median(arr)),
        }

    # Fractions
    results["frac_vx_lt_0.1"] = float(np.mean(vx < 0.1))
    results["frac_vyaw_gt_0.5"] = float(np.mean(np.abs(vyaw) > 0.5))
    results["frac_inplace_rot"] = float(np.mean((vx < 0.1) & (np.abs(vyaw) > 0.3)))

    # Correlation between vx and |vyaw|
    results["corr_vx_absyaw"] = float(np.corrcoef(vx, np.abs(vyaw))[0, 1])
    results["corr_vx_vyaw"] = float(np.corrcoef(vx, vyaw)[0, 1])

    return results

def phase_stats(cmds, split=100):
    """Stats for initial vs steady state."""
    n_ep, ep_len, _ = cmds.shape
    early = cmds[:, :min(split, ep_len), :].reshape(-1, 3)
    late = cmds[:, min(split, ep_len):, :].reshape(-1, 3)

    results = {}
    for phase_name, arr in [("early", early), ("late", late)]:
        if len(arr) == 0:
            continue
        vx, vy, vyaw = arr[:, 0], arr[:, 1], arr[:, 2]
        results[phase_name] = {
            "vx_mean": float(np.mean(vx)), "vx_std": float(np.std(vx)),
            "vy_mean": float(np.mean(vy)), "vy_std": float(np.std(vy)),
            "vyaw_mean": float(np.mean(vyaw)), "vyaw_std": float(np.std(vyaw)),
            "frac_vx_lt_0.1": float(np.mean(vx < 0.1)),
            "frac_inplace_rot": float(np.mean((vx < 0.1) & (np.abs(vyaw) > 0.3))),
        }
    return results

def print_table_row(label, vals, fmt=".4f"):
    parts = [f"{label:<30s}"]
    for v in vals:
        if isinstance(v, str):
            parts.append(f"{v:>12s}")
        else:
            parts.append(f"{v:>12{fmt}}")
    print(" | ".join(parts))

# ============================================================
print("=" * 120)
print("VELOCITY COMMAND ANALYSIS: Original (MAF=0.3) vs MAF0 (MAF=0.0)")
print("=" * 120)

for density in DENSITIES:
    orig_path = os.path.join(ORIG, density)
    maf0_path = os.path.join(MAF0, density)

    cmds_orig = load_commands(orig_path)
    cmds_maf0 = load_commands(maf0_path)

    print(f"\n{'='*120}")
    print(f"DENSITY: {LABELS[density]}  |  Original shape: {cmds_orig.shape}  |  MAF0 shape: {cmds_maf0.shape}")
    print(f"{'='*120}")

    s_orig = compute_stats(cmds_orig)
    s_maf0 = compute_stats(cmds_maf0)

    # --- Overall Stats Table ---
    print(f"\n--- Overall Command Statistics ---")
    header = f"{'Metric':<30s} | {'Orig Mean':>12s} | {'Orig Std':>12s} | {'MAF0 Mean':>12s} | {'MAF0 Std':>12s} | {'Diff Mean':>12s} | {'t-stat':>12s} | {'p-value':>12s}"
    print(header)
    print("-" * len(header))

    flat_orig = cmds_orig.reshape(-1, 3)
    flat_maf0 = cmds_maf0.reshape(-1, 3)

    for i, name in enumerate(["vx", "vy", "vyaw"]):
        o = flat_orig[:, i]
        m = flat_maf0[:, i]
        # Welch's t-test (subsample for speed if huge)
        n = min(100000, len(o), len(m))
        rng = np.random.default_rng(42)
        o_sub = rng.choice(o, n, replace=False)
        m_sub = rng.choice(m, n, replace=False)
        t_stat, p_val = stats.ttest_ind(o_sub, m_sub, equal_var=False)

        diff = s_maf0[name]["mean"] - s_orig[name]["mean"]
        print(f"{name:<30s} | {s_orig[name]['mean']:>12.4f} | {s_orig[name]['std']:>12.4f} | "
              f"{s_maf0[name]['mean']:>12.4f} | {s_maf0[name]['std']:>12.4f} | "
              f"{diff:>12.4f} | {t_stat:>12.2f} | {p_val:>12.2e}")

    print(f"\n--- Min/Max ---")
    for name in ["vx", "vy", "vyaw"]:
        print(f"  {name}: Orig [{s_orig[name]['min']:.4f}, {s_orig[name]['max']:.4f}]  "
              f"MAF0 [{s_maf0[name]['min']:.4f}, {s_maf0[name]['max']:.4f}]")

    # --- Behavioral Fractions ---
    print(f"\n--- Behavioral Fractions ---")
    frac_header = f"{'Metric':<40s} | {'Original':>12s} | {'MAF0':>12s} | {'Diff':>12s}"
    print(frac_header)
    print("-" * len(frac_header))
    for key in ["frac_vx_lt_0.1", "frac_vyaw_gt_0.5", "frac_inplace_rot"]:
        nice = {"frac_vx_lt_0.1": "vx < 0.1 (near-zero fwd)",
                "frac_vyaw_gt_0.5": "|vyaw| > 0.5 (high angular)",
                "frac_inplace_rot": "vx<0.1 & |vyaw|>0.3 (in-place rot)"}[key]
        o_val = s_orig[key]
        m_val = s_maf0[key]
        print(f"  {nice:<38s} | {o_val:>11.1%} | {m_val:>11.1%} | {m_val-o_val:>+11.1%}")

    # --- Correlations ---
    print(f"\n--- Correlations ---")
    print(f"  corr(vx, |vyaw|):  Orig={s_orig['corr_vx_absyaw']:.4f}  MAF0={s_maf0['corr_vx_absyaw']:.4f}")
    print(f"  corr(vx, vyaw):    Orig={s_orig['corr_vx_vyaw']:.4f}  MAF0={s_maf0['corr_vx_vyaw']:.4f}")

    # --- KS tests on distributions ---
    print(f"\n--- KS Test (Orig vs MAF0 distributions) ---")
    for i, name in enumerate(["vx", "vy", "vyaw"]):
        o = flat_orig[:, i]
        m = flat_maf0[:, i]
        n = min(50000, len(o), len(m))
        rng = np.random.default_rng(42)
        ks_stat, ks_p = stats.ks_2samp(rng.choice(o, n, replace=False),
                                        rng.choice(m, n, replace=False))
        sig = "***" if ks_p < 0.001 else "**" if ks_p < 0.01 else "*" if ks_p < 0.05 else "ns"
        print(f"  {name}: KS={ks_stat:.4f}, p={ks_p:.2e} {sig}")

    # --- Phase Analysis ---
    print(f"\n--- Phase Analysis (First 100 steps vs Rest) ---")
    ph_orig = phase_stats(cmds_orig)
    ph_maf0 = phase_stats(cmds_maf0)

    ph_header = f"{'Phase / Metric':<35s} | {'Orig Early':>10s} | {'Orig Late':>10s} | {'MAF0 Early':>10s} | {'MAF0 Late':>10s}"
    print(ph_header)
    print("-" * len(ph_header))
    for metric in ["vx_mean", "vy_mean", "vyaw_mean", "frac_vx_lt_0.1", "frac_inplace_rot"]:
        nice = metric.replace("_mean", " mean").replace("frac_", "% ")
        oe = ph_orig.get("early", {}).get(metric, float('nan'))
        ol = ph_orig.get("late", {}).get(metric, float('nan'))
        me = ph_maf0.get("early", {}).get(metric, float('nan'))
        ml = ph_maf0.get("late", {}).get(metric, float('nan'))
        if "frac" in metric:
            print(f"  {nice:<33s} | {oe:>9.1%} | {ol:>9.1%} | {me:>9.1%} | {ml:>9.1%}")
        else:
            print(f"  {nice:<33s} | {oe:>10.4f} | {ol:>10.4f} | {me:>10.4f} | {ml:>10.4f}")

    # --- VX histogram bins ---
    print(f"\n--- VX Distribution (binned) ---")
    bins = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]
    o_vx = flat_orig[:, 0]
    m_vx = flat_maf0[:, 0]
    bin_header = f"{'Bin':<20s} | {'Original':>10s} | {'MAF0':>10s}"
    print(bin_header)
    print("-" * len(bin_header))
    for j in range(len(bins)-1):
        lo, hi = bins[j], bins[j+1]
        o_frac = np.mean((o_vx >= lo) & (o_vx < hi))
        m_frac = np.mean((m_vx >= lo) & (m_vx < hi))
        print(f"  [{lo:.2f}, {hi:.2f}){' ':<10s} | {o_frac:>9.1%} | {m_frac:>9.1%}")
    # Last bin: >= 1.5
    o_frac = np.mean(o_vx >= bins[-1])
    m_frac = np.mean(m_vx >= bins[-1])
    print(f"  >= {bins[-1]:.2f}{' ':<14s} | {o_frac:>9.1%} | {m_frac:>9.1%}")

# ============================================================
# Per-episode comparison
# ============================================================
print(f"\n\n{'='*120}")
print("PER-EPISODE COMPARISON: episode_015 at density 0.01")
print(f"{'='*120}")

for ep_name in ["episode_015", "episode_025"]:
    for density in ["intensity_0_01"]:
        orig_ep = os.path.join(ORIG, density, "episode_data", f"{ep_name}.npz")
        maf0_ep = os.path.join(MAF0, density, "episode_data", f"{ep_name}.npz")

        if not (os.path.exists(orig_ep) and os.path.exists(maf0_ep)):
            print(f"  {ep_name}: file not found, skipping")
            continue

        d_orig = np.load(orig_ep)
        d_maf0 = np.load(maf0_ep)

        print(f"\n--- {ep_name} (density {LABELS[density]}) ---")
        print(f"  Keys orig: {list(d_orig.keys())}")
        print(f"  Keys maf0: {list(d_maf0.keys())}")

        # Compare success/steps
        for key in ["success", "steps_to_goal"]:
            if key in d_orig and key in d_maf0:
                print(f"  {key}: Orig={d_orig[key]}  MAF0={d_maf0[key]}")

        if "goal_position" in d_orig:
            print(f"  goal_position: Orig={d_orig['goal_position']}  MAF0={d_maf0['goal_position']}")

        if "commands" in d_orig and "commands" in d_maf0:
            co = d_orig["commands"]
            cm = d_maf0["commands"]
            print(f"  Commands shape: Orig={co.shape}  MAF0={cm.shape}")

            # First 10 timesteps
            print(f"\n  First 10 timesteps vx/vy/vyaw:")
            print(f"  {'Step':<6s} | {'Orig vx':>8s} {'Orig vy':>8s} {'Orig vyaw':>9s} | {'MAF0 vx':>8s} {'MAF0 vy':>8s} {'MAF0 vyaw':>9s}")
            for t in range(min(10, len(co), len(cm))):
                print(f"  {t:<6d} | {co[t,0]:>8.4f} {co[t,1]:>8.4f} {co[t,2]:>9.4f} | {cm[t,0]:>8.4f} {cm[t,1]:>8.4f} {cm[t,2]:>9.4f}")

            # Check if commands are identical
            min_len = min(len(co), len(cm))
            if min_len > 0:
                diff = np.abs(co[:min_len] - cm[:min_len])
                print(f"\n  Command differences (Orig vs MAF0):")
                print(f"    Max abs diff:  vx={np.max(diff[:,0]):.6f}  vy={np.max(diff[:,1]):.6f}  vyaw={np.max(diff[:,2]):.6f}")
                print(f"    Mean abs diff: vx={np.mean(diff[:,0]):.6f}  vy={np.mean(diff[:,1]):.6f}  vyaw={np.mean(diff[:,2]):.6f}")
                identical = np.allclose(co[:min_len], cm[:min_len], atol=1e-5)
                print(f"    Commands identical (atol=1e-5)? {identical}")

# ============================================================
# Metrics comparison
# ============================================================
print(f"\n\n{'='*120}")
print("METRICS COMPARISON (from metrics.json)")
print(f"{'='*120}")

met_header = f"{'Density':<12s} | {'Orig SR':>10s} | {'MAF0 SR':>10s} | {'Orig Steps':>12s} | {'MAF0 Steps':>12s} | {'Orig Coll':>10s} | {'MAF0 Coll':>10s}"
print(met_header)
print("-" * len(met_header))

for density in DENSITIES:
    try:
        m_orig = load_metrics(os.path.join(ORIG, density))
        m_maf0 = load_metrics(os.path.join(MAF0, density))

        # Handle nested metrics
        mo = m_orig.get("metrics", m_orig)
        mm = m_maf0.get("metrics", m_maf0)

        sr_o = mo.get("success_rate", "N/A")
        sr_m = mm.get("success_rate", "N/A")
        st_o = mo.get("mean_steps_to_goal", mo.get("avg_steps_to_goal", "N/A"))
        st_m = mm.get("mean_steps_to_goal", mm.get("avg_steps_to_goal", "N/A"))
        co_o = mo.get("collision_rate", "N/A")
        co_m = mm.get("collision_rate", "N/A")

        def fmt(v):
            if isinstance(v, (int, float)):
                return f"{v:.4f}" if v < 1 else f"{v:.1f}"
            return str(v)

        print(f"  {LABELS[density]:<10s} | {fmt(sr_o):>10s} | {fmt(sr_m):>10s} | {fmt(st_o):>12s} | {fmt(st_m):>12s} | {fmt(co_o):>10s} | {fmt(co_m):>10s}")
    except Exception as e:
        print(f"  {LABELS[density]:<10s} | Error: {e}")

# ============================================================
# Steps to goal comparison
# ============================================================
print(f"\n\n{'='*120}")
print("STEPS TO GOAL DISTRIBUTION")
print(f"{'='*120}")

for density in DENSITIES:
    steps_orig = load_steps(os.path.join(ORIG, density))
    steps_maf0 = load_steps(os.path.join(MAF0, density))

    # Filter successful (steps > 0 typically means success)
    so = steps_orig[steps_orig > 0]
    sm = steps_maf0[steps_maf0 > 0]

    print(f"\n  Density {LABELS[density]}:")
    print(f"    Orig: n={len(so)}, mean={np.mean(so):.1f}, std={np.std(so):.1f}, median={np.median(so):.1f}, min={np.min(so):.0f}, max={np.max(so):.0f}")
    print(f"    MAF0: n={len(sm)}, mean={np.mean(sm):.1f}, std={np.std(sm):.1f}, median={np.median(sm):.1f}, min={np.min(sm):.0f}, max={np.max(sm):.0f}")
    if len(so) > 0 and len(sm) > 0:
        t_stat, p_val = stats.ttest_ind(so, sm, equal_var=False)
        print(f"    t-test: t={t_stat:.2f}, p={p_val:.2e}")

# ============================================================
# Summary
# ============================================================
print(f"\n\n{'='*120}")
print("SUMMARY")
print(f"{'='*120}")
print("""
Key questions answered:
1. Are the velocity commands actually different between Original and MAF0?
2. Does MAF0 show more in-place rotation behavior (low vx + high vyaw)?
3. Is there a correlation between vx and vyaw that differs?
4. Do the differences translate to performance differences?
""")
