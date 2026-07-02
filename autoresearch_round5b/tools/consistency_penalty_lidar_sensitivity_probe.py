"""Mechanism probe for a LIDAR observation-CONSISTENCY / density-invariance penalty
on a plain-MLP BC control student (`architecture_type=="mlp"`, `StudentPolicyNetwork`
core e.g. (512,256,128); the d09 density-invariance family). Promoted from d09-B1.

Question it answers
-------------------
Given a set of trained checkpoints (e.g. a control arm with consistency_lambda=0 and a
treatment arm with consistency_lambda>0, several seeds each), does the penalty actually
do what it was supposed to, and HOW does it change the policy:
  (1) CONSISTENCY MSE — replay the LIDAR density-shift augmentation the penalty trained on
      and measure MSE(pi(clean), pi(aug)) per output channel. A treatment arm with a much
      lower consistency MSE confirms the invariance objective took.
  (2) LIDAR->command input-Jacobian gain ||d(action_ch)/d(lidar)||_F per channel — did the
      penalty lower the policy's LIDAR sensitivity (a denoised / less-reactive controller)?
  (3) GOAL->command gain as a SPECIFICITY control — is the gain reduction LIDAR-specific, or
      did the policy just become globally lower-gain (which would blunt goal-following too)?

The decisive fingerprint of "this consistency penalty is a LIDAR denoiser, not an OOD-
competence lift": treatment consistency MSE collapses AND LIDAR-Jacobian gain drops (esp.
in the steering channel) WHILE goal-Jacobian gain is preserved (B/A ~1.0). On d09-B1:
consistency MSE B/A=0.26, LIDAR vyaw gain 2.20->1.07, goal-vyaw gain B/A=0.92.

Input
-----
--checkpoints : comma list of `.../checkpoints/best` dirs (GPU-saved Orbax; CPU-restored here).
--labels      : comma list, same length, e.g. "A:1,A:2,A:3,B:1,B:2,B:3". The token before ':'
                is the ARM; arms are averaged across their seeds for the comparison table.
--demo        : demo HDF5 with `observations` (sliced to --obs-dim) used as real obs.
--output      : JSON out path.
Obs layout / aug params (--obs-dim/--lidar-start/--lidar-dim/--goal-dim/--hidden-sizes/
--action-size/--aug-p-low/--aug-p-high/--aug-jitter-std/--num-aug/--num-samples) all CLI-set;
defaults match the d09 66D layout (goal[0:2] + lidar[2:66]).

Output
------
JSON {per_checkpoint, arm_means} + a printed per-channel comparison table. CPU-only, ~minutes.

Applicable when
---------------
Explaining WHY a LIDAR observation-consistency / density-invariance / augmentation-consistency
penalty moved a BC density-sweep — is it a real perception-competence change or a LIDAR
desensitizer? Pair with `freeze_oscillation_failure_probe.py` (failure-mode split) and
`density_behavior_clearance_analysis.py` (behavioral fingerprint). Handles the plain
`StudentPolicyNetwork` MLP core; `jacobian_sensitivity_by_region.py` is the sibling for
`lidar_attention` heads. The LIDAR density-shift augmentation is inlined (self-contained) and
matches the standard occlude/clear/jitter recipe; adjust the aug knobs for other perturbations.
CPU-only (JAX_PLATFORMS=cpu).
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp

CH = ["vx", "vy", "vyaw"]


def augment_lidar_density_view(obs, rng, lidar_start, lidar_dim, p_low, p_high, jitter_std):
    """Density-shifted VIEW of the LIDAR beams (non-LIDAR dims untouched). Standard recipe:
    per-sample fraction p~U[p_low,p_high] of beams, each split occlude (beam*U[0,1], denser)
    / clear (beam+U[0,1]*(1-beam), sparser); then N(0,jitter_std) range jitter, clipped [0,1]."""
    B = obs.shape[0]
    k_p, k_sel, k_coin, k_occ, k_clear, k_jit = jax.random.split(rng, 6)
    lidar = jax.lax.dynamic_slice_in_dim(obs, lidar_start, lidar_dim, axis=1)
    p = jax.random.uniform(k_p, (B, 1), minval=p_low, maxval=p_high)
    selected = jax.random.uniform(k_sel, (B, lidar_dim)) < p
    occlude_coin = jax.random.uniform(k_coin, (B, lidar_dim)) < 0.5
    occlude_mask = selected & occlude_coin
    clear_mask = selected & (~occlude_coin)
    occ_factor = jax.random.uniform(k_occ, (B, lidar_dim))
    clear_add = jax.random.uniform(k_clear, (B, lidar_dim))
    new_lidar = jnp.where(occlude_mask, lidar * occ_factor, lidar)
    new_lidar = jnp.where(clear_mask, lidar + clear_add * (1.0 - lidar), new_lidar)
    jitter = jax.random.normal(k_jit, (B, lidar_dim)) * jitter_std
    new_lidar = jnp.clip(new_lidar + jitter, 0.0, 1.0)
    return jax.lax.dynamic_update_slice_in_dim(obs, new_lidar, lidar_start, axis=1)


def restore_params(ckpt_dir, net, obs_dim):
    flax_tree = net.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))
    item = {"params": flax_tree}
    sharding = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(
        lambda x: ocp.ArrayRestoreArgs(sharding=sharding, dtype=x.dtype), item)
    return ocp.PyTreeCheckpointer().restore(
        ckpt_dir, args=ocp.args.PyTreeRestore(item=item, restore_args=ra,
                                              partial_restore=True))["params"]


def main():
    import h5py
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints", required=True, help="comma list of .../checkpoints/best dirs")
    ap.add_argument("--labels", required=True, help="comma list 'ARM:seed' (token before ':' = arm)")
    ap.add_argument("--demo", required=True, help="demo HDF5 with 'observations'")
    ap.add_argument("--output", required=True)
    ap.add_argument("--obs-dim", type=int, default=66)
    ap.add_argument("--goal-dim", type=int, default=2)
    ap.add_argument("--lidar-start", type=int, default=2)
    ap.add_argument("--lidar-dim", type=int, default=64)
    ap.add_argument("--hidden-sizes", default="512,256,128")
    ap.add_argument("--action-size", type=int, default=3)
    ap.add_argument("--num-samples", type=int, default=500)
    ap.add_argument("--num-aug", type=int, default=8)
    ap.add_argument("--aug-p-low", type=float, default=0.1)
    ap.add_argument("--aug-p-high", type=float, default=0.3)
    ap.add_argument("--aug-jitter-std", type=float, default=0.02)
    ap.add_argument("--src", default=None, help="extra sys.path entry for navigation.* imports")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.src:
        import sys; sys.path.insert(0, a.src)
    from navigation.networks.student_policy_network import StudentPolicyNetwork

    ckpts = a.checkpoints.split(",")
    labels = a.labels.split(",")
    assert len(ckpts) == len(labels), "checkpoints and labels must be parallel lists"
    hidden = tuple(int(x) for x in a.hidden_sizes.split(","))
    ls, ld, gd = a.lidar_start, a.lidar_dim, a.goal_dim

    with h5py.File(a.demo, "r") as f:
        tot = f["observations"].shape[0]
        idx = np.sort(np.random.default_rng(a.seed).choice(
            tot, size=min(a.num_samples, tot), replace=False))
        obs = jnp.asarray(f["observations"][idx][:, :a.obs_dim].astype(np.float32))

    aug_views = [augment_lidar_density_view(
        obs, jax.random.fold_in(jax.random.PRNGKey(1234), k), ls, ld,
        a.aug_p_low, a.aug_p_high, a.aug_jitter_std) for k in range(a.num_aug)]

    net = StudentPolicyNetwork(hidden_layer_sizes=hidden, action_size=a.action_size,
                               scale_outputs=True)
    A = a.action_size
    per_ckpt = {}
    for cdir, lab in zip(ckpts, labels):
        params = restore_params(cdir, net, a.obs_dim)
        fwd = lambda o: net.apply(params, o)
        pred_clean = np.asarray(jax.vmap(fwd)(obs))
        cons = np.zeros(A)
        for av in aug_views:
            cons += ((pred_clean - np.asarray(jax.vmap(fwd)(av))) ** 2).mean(axis=0)
        cons /= len(aug_views)
        jac = np.asarray(jax.vmap(jax.jacrev(fwd))(obs))           # (N,A,obs_dim)
        lidar_gain = np.sqrt((jac[:, :, ls:ls + ld] ** 2).sum(axis=2).mean(axis=0))
        goal_gain = np.sqrt((jac[:, :, 0:gd] ** 2).sum(axis=2).mean(axis=0))
        per_ckpt[lab] = dict(checkpoint=cdir, cons=cons.tolist(),
                             lidar_gain=lidar_gain.tolist(), goal_gain=goal_gain.tolist())
        print(f"{lab}: consMSE={cons.round(6)} lidarGain={lidar_gain.round(4)} goalGain={goal_gain.round(4)}")

    arms = sorted(set(l.split(":")[0] for l in labels))
    def arm_mean(arm, key):
        v = [np.asarray(per_ckpt[l][key]) for l in labels if l.split(":")[0] == arm]
        return np.mean(v, axis=0)
    arm_means = {arm: {k: arm_mean(arm, k).tolist() for k in ("cons", "lidar_gain", "goal_gain")}
                 for arm in arms}

    chn = CH[:A] if A <= len(CH) else [f"a{i}" for i in range(A)]
    if len(arms) == 2:
        x, y = arms
        for title, key in [("CONSISTENCY MSE pi(clean) vs pi(aug)", "cons"),
                           ("LIDAR->command Jacobian gain", "lidar_gain"),
                           ("GOAL->command Jacobian gain (specificity control)", "goal_gain")]:
            xa, ya = np.asarray(arm_means[x][key]), np.asarray(arm_means[y][key])
            print(f"\n=== {title} ({x} vs {y}, arm means) ===")
            for i, ch in enumerate(chn):
                r = ya[i] / xa[i] if abs(xa[i]) > 1e-12 else float("nan")
                print(f"  {ch:>5}: {x}={xa[i]:.6f} {y}={ya[i]:.6f}  {y}/{x}={r:.2f}")

    json.dump({"per_checkpoint": per_ckpt, "arm_means": arm_means,
               "channels": chn}, open(a.output, "w"), indent=2)
    print("\nwrote", a.output)


if __name__ == "__main__":
    main()
