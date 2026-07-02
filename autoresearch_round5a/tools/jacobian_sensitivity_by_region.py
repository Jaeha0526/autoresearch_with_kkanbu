"""Decompose a navigation BC student's input-Jacobian sensitivity by obs region.

Core reusable lever (promoted from pil_control-B1 mechanism analysis): load a
navigation student checkpoint, run sampled demo states through it, and report the
empirical input-Jacobian ||d(action)/d(obs)||_F decomposed by obs region
(goal / LIDAR / prev-action), with each region's share of total sensitivity, plus
the per-dim output mean/std (vs the demo action distribution) and BC-MSE. Answers
the recurring question: is this policy GOAL-dominated or PERCEPTION-reactive?

Optional `--proximity-bins N` mode (folded in from the turn_3 probe) bins the demo
states by nearest-obstacle proximity (min LIDAR beam; LIDAR normalized so 1.0=clear,
small=obstacle close) and reports how LIDAR vs goal sensitivity changes as obstacles
get closer — the obstacle-density-generalization read off the Jacobian.

INPUT:
  --checkpoint  path to a `checkpoints/best` dir (with best_info.json) of a
                lidar_attention control student.
  --demo        HDF5 demo bundle with `observations` (N,obs_dim) and `actions` (N,3).
  --output      JSON path for the decomposition.
OUTPUT (JSON): per-region ||J||_F + shares, output std vs demo std, BC-MSE, and
  (if --proximity-bins>0) the per-proximity-bin LIDAR/goal sensitivity table.

Currently supports architecture_type=="lidar_attention" (the LIDARAttentionControlNetwork);
raises a clear error otherwise. CPU-only (JAX_PLATFORMS=cpu); restores GPU-saved
Orbax checkpoints via a SingleDeviceSharding partial-restore.

Usage:
  PYTHONPATH=<repo>/src python autoresearch_round5a/tools/jacobian_sensitivity_by_region.py \
    --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output out.json \
    [--num-samples 2000] [--num-lidar 64] [--proximity-bins 5] [--seed 42]
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp


def build_net(info, num_lidar):
    arch = info.get("architecture_type", "lidar_attention")
    if arch != "lidar_attention":
        raise NotImplementedError(
            f"architecture_type={arch!r} not supported; this tool handles "
            "'lidar_attention' control students (extend build_net for others).")
    from navigation.networks.student_policy_network import LIDARAttentionControlNetwork
    goal_dim = int(info["obs_dim"]) - num_lidar - int(info["action_history_dim"])
    return LIDARAttentionControlNetwork(
        goal_dim=goal_dim, num_lidar_beams=num_lidar,
        goal_hidden_sizes=tuple(info["goal_hidden_sizes"]),
        lidar_hidden_size=info["lidar_hidden_size"],
        num_attention_heads=info["num_attention_heads"],
        fusion_hidden_sizes=tuple(info["fusion_hidden_sizes"]),
        action_size=int(info.get("action_size", 3)), scale_outputs=True,
        action_history_dim=int(info["action_history_dim"])), goal_dim


def restore_params(ckpt_dir, net, obs_dim):
    """CPU partial-restore of a GPU-saved Orbax checkpoint (params subtree only)."""
    flax_tree = net.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))
    item = {"params": flax_tree}
    sharding = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(
        lambda x: ocp.ArrayRestoreArgs(sharding=sharding, dtype=x.dtype), item)
    return ocp.PyTreeCheckpointer().restore(
        ckpt_dir, args=ocp.args.PyTreeRestore(item=item, restore_args=ra,
                                              partial_restore=True))["params"]


def regions(goal_dim, num_lidar, obs_dim):
    return {"goal": (0, goal_dim), "lidar": (goal_dim, goal_dim + num_lidar),
            "prevact": (goal_dim + num_lidar, obs_dim)}


def main():
    import h5py
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="checkpoints/best dir")
    ap.add_argument("--demo", required=True, help="demo HDF5 (observations, actions)")
    ap.add_argument("--output", required=True, help="output JSON path")
    ap.add_argument("--num-samples", type=int, default=2000)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--proximity-bins", type=int, default=0,
                    help="if >0, also bin demo states by nearest-obstacle proximity")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    info = json.load(open(os.path.join(a.checkpoint, "best_info.json")))
    obs_dim = int(info["obs_dim"])
    net, goal_dim = build_net(info, a.num_lidar)
    params = restore_params(a.checkpoint, net, obs_dim)
    fwd = lambda o: net.apply(params, o)
    REG = regions(goal_dim, a.num_lidar, obs_dim)

    with h5py.File(a.demo, "r") as f:
        tot = f["observations"].shape[0]
        idx = np.sort(np.random.default_rng(a.seed).choice(
            tot, size=min(a.num_samples, tot), replace=False))
        obs = jnp.asarray(f["observations"][idx].astype(np.float32))
        act = np.asarray(f["actions"][idx].astype(np.float32))

    outs = np.asarray(jax.vmap(fwd)(obs))
    jac = np.asarray(jax.vmap(jax.jacrev(fwd))(obs))   # (N,A,obs_dim)
    full = float(np.sqrt((jac ** 2).sum(axis=(1, 2)).mean()))
    reg_fro = {r: float(np.sqrt((jac[:, :, lo:hi] ** 2).sum(axis=(1, 2)).mean()))
               for r, (lo, hi) in REG.items()}
    tot_sq = sum(v ** 2 for v in reg_fro.values()) or 1.0
    res = {
        "checkpoint": a.checkpoint, "best_step": info.get("step"),
        "val_loss": info.get("val_loss"), "n_samples": int(obs.shape[0]),
        "output_std": outs.std(0).round(5).tolist(),
        "output_mean": outs.mean(0).round(5).tolist(),
        "demo_action_std": act.std(0).round(5).tolist(),
        "bc_mse": float(np.mean((outs - act) ** 2)),
        "mean_jacobian_fro_full": full,
        "region_jacobian_fro": {r: round(v, 5) for r, v in reg_fro.items()},
        "region_sensitivity_share": {r: round(v ** 2 / tot_sq, 5)
                                     for r, v in reg_fro.items()},
    }

    if a.proximity_bins > 0:
        lo_l, hi_l = REG["lidar"]
        min_beam = np.asarray(obs)[:, lo_l:hi_l].min(axis=1)
        def rn(lo, hi):
            return np.sqrt((jac[:, :, lo:hi] ** 2).sum(axis=(1, 2)))
        lidar_n, goal_n = rn(*REG["lidar"]), rn(*REG["goal"])
        qs = np.quantile(min_beam, np.linspace(0, 1, a.proximity_bins + 1))
        bins = []
        for i in range(a.proximity_bins):
            m = ((min_beam >= qs[i]) &
                 (min_beam <= qs[i + 1] if i == a.proximity_bins - 1
                  else min_beam < qs[i + 1]))
            if m.sum() == 0:
                continue
            bins.append({"min_beam_range": [round(float(qs[i]), 4),
                                            round(float(qs[i + 1]), 4)],
                         "n": int(m.sum()),
                         "lidar_jac": round(float(lidar_n[m].mean()), 5),
                         "goal_jac": round(float(goal_n[m].mean()), 5)})
        res["proximity_bins"] = bins
        res["corr_proximity_vs_lidar_jac"] = round(
            float(np.corrcoef(min_beam, lidar_n)[0, 1]), 4)

    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
