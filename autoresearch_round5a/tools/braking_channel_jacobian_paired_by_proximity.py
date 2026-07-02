"""braking_channel_jacobian_paired_by_proximity.py — paired input-Jacobian contrast
of a single action channel vs LIDAR, sliced by nearest-obstacle proximity.

Promoted from pil_control-B1 mechanism analysis (turn 1). Answers the recurring
single-axis-A/B mechanism question: did the intervention actually change the reactive
LIDAR->action map, and WHERE on the obstacle-proximity range does the change live?

For a baseline checkpoint and one-or-more candidate checkpoints (all plain-MLP
StudentPolicyNetwork velocity-command control students), it:
  - samples the SAME demo states for every checkpoint (paired-on-shared-states, so the
    only thing that varies is the policy, not the evaluation points),
  - computes the full input-Jacobian d(action)/d(obs) via jacrev,
  - extracts ONE action channel's sensitivity to the LIDAR block: ||d(action_c)/d(LIDAR)||
    per state, plus the signed slope d(action_c)/d(nearest-beam),
  - bins states by nearest-obstacle proximity (min LIDAR beam; LIDAR normalized so
    1.0=clear, small=obstacle close) and reports the per-bin contrast.

Use it to discriminate "the intervention sharpened reactivity in band X" from "the
intervention left the reactive map unchanged / only shuffled state-visitation", and to
localize a sharpening/flattening to the mid-range vs the short-range contact regime.

ARCHITECTURE: plain-MLP StudentPolicyNetwork (the lidar_attention variant is covered by
jacobian_sensitivity_by_region.py). Obs layout assumed [goal(G) | LIDAR(L) | act-hist],
LIDAR block = obs[goal_dim : goal_dim+num_lidar]; goal_dim inferred = obs_dim-num_lidar-act_hist.

INPUT:
  --baseline    path to baseline checkpoints/best dir (with best_info.json)
  --candidate   path to a candidate checkpoints/best dir (repeatable for multi-seed)
  --demo        HDF5 demo bundle with `observations` (sliced to the model's obs_dim)
  --output      JSON output path
  --action-channel  action index to probe (default 0 = vx braking channel)
  --proximity-bins  number of nearest-obstacle proximity bins (default 5; bin0=closest)
  --num-samples / --num-lidar / --seed
OUTPUT (JSON): per-checkpoint per-bin {action_lidar_jac, dact_dnear, action_emitted},
  shared min-beam bin edges, and the emitted action-channel mean.

Usage:
  PYTHONPATH=<repo>/src python autoresearch_round5a/tools/braking_channel_jacobian_paired_by_proximity.py \
    --baseline <B0/checkpoints/best> --candidate <B1_s1/.../best> --candidate <B1_s2/.../best> \
    --demo <v5_clean_or_sliced.hdf5> --output out.json --action-channel 0 --proximity-bins 5
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, json
import numpy as np, h5py
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp
from navigation.networks.student_policy_network import StudentPolicyNetwork


def restore(ckpt, net, obs_dim):
    flax_tree = net.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))
    item = {"params": flax_tree}
    sh = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(lambda x: ocp.ArrayRestoreArgs(sharding=sh, dtype=x.dtype), item)
    return ocp.PyTreeCheckpointer().restore(
        ckpt, args=ocp.args.PyTreeRestore(item=item, restore_args=ra, partial_restore=True))["params"]


def analyze(ckpt, net, obs, ch, lo_l, hi_l, near_idx, bin_of, nbins, qs):
    info = json.load(open(os.path.join(ckpt, "best_info.json")))
    obs_dim = int(info["obs_dim"])
    params = restore(ckpt, net, obs_dim)
    fwd = lambda o: net.apply(params, o)
    outs = np.asarray(jax.vmap(fwd)(obs))                 # (N,A)
    jac = np.asarray(jax.vmap(jax.jacrev(fwd))(obs))      # (N,A,obs_dim)
    ch_lidar = jac[:, ch, lo_l:hi_l]                      # d(action_ch)/d(LIDAR)
    ch_lidar_norm = np.sqrt((ch_lidar ** 2).sum(axis=1))
    dact_dnear = jac[np.arange(len(jac)), ch, near_idx]   # signed slope wrt nearest beam
    res = {"ckpt": ckpt, "best_step": info.get("step"), "val_loss": info.get("val_loss"),
           "action_ch": ch, "action_ch_mean": round(float(outs[:, ch].mean()), 5),
           "action_lidar_norm_overall": round(float(ch_lidar_norm.mean()), 5), "bins": []}
    for b in range(nbins):
        m = bin_of == b
        res["bins"].append({"bin": b, "min_beam_range": [round(float(qs[b]), 4), round(float(qs[b+1]), 4)],
                            "n": int(m.sum()),
                            "action_lidar_jac": round(float(ch_lidar_norm[m].mean()), 5),
                            "dact_dnear": round(float(dact_dnear[m].mean()), 5),
                            "action_emitted": round(float(outs[m, ch].mean()), 5)})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", action="append", default=[], help="repeatable")
    ap.add_argument("--demo", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--action-channel", type=int, default=0)
    ap.add_argument("--proximity-bins", type=int, default=5)
    ap.add_argument("--num-samples", type=int, default=1500)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--hidden-sizes", default="512,256,128")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    info0 = json.load(open(os.path.join(a.baseline, "best_info.json")))
    obs_dim = int(info0["obs_dim"])
    # Obs layout [goal(G) | LIDAR(L) | act-hist]; LIDAR is the [goal_dim, goal_dim+num_lidar) block.
    goal_dim = int(info0.get("goal_dim", 2))
    lo_l, hi_l = goal_dim, goal_dim + a.num_lidar
    net = StudentPolicyNetwork(hidden_layer_sizes=tuple(int(x) for x in a.hidden_sizes.split(",")),
                               action_size=int(info0.get("action_size", 3)), scale_outputs=True)

    with h5py.File(a.demo, "r") as f:
        tot = f["observations"].shape[0]
        idx = np.sort(np.random.default_rng(a.seed).choice(tot, size=min(a.num_samples, tot), replace=False))
        obs_full = f["observations"][idx].astype(np.float32)
    obs = jnp.asarray(obs_full[:, :obs_dim])
    min_beam = np.asarray(obs)[:, lo_l:hi_l].min(axis=1)
    near_idx = np.asarray(obs)[:, lo_l:hi_l].argmin(axis=1) + lo_l
    qs = np.quantile(min_beam, np.linspace(0, 1, a.proximity_bins + 1))
    bin_of = np.clip(np.digitize(min_beam, qs[1:-1]), 0, a.proximity_bins - 1)

    out = {"n_samples": int(obs.shape[0]), "proximity_bins": a.proximity_bins,
           "action_channel": a.action_channel, "obs_dim": obs_dim,
           "lidar_block": [lo_l, hi_l], "bin0_is_contact_regime": True, "results": {}}
    out["results"]["baseline"] = analyze(a.baseline, net, obs, a.action_channel,
                                         lo_l, hi_l, near_idx, bin_of, a.proximity_bins, qs)
    for i, c in enumerate(a.candidate):
        out["results"][f"candidate_{i+1}"] = analyze(c, net, obs, a.action_channel,
                                                     lo_l, hi_l, near_idx, bin_of, a.proximity_bins, qs)
    json.dump(out, open(a.output, "w"), indent=2)
    print(f"wrote {a.output}")
    for name, r in out["results"].items():
        print(f"== {name} == ch{r['action_ch']}_mean={r['action_ch_mean']} overall_jac={r['action_lidar_norm_overall']}")
        for bn in r["bins"]:
            print(f"   bin{bn['bin']} {bn['min_beam_range']} n={bn['n']:4d} jac={bn['action_lidar_jac']:.4f} dact/dnear={bn['dact_dnear']:+.4f} act={bn['action_emitted']:.3f}")


if __name__ == "__main__":
    main()
