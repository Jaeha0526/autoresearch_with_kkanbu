"""open_loop_vs_eval_emitted_divergence.py — evaluator action-transform validity check.

A fundamental integrity guard that should run on ANY BC/PIL velocity head before trusting a closed-loop
number: does the EVALUATOR's action transform distort what the head actually learned?

A trained head's raw `net.apply()` output is the quantity BC minimized against the expert target, so on
demo states it should reproduce the expert action distribution (including braking / slow commands). The
evaluator, however, may wrap that output with a per-architecture transform. If a head already applies
`tanh` internally and is BC-trained to output target-matched values, but the evaluator routes it through
a transform meant for a raw-logit network (re-`tanh` + affine action scaling with a velocity OFFSET),
the emitted command is systematically distorted — and a non-negative raw vx + a positive vx offset can
make braking (vx→0) STRUCTURALLY UNREACHABLE, masquerading as a learned "fast-forward" architecture
property. That is the d06-B1 failure mode this tool was built to catch.

What it does: CPU partial-restore (SingleDeviceSharding) of a GPU-saved Orbax checkpoint, reconstructs
the head, predicts raw `apply()` on demo states, then applies the documented evaluator transform and
reports the divergence — vx distribution floor, fraction of braking steps before vs after, and the
per-frame inflation on expert-braking rows. Compares raw-vs-emitted, NOT a closed-loop rollout, so it is
cheap and isolates the integration layer from covariate shift.

Input  : --checkpoint (a checkpoints/best dir with best_info.json giving architecture_type/obs_dim),
         --demo (HDF5 with observations[:,:obs_dim] and actions), --output JSON.
Transform model (match your evaluator's apply_fn):
  --eval-mode {passthrough,tanh_scale}  passthrough = head scales internally (e.g. lidar_attention,
       StudentPolicyNetwork scale_outputs=True); tanh_scale = evaluator applies tanh()*scales+offsets to
       a raw output (the MLP-else-branch path). --scales/--offsets default to the codebase velocity
       values [0.75,0.6,1.2] / [0.75,0,0] (vx:[-1,1]->[0,1.5]).
  --internal-tanh : set if the network ALREADY applies tanh internally (e.g. PointNetControlNetwork) —
       then tanh_scale double-applies tanh, which is exactly the asymmetry to flag.

Usage:
  PYTHONPATH=<repo>/src python open_loop_vs_eval_emitted_divergence.py \
      --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output div.json \
      --arch pointnet --eval-mode tanh_scale --internal-tanh [--num-samples 60000] [--brake-thresh 0.3]

Applicable when: validating that a closed-loop result reflects the policy and not an eval-path action
transform — run it on every paradigm/architecture before attributing a closed-loop deficit to a
mechanism. Promoted from d06-B1 (reanalysis_turn_3b_evalscale.py)."""
import argparse, json, os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp


def build_net(arch, obs_dim, num_lidar, info):
    from navigation.networks import student_policy_network as spn
    if arch == "pointnet":
        return spn.PointNetControlNetwork(goal_dim=2, action_size=3, pointnet_feature_dim=128)
    if arch == "mlp":
        hs = tuple(info.get("hidden_sizes", (512, 256, 128)))
        return spn.StudentPolicyNetwork(hidden_layer_sizes=hs, action_size=3, scale_outputs=True)
    if arch == "lidar_attention":
        gd = obs_dim - num_lidar - int(info.get("action_history_dim", 0))
        return spn.LIDARAttentionControlNetwork(
            goal_dim=gd, num_lidar_beams=num_lidar,
            goal_hidden_sizes=tuple(info["goal_hidden_sizes"]),
            lidar_hidden_size=info["lidar_hidden_size"],
            num_attention_heads=info["num_attention_heads"],
            fusion_hidden_sizes=tuple(info["fusion_hidden_sizes"]),
            action_size=3, scale_outputs=True, action_history_dim=int(info.get("action_history_dim", 0)))
    raise NotImplementedError(f"arch={arch!r} not wired; add it to build_net.")


def restore_params(ckpt_dir, net, obs_dim):
    item = {"params": net.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))}
    sh = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(lambda x: ocp.ArrayRestoreArgs(sharding=sh, dtype=x.dtype), item)
    return ocp.PyTreeCheckpointer().restore(
        ckpt_dir, args=ocp.args.PyTreeRestore(item=item, restore_args=ra, partial_restore=True))["params"]


def main():
    import h5py
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--arch", default=None, help="override architecture_type (else from best_info.json)")
    ap.add_argument("--eval-mode", choices=["passthrough", "tanh_scale"], default="tanh_scale")
    ap.add_argument("--internal-tanh", action="store_true", help="net already applies tanh internally")
    ap.add_argument("--scales", default="0.75,0.6,1.2")
    ap.add_argument("--offsets", default="0.75,0.0,0.0")
    ap.add_argument("--num-samples", type=int, default=60000)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--slow-thresh", type=float, default=0.7)
    ap.add_argument("--brake-thresh", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    info = json.load(open(os.path.join(a.checkpoint, "best_info.json")))
    arch = a.arch or info.get("architecture_type", "mlp")
    obs_dim = int(info.get("obs_dim", 66))
    scales = np.array([float(x) for x in a.scales.split(",")])
    offsets = np.array([float(x) for x in a.offsets.split(",")])

    rng = np.random.default_rng(a.seed)
    with h5py.File(a.demo, "r") as f:
        idx = np.sort(rng.choice(f["observations"].shape[0], size=a.num_samples, replace=False))
        obs = f["observations"][idx, :obs_dim].astype(np.float32)
        tgt_vx = f["actions"][idx, 0].astype(np.float32)

    net = build_net(arch, obs_dim, a.num_lidar, info)
    p = restore_params(a.checkpoint, net, obs_dim)
    raw = []
    for i in range(0, a.num_samples, 16384):
        raw.append(np.asarray(net.apply(p, jnp.asarray(obs[i:i + 16384])))[:, 0])
    raw_vx = np.concatenate(raw)

    if a.eval_mode == "passthrough":
        emit_vx = raw_vx.copy()
    else:
        x = np.tanh(raw_vx) if a.internal_tanh else np.tanh(raw_vx)  # tanh_scale always tanhs the output
        emit_vx = x * scales[0] + offsets[0]

    def stats(v):
        return dict(min=float(v.min()), p05=float(np.percentile(v, 5)), med=float(np.median(v)),
                    max=float(v.max()), frac_slow=float((v < a.slow_thresh).mean()))
    s_raw, s_emit, s_tgt = stats(raw_vx), stats(emit_vx), stats(tgt_vx)
    brake = tgt_vx < a.brake_thresh
    res = dict(arch=arch, eval_mode=a.eval_mode, internal_tanh=a.internal_tanh,
               raw=s_raw, emitted=s_emit, target=s_tgt,
               brake_n=int(brake.sum()), brake_tgt_mean=float(tgt_vx[brake].mean()),
               brake_raw_mean=float(raw_vx[brake].mean()), brake_emit_mean=float(emit_vx[brake].mean()),
               brake_inflation=float((emit_vx[brake] - raw_vx[brake]).mean()),
               braking_eliminated=bool(s_raw["frac_slow"] > 0.05 and s_emit["frac_slow"] < 0.01))

    print(f"arch={arch} eval_mode={a.eval_mode} internal_tanh={a.internal_tanh}")
    print(f"  raw apply()  vx: min={s_raw['min']:.3f} p05={s_raw['p05']:.3f} med={s_raw['med']:.3f} "
          f"frac<{a.slow_thresh}={s_raw['frac_slow']*100:.1f}%   (should track target)")
    print(f"  eval EMITTED vx: min={s_emit['min']:.3f} p05={s_emit['p05']:.3f} med={s_emit['med']:.3f} "
          f"frac<{a.slow_thresh}={s_emit['frac_slow']*100:.1f}%")
    print(f"  expert target vx: min={s_tgt['min']:.3f} p05={s_tgt['p05']:.3f} med={s_tgt['med']:.3f} "
          f"frac<{a.slow_thresh}={s_tgt['frac_slow']*100:.1f}%")
    print(f"  hard-brake rows (tgt<{a.brake_thresh}, n={res['brake_n']}, tgt~{res['brake_tgt_mean']:.3f}): "
          f"head WANTS {res['brake_raw_mean']:.3f} -> eval EMITS {res['brake_emit_mean']:.3f} "
          f"(+{res['brake_inflation']:.3f})")
    print(f"  >>> BRAKING ELIMINATED BY EVAL TRANSFORM: {res['braking_eliminated']}")
    json.dump(res, open(a.output, "w"), indent=2)
    print(f"json -> {a.output}")


if __name__ == "__main__":
    main()
